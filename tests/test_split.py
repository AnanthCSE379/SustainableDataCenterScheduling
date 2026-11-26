"""Tests for strict train/val/test split evaluation and operating-point selection."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from src.evaluate import evaluate_split, select_operating_points
from src.model import (
    BatchedD3QNEnsemble,
    D3QNConfig,
    InferenceAgent,
    SharedReplayBuffer,
)
from src.evaluate import EDRLScheduler
from tests.helpers import DAY_START, simple_topology, synthetic_carbon, synthetic_job


def _row(w, ce, qos):
    return dict(ensemble_weights=list(w), cohort_carbon_kg=ce, mean_qos=qos)


class TestOperatingPointSelection(unittest.TestCase):
    def test_carbon_focused_never_picks_collapsed_qos_point(self):
        front = [
            _row((0.0, 0.0, 1.0), 100.0, 1.00),
            _row((0.2, 0.2, 0.6), 96.0, 0.99),
            _row((0.5, 0.2, 0.3), 92.0, 0.93),
            _row((1.0, 0.0, 0.0), 70.0, 0.10),  # collapsed schedule (Lowest-Carbon like)
        ]
        sel = select_operating_points(front)
        self.assertEqual(sel["edrl_qos_focused"]["mean_qos"], 1.00)
        # 98% floor -> 0.98 -> only the 0.99 point qualifies among lower-carbon options
        self.assertEqual(sel["edrl_balanced"]["cohort_carbon_kg"], 96.0)
        # 90% floor -> 0.90 -> picks 92.0 (QoS 0.93), NOT the 70.0 / QoS 0.10 collapse
        self.assertEqual(sel["edrl_carbon_focused"]["cohort_carbon_kg"], 92.0)
        self.assertGreaterEqual(sel["edrl_carbon_focused"]["mean_qos"], 0.9)
        # Unconstrained minimum is still reported, explicitly labeled
        self.assertEqual(sel["edrl_min_carbon_any_qos"]["cohort_carbon_kg"], 70.0)


class TestBatchedGradClipping(unittest.TestCase):
    def test_vectorized_clip_matches_independent_per_agent_norms(self):
        torch.manual_seed(0)
        cfg = D3QNConfig(
            batch_size=8,
            learning_starts=8,
            replay_capacity=64,
            hidden=(8, 8),
            heads=(4,),
            max_grad_norm=0.05,  # tiny so clipping is always active
        )
        ens = BatchedD3QNEnsemble(3, 2, [(1.8, 0.2), (1.0, 1.0), (0.2, 1.8)], cfg)
        buf = SharedReplayBuffer(64, 3, 2)
        rng = np.random.default_rng(0)
        for _ in range(32):
            s = rng.normal(size=3).astype(np.float32)
            vr = np.array([rng.uniform(0.1, 0.5), rng.uniform(1.0, 2.0)], np.float32)
            ens.observe_reward(vr)
            buf.append(s, int(rng.integers(0, 2)), vr, s, False, np.array([True, True]))
        # Capture post-clip grads by wrapping optimizer.step
        captured = {}
        orig_step = ens.optimizer.step

        def spy(*a, **k):
            captured["grads"] = [p.grad.detach().clone() for p in ens.model.parameters()]
            return orig_step(*a, **k)

        ens.optimizer.step = spy
        ens.learn(buf)
        grads = captured["grads"]
        for n in range(3):
            norm = float(torch.sqrt(sum((g[n] ** 2).sum() for g in grads)))
            self.assertLessEqual(norm, 0.05 + 1e-4)  # each agent clipped to max_norm
            self.assertGreater(norm, 0.05 * 0.9)  # and not over-shrunk


class TestEvaluateSplit(unittest.TestCase):
    def _bundle_and_scheduler(self):
        top = simple_topology(node_counts=(2, 2), carbon_multipliers=(1.0, 1.2), gpus_per_node=2)
        jobs = [
            synthetic_job(i, submit=DAY_START + i * 300.0, runtime=900.0, gpus=1 + (i % 2))
            for i in range(10)
        ]
        bundle = dict(
            jobs=jobs,
            carbon=synthetic_carbon(base_ci=250.0, amplitude=60.0),
            pue=None,
            capacity=4,
            allocations={j.job_id: [0] for j in jobs},
            node_labels=list(range(4)),
        )
        cfg = dict(gpu_power_watts=600.0, power_mode="paper", state_mode="paper", use_pue=False)
        from tests.helpers import tiny_env

        probe = tiny_env(jobs=jobs, carbon=bundle["carbon"], topology=top)
        d3 = D3QNConfig(
            batch_size=8,
            learning_starts=8,
            replay_capacity=64,
            hidden=(8,),
            heads=(4,),
            input_scale=probe.observation_scale(),
        )
        ens = BatchedD3QNEnsemble(
            probe.state_dim, probe.num_vcs, [(1.8, 0.2), (1.0, 1.0), (0.2, 1.8)], d3
        )
        agents = [InferenceAgent(p) for p in ens.inference_payloads()]
        return bundle, EDRLScheduler(agents, top, dict(config=cfg)), top, cfg

    def test_validation_then_frozen_test_use_same_labels_and_counts(self):
        bundle, sched, top, cfg = self._bundle_and_scheduler()
        day = "2021-05-01"
        val = evaluate_split(sched, bundle, [day], top, cfg, frozen_weights=None, resolution=0.5)
        self.assertEqual(val["mode"], "validation_selection")
        for key in ("edrl_qos_focused", "edrl_balanced", "edrl_carbon_focused", "edrl_equal"):
            self.assertIn(key, val["selected_weights"])
        self.assertEqual(val["pooled_baselines"]["earliest_finish"]["jobs"], 10)

        test = evaluate_split(sched, bundle, [day], top, cfg, frozen_weights=val["selected_weights"])
        self.assertEqual(test["mode"], "frozen_test")
        self.assertEqual(set(test["pooled_edrl"]), set(val["selected_weights"]))
        for label, row in test["pooled_edrl"].items():
            self.assertEqual(row["jobs"], 10)
            self.assertEqual(row["ensemble_weights"], val["selected_weights"][label])
        # Frozen test must not alter weights it was handed
        self.assertEqual(
            test["pooled_edrl"]["edrl_balanced"]["ensemble_weights"],
            val["selected_weights"]["edrl_balanced"],
        )


if __name__ == "__main__":
    unittest.main()
