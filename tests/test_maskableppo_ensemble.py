"""Unit tests for the 3-agent Action-Conditioned MaskablePPO ensemble and W(s) routing."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from src.evaluate import rollout
from src.maskableppo import MaskablePPO, MaskablePPOScheduler, MaskableSchedulingGymEnv
from src.maskableppo_ensemble import (
    AGENT_SPECS,
    MaskablePPOEnsembleScheduler,
    _standardize_valid_logits,
)
from tests.helpers import DAY_START, synthetic_carbon, synthetic_job, tiny_env


class TestMaskablePPOEnsemble(unittest.TestCase):
    def test_valid_logit_standardization_is_shift_and_scale_invariant(self):
        raw = np.array([1.0, 3.0, -50.0, 5.0], dtype=np.float64)
        mask = np.array([True, True, False, True], dtype=bool)
        z1 = _standardize_valid_logits(raw, mask)
        # Adding constant +100 or multiplying valid logits by 10 leaves z-scores identical
        z2 = _standardize_valid_logits(raw * 10.0 + 100.0, mask)
        self.assertTrue(np.allclose(z1[mask], z2[mask], atol=1e-9))
        # Changing the masked entry has zero effect on valid entries
        raw_mod = raw.copy()
        raw_mod[2] = 9999.0
        z3 = _standardize_valid_logits(raw_mod, mask)
        self.assertTrue(np.allclose(z1[mask], z3[mask], atol=1e-9))

    def test_three_agent_ensemble_corners_ws_and_directory_roundtrip(self):
        def _fac():
            jobs = [
                synthetic_job(0, submit=DAY_START + 0, runtime=600.0, gpus=1),
                synthetic_job(1, submit=DAY_START + 60, runtime=14400.0, gpus=2),
                synthetic_job(2, submit=DAY_START + 120, runtime=7200.0, gpus=1),
            ]
            return tiny_env(
                jobs=jobs,
                carbon=synthetic_carbon(amplitude=80.0),
                state_mode="paper_ci_window_effective_wait",
                reward_mode="additive_energy_weighted",
                defer_horizons=(3600.0, 10800.0),
                max_total_defer=10800.0,
            )

        sample_env = _fac()
        top = sample_env.topology
        vc_caps = [int(n) * int(top["gpus_per_node"]) for n in top["node_counts"]]
        cfg = dict(
            defer_horizons=[3600.0, 10800.0],
            hidden=[16, 16],
            heads=[16, 8],
            layer_norm=True,
            learning_rate=3e-4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            indiv_scheds = []
            for idx, (name, pref) in enumerate(AGENT_SPECS):
                gym_env = MaskableSchedulingGymEnv(
                    env_factories={"2021-06-29": _fac},
                    train_days=["2021-06-29"],
                    pref_lo=pref,
                    pref_hi=pref,
                    ws_threshold_gh=0.0,
                    seed=idx,
                )
                vec = DummyVecEnv([lambda e=gym_env: e])
                ppo = MaskablePPO(
                    "ActionConditionedPolicy",
                    vec,
                    n_steps=8,
                    batch_size=4,
                    n_epochs=1,
                    learning_rate=3e-4,
                    policy_kwargs=dict(
                        vc_factors=tuple(float(x) for x in top["carbon_multipliers"]),
                        defer_horizons=(3600.0, 10800.0),
                        vc_capacities=vc_caps,
                        hidden=(16, 16),
                        heads=(16, 8),
                        layer_norm=True,
                    ),
                    seed=idx,
                    device="cpu",
                )
                ppo.learn(total_timesteps=8)
                sched = MaskablePPOScheduler(ppo.policy, topology=top, config=cfg, device="cpu")
                sched.save(base / name / "best_model.pt", extra={"preference": list(pref)})
                indiv_scheds.append(sched)

            ens = MaskablePPOEnsembleScheduler.load_dir(base, "best_model.pt", device="cpu")

        # Corner weights must match each individual agent bit-for-bit
        for idx, corner in enumerate(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])):
            m_indiv = rollout(_fac(), indiv_scheds[idx])
            m_corner = rollout(_fac(), ens.make_static_policy(corner))
            self.assertAlmostEqual(m_indiv["cohort_carbon_kg"], m_corner["cohort_carbon_kg"], places=6)
            self.assertAlmostEqual(m_indiv["mean_qos"], m_corner["mean_qos"], places=6)

        # W(s) policy executes cleanly and passes schedule verification
        ws_pol = ens.make_ws_policy(w_lo=[0.0, 1.0, 0.0], w_hi=[1.0, 0.0, 0.0], threshold_gh=4.0)
        m_ws = rollout(_fac(), ws_pol)
        self.assertGreater(m_ws["cohort_carbon_kg"], 0.0)
        self.assertTrue(0.0 < m_ws["mean_qos"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
