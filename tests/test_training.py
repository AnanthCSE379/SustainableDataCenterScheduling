"""Integration tests for Algorithm 1 co-training, post-training scheduling, and Pareto front."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.evaluate import (
    EDRLScheduler,
    Ensemble,
    Heuristic,
    combined_q,
    export_schedule_csv,
    pareto_front,
    rollout,
    run_queue_baseline,
    weight_grid,
)
from src.model import RunningStats
from src.train import train_edrl
from tests.helpers import DAY_START, simple_topology, synthetic_carbon, synthetic_job, tiny_env


class _StubAgent:
    def __init__(self, q, mu=0.0, sigma=1.0):
        self._q = np.asarray(q, dtype=np.float64)
        self.q_stats = RunningStats(count=100, mean=mu, m2=100.0 * (sigma**2))

    def q_values(self, state):
        return self._q

    def standardized_q(self, state, mask=None):
        return self.q_stats.standardize(self._q)


class TestTrainingAndScheduling(unittest.TestCase):
    def test_combined_q_no_noise_amplification_on_indifferent_agent(self):
        # Agent 0 (Carbon): strong real preference for VC 0 (+2.0 vs -2.0, std=2.0)
        a_carbon = _StubAgent([2.0, -2.0], mu=0.0, sigma=2.0)
        # Agent 1 (QoS): indifferent between idle VCs (tiny noise 1e-4 favoring VC 1, global sigma=2.0)
        a_qos = _StubAgent([1.0, 1.0001], mu=0.0, sigma=2.0)
        mask = np.array([True, True])
        scores = combined_q([a_carbon, a_qos], [0.5, 0.5], np.zeros(5), mask)
        # Carbon agent preference (+1 vs -1) should beat QoS agent's tiny noise
        self.assertEqual(int(scores.argmax()), 0)

    def test_pareto_front_and_weight_grid(self):
        grid = weight_grid(0.5)
        self.assertEqual(len(grid), 6)
        self.assertTrue(all(np.isclose(sum(w), 1.0) for w in grid))

        rows = [
            dict(cohort_carbon_kg=10.0, mean_qos=0.95),
            dict(cohort_carbon_kg=8.0, mean_qos=0.85),
            dict(cohort_carbon_kg=9.0, mean_qos=0.80),  # dominated by (8.0, 0.85)
            dict(cohort_carbon_kg=6.0, mean_qos=0.70),
        ]
        front = pareto_front(rows)
        self.assertEqual(len(front), 3)
        self.assertEqual([r["cohort_carbon_kg"] for r in front], [10.0, 8.0, 6.0])

    def test_algorithm1_training_resume_and_post_training_scheduling(self):
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.2), gpus_per_node=2)
        jobs = [
            synthetic_job(i, submit=DAY_START + i * 120.0, runtime=600.0, gpus=1)
            for i in range(6)
        ]
        carbon = synthetic_carbon(base_ci=250.0, amplitude=80.0)

        def factory():
            return tiny_env(jobs=jobs, carbon=carbon, topology=top)

        config = dict(
            protocol="edrl-paper-v1",
            mode="case_study",
            case_day="2021-05-01",
            iterations=10,
            pareto_snapshot_iterations=[5, 10],
            checkpoint_every=5,
            virtual_clusters=2,
            gpus_per_node=2,
            gpu_power_watts=600.0,
            power_mode="paper",
            state_mode="paper",
            topology_seed=0,
            seed=0,
            preferences=[[1.8, 0.2], [1.0, 1.0], [0.2, 1.8]],
            training_ensemble_weights=[1.0, 1.0, 1.0],
            gamma=0.99,
            learning_rate=1e-3,
            tau=0.01,
            epsilon_start=0.4,
            epsilon_min=0.1,
            epsilon_decay=0.995,
            hidden=[16, 16],
            heads=[8],
            batch_size=8,
            learning_starts=8,
            replay_capacity=200,
            update_every=2,
            max_grad_norm=10.0,
            ensemble_resolution=0.5,
            cpu_threads=1,
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            # Train first 5 iterations
            res1 = train_edrl(
                {"2021-05-01": factory},
                ["2021-05-01"],
                "2021-05-01",
                top,
                dict(config, iterations=5),
                run_dir,
                resume=False,
                verbose=False,
            )
            self.assertEqual(len(res1["history"]), 5)

            # Resume through iteration 10
            res2 = train_edrl(
                {"2021-05-01": factory},
                ["2021-05-01"],
                "2021-05-01",
                top,
                config,
                run_dir,
                resume=True,
                verbose=False,
            )
            self.assertEqual(len(res2["history"]), 10)
            self.assertTrue((run_dir / "final_model.pt").exists())
            self.assertTrue((run_dir / "convergence.png").exists())

            # Post-training scheduling with EDRLScheduler
            scheduler = EDRLScheduler.load(res2["final_model"])
            sched_out = scheduler.schedule_day(factory(), weights=(0.8, 0.1, 0.1))
            self.assertEqual(sched_out["metrics"]["completed"], 6)
            self.assertEqual(sched_out["metrics"]["unfinished"], 0)
            self.assertEqual(len(sched_out["schedule"]), 6)

            csv_path = run_dir / "out.csv"
            export_schedule_csv(sched_out["schedule"], csv_path)
            self.assertTrue(csv_path.exists())

            pareto_out = scheduler.evaluate_pareto(factory, resolution=0.5)
            self.assertGreaterEqual(len(pareto_out["pareto_front"]), 1)

            # Batched Pareto metrics should match sequential Ensemble rollouts
            for row in pareto_out["all_solutions"]:
                seq_m = rollout(factory(), Ensemble(scheduler.agents, row["ensemble_weights"]))
                self.assertAlmostEqual(row["cohort_carbon_kg"], seq_m["cohort_carbon_kg"], places=9)
                self.assertAlmostEqual(row["mean_qos"], seq_m["mean_qos"], places=9)
                self.assertEqual(row["action_counts"], seq_m["action_counts"])

            # Baselines run cleanly on same factory
            for kind in ("earliest_finish", "cleanest_idle", "lowest_carbon", "round_robin"):
                m = rollout(factory(), Heuristic(kind))
                self.assertEqual(m["completed"], 6)

    def test_strict_split_config_has_zero_overlap_between_train_val_test(self):
        import json

        cfg = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
        self.assertEqual(cfg["mode"], "multiday")
        tr, va, te = set(cfg["train_days"]), set(cfg["val_days"]), set(cfg["test_days"])
        self.assertEqual(len(tr), 30)
        self.assertTrue(all(d.startswith("2021-05-") for d in tr))
        self.assertTrue(all(d.startswith("2021-06-") for d in va))
        self.assertTrue(all(d.startswith("2021-07-") for d in te))
        self.assertFalse(tr & va)
        self.assertFalse(tr & te)
        self.assertFalse(va & te)

    def test_cleanest_idle_prefers_lower_carbon_factor_when_tied_on_finish(self):
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.2, 1.0), gpus_per_node=2)
        env = tiny_env(topology=top)
        # Both VCs are idle (0 wait), VC 1 has lower carbon factor (1.0 < 1.2)
        self.assertEqual(Heuristic("earliest_finish").act(env), 0)
        self.assertEqual(Heuristic("cleanest_idle").act(env), 1)

    def test_sjf_baseline_runs_shortest_waiting_job_first(self):
        # Single-VC capacity equivalent: 2 VCs of 2 GPUs, fill both until t=100
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.2), gpus_per_node=2)
        jobs = [
            synthetic_job(0, submit=DAY_START, runtime=100.0, gpus=2),
            synthetic_job(1, submit=DAY_START, runtime=100.0, gpus=2),
            synthetic_job(2, submit=DAY_START + 10.0, runtime=500.0, gpus=2),  # arrives first, long
            synthetic_job(3, submit=DAY_START + 20.0, runtime=30.0, gpus=2),   # arrives second, short
            synthetic_job(4, submit=DAY_START + 30.0, runtime=80.0, gpus=2),   # medium
        ]
        env = tiny_env(jobs=jobs, topology=top)
        metrics = run_queue_baseline(env, "sjf")
        self.assertEqual(metrics["completed"], 5)
        # At t=100 both VCs free up: shortest two waiting jobs (3 and 4) start at 100
        self.assertAlmostEqual(env.starts[3], DAY_START + 100.0, places=6)
        self.assertAlmostEqual(env.starts[4], DAY_START + 100.0, places=6)
        # Long job 2 waits until job 3 finishes at t=130
        self.assertAlmostEqual(env.starts[2], DAY_START + 130.0, places=6)

    def test_easy_backfill_shadow_reservation_and_backfill(self):
        # VC 0 and VC 1 each have 4 GPUs
        top = simple_topology(node_counts=(2, 2), carbon_multipliers=(1.0, 1.2), gpus_per_node=2)
        jobs = [
            synthetic_job(0, submit=DAY_START, runtime=100.0, gpus=2),         # VC 0 [0, 100] (2 free left)
            synthetic_job(1, submit=DAY_START, runtime=200.0, gpus=3),         # VC 1 [0, 200] (1 free left)
            synthetic_job(2, submit=DAY_START + 10.0, runtime=50.0, gpus=3),   # Head: shadow on VC 0 at t=100 (extra_free=1)
            synthetic_job(3, submit=DAY_START + 20.0, runtime=90.0, gpus=2),   # Finishes at 110 > 100 and needs 2 > extra_free -> blocked
            synthetic_job(4, submit=DAY_START + 25.0, runtime=60.0, gpus=1),   # Finishes at 85 <= 100 -> backfills on VC 0 at t=25
            synthetic_job(5, submit=DAY_START + 30.0, runtime=150.0, gpus=1),  # Runs past 100, uses extra_free=1 -> backfills on VC 0 at t=30
            synthetic_job(6, submit=DAY_START + 35.0, runtime=150.0, gpus=1),  # VC 0 full, backfills on VC 1 (!= vc_res) at t=35
        ]
        env = tiny_env(jobs=jobs, topology=top)
        metrics = run_queue_baseline(env, "easy_backfill")
        self.assertEqual(metrics["completed"], 7)
        # Jobs 4, 5, and 6 all backfill immediately without delaying Head Job 2
        self.assertAlmostEqual(env.starts[4], DAY_START + 25.0, places=6)
        self.assertEqual(env.routes[4], 0)
        self.assertAlmostEqual(env.starts[5], DAY_START + 30.0, places=6)
        self.assertEqual(env.routes[5], 0)
        self.assertAlmostEqual(env.starts[6], DAY_START + 35.0, places=6)
        self.assertEqual(env.routes[6], 1)
        # Head Job 2 starts on time at its shadow reservation t=100 on VC 0
        self.assertAlmostEqual(env.starts[2], DAY_START + 100.0, places=6)
        self.assertEqual(env.routes[2], 0)
        # Blocked Job 3 starts at t=150 once Job 2 finishes
        self.assertAlmostEqual(env.starts[3], DAY_START + 150.0, places=6)


if __name__ == "__main__":
    unittest.main()
