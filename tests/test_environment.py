"""Unit tests for the paper-faithful VC scheduling environment (Eqs. 1-9)."""

from __future__ import annotations

import unittest
import numpy as np

from src.environment import SchedulingEnv, virtual_topology
from tests.helpers import DAY_START, simple_topology, synthetic_carbon, synthetic_job, tiny_env


class TestEnvironment(unittest.TestCase):
    def test_eq2_virtual_topology_properties(self):
        top = virtual_topology(capacity_nodes=100, largest_job_gpus=64, count=8, seed=7, gpus_per_node=4)
        self.assertEqual(len(top["node_counts"]), 8)
        self.assertEqual(sum(top["node_counts"]), 100)
        self.assertGreaterEqual(max(top["vc_gpus"]), 64)
        factors = np.array(top["carbon_multipliers"])
        self.assertTrue(((factors >= 1.0) & (factors <= 1.2)).all())

    def test_eq3_state_space_exact_dimensions_and_values(self):
        # 8 VCs -> state dim must be 3 + 8 = 11
        top = virtual_topology(16, 4, count=8, seed=0, gpus_per_node=2)
        jobs = [synthetic_job(0, submit=DAY_START + 43200.0, runtime=8640.0, gpus=2)]
        env = SchedulingEnv(jobs, synthetic_carbon(), 16, DAY_START, topology=top)
        obs = env.observation()
        self.assertEqual(obs.shape, (11,))
        self.assertAlmostEqual(float(obs[0]), 0.5, places=6)  # 12h = 0.5 days
        self.assertAlmostEqual(float(obs[1]), 2.0, places=6)  # 2 GPUs
        self.assertAlmostEqual(float(obs[2]), 0.1, places=6)  # 8640s = 0.1 days
        self.assertTrue(np.allclose(obs[3:], [4.0] * 8))

    def test_eq4_capacity_only_mask_allows_queuing_on_busy_vc(self):
        # VC 0 has 1 GPU, VC 1 has 2 GPUs
        top = simple_topology(node_counts=(1, 2), carbon_multipliers=(1.0, 1.2), gpus_per_node=1)
        jobs = [
            synthetic_job(0, submit=DAY_START, runtime=3600.0, gpus=1),
            synthetic_job(1, submit=DAY_START + 10.0, runtime=60.0, gpus=1),
            synthetic_job(2, submit=DAY_START + 20.0, runtime=60.0, gpus=2),
        ]
        env = SchedulingEnv(jobs, synthetic_carbon(), 3, DAY_START, topology=top)
        # Job 0 goes to VC 0 -> VC 0 becomes busy for 3600s
        env.step(0)
        # Job 1 needs 1 GPU: VC 0 IS STILL LEGAL (busy VCs can queue for carbon deferral!)
        self.assertEqual(env.mask().tolist(), [True, True])
        env.step(0)
        # Job 1 waited 3590s on VC 0!
        self.assertAlmostEqual(env.waits[1], 3590.0, places=6)
        self.assertAlmostEqual(env.job_qos[1], 60.0 / 3650.0, places=6)
        # Job 2 needs 2 GPUs: only VC 1 has enough capacity
        self.assertEqual(env.mask().tolist(), [False, True])
        with self.assertRaises(ValueError):
            env.step(0)
        _, _, done, _, _ = env.step(1)
        self.assertTrue(done)
        self.assertTrue(env.verify_schedule())

    def test_staggered_gpu_branches_eq5_and_non_overlap(self):
        # 1 VC with 2 GPUs
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.0), gpus_per_node=2)
        jobs = [
            synthetic_job(0, submit=DAY_START, runtime=120.0, gpus=1),
            synthetic_job(1, submit=DAY_START, runtime=60.0, gpus=1),
            synthetic_job(2, submit=DAY_START, runtime=60.0, gpus=2),
        ]
        env = SchedulingEnv(jobs, synthetic_carbon(), 2, DAY_START, topology=top)
        env.step(0)  # GPU 0 busy [0, 120]
        env.step(0)  # GPU 1 busy [0, 60]
        _, vec_r, done, _, info = env.step(0)  # Job 2 gets GPU 1 at t=60 and GPU 0 at t=120
        self.assertTrue(done)
        # Eq. (5): max_wait = 120s, J_T = 120 + 60 = 180s -> R_QoS = 60/180 = 1/3
        self.assertAlmostEqual(info["wait_seconds"], 120.0, places=6)
        self.assertAlmostEqual(info["qos"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(float(vec_r[1]), 1.0 + 1.0 / 3.0, places=6)
        self.assertTrue(env.verify_schedule())

    def test_warm_jobs_occupy_initial_gpus(self):
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.1), gpus_per_node=2)
        warm = synthetic_job(99, submit=DAY_START - 300.0, runtime=600.0, gpus=2, nodes=1)
        # Running from DAY_START - 300 to DAY_START + 300 on node 0 (VC 0)
        jobs = [synthetic_job(0, submit=DAY_START, runtime=600.0, gpus=1)]
        env = SchedulingEnv(
            jobs,
            synthetic_carbon(),
            2,
            DAY_START,
            topology=top,
            warm_jobs=[warm],
            warm_bindings={99: [0]},
        )
        obs = env.observation()
        # VC 0 has 0 idle GPUs (warm node 0 busy until +300), VC 1 has 2 idle GPUs
        self.assertEqual(obs[3:].tolist(), [0.0, 2.0])
        _, _, done, _, info = env.step(0)
        self.assertTrue(done)
        self.assertAlmostEqual(info["wait_seconds"], 300.0, places=6)
        m = env.metrics()
        self.assertGreater(m["warm_carbon_kg"], 0.0)
        self.assertEqual(m["completed"], 1)

    def test_schedule_records_and_36h_gpu_profile(self):
        env = tiny_env()
        for a in (0, 1, 0):
            env.step(a)
        records = env.schedule_records()
        self.assertEqual(len(records), 3)
        profile = env.running_gpu_profile(hours=36.0, bin_minutes=30)
        self.assertEqual(len(profile["hours"]), 72)
        self.assertGreater(profile["running_gpus"][0], 0.0)

    def test_state_dict_roundtrip(self):
        env1 = tiny_env()
        env2 = tiny_env()
        env1.step(0)
        snap = env1.state_dict()
        env2.load_state_dict(snap)
        r1 = env1.step(1)[1]
        r2 = env2.step(1)[1]
        self.assertTrue(np.allclose(r1, r2))
        env1.step(0)
        env2.step(0)
        self.assertEqual(env1.metrics(), env2.metrics())


if __name__ == "__main__":
    unittest.main()
