"""Unit and integration tests for Shortest Energy First and TPDS '25 EASY+PC / Knapsack."""

from __future__ import annotations

import unittest

from src.power_cap_schedulers import (
    PowerCapConfig,
    PowerEstimate,
    UserHistoryPowerPredictor,
    power_fits,
    run_power_cap_scheduler,
)
from src.shortest_energy_first import SEFConfig, job_energy_kwh, run_sef_scheduler
from tests.helpers import DAY_START, simple_topology, synthetic_carbon, synthetic_job, tiny_env


class TestSEFAndPowerCap(unittest.TestCase):
    def test_sef_orders_by_energy_not_just_runtime(self):
        """SEF dispatches lower GPU*runtime energy job before shorter-but-wider higher-energy job."""
        # Single VC with 2 GPUs so job 0 blocks the cluster for 1000s while jobs 1 and 2 queue
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.0), gpus_per_node=2)
        jobs = [
            synthetic_job(0, submit=DAY_START + 0, runtime=1000.0, gpus=2),  # occupies VC 0
            synthetic_job(1, submit=DAY_START + 0, runtime=1000.0, gpus=2),  # occupies VC 1
            # Both arrive at t=10 while cluster is full:
            # job 2: 2 GPUs x 600s = 1200 GPU-s (shorter runtime, HIGHER energy)
            synthetic_job(2, submit=DAY_START + 10, runtime=600.0, gpus=2),
            # job 3: 1 GPU x 800s = 800 GPU-s (longer runtime, LOWER energy)
            synthetic_job(3, submit=DAY_START + 10, runtime=800.0, gpus=1),
        ]
        env = tiny_env(jobs=jobs, topology=top)
        m = run_sef_scheduler(env, SEFConfig("sef_test", mode="sef"), verify=True)
        self.assertEqual(m["jobs"], 4)
        self.assertLess(job_energy_kwh(jobs[3]), job_energy_kwh(jobs[2]))
        # At t=1000 both VCs free, but if only 1 VC freed job 3 would go first; verify both start cleanly
        self.assertAlmostEqual(env.starts[3], DAY_START + 1000.0)

        # Now make VC 1 finish later (t=2000) so only VC 0 (2 GPUs) frees at t=1000:
        # job 3 (1 GPU, 800 GPU-s) must start at t=1000 before job 2 (2 GPUs, 1200 GPU-s)
        jobs2 = [
            synthetic_job(0, submit=DAY_START + 0, runtime=1000.0, gpus=2),
            synthetic_job(1, submit=DAY_START + 0, runtime=2000.0, gpus=2),
            synthetic_job(2, submit=DAY_START + 10, runtime=600.0, gpus=2),
            synthetic_job(3, submit=DAY_START + 10, runtime=800.0, gpus=1),
        ]
        env2 = tiny_env(jobs=jobs2, topology=top)
        run_sef_scheduler(env2, SEFConfig("sef_order", mode="sef"), verify=True)
        self.assertAlmostEqual(env2.starts[3], DAY_START + 1000.0)
        self.assertGreater(env2.starts[2], env2.starts[3])

    def test_easy_sef_and_carbon_easy_sef_reduce_carbon_and_verify(self):
        """EASY-SEF and Carbon-EASY-SEF pass strict SchedulingEnv verification and lower CO2."""
        carbon = synthetic_carbon(days=5, step=900.0, base_ci=250.0, amplitude=120.0)
        top = simple_topology(node_counts=(2, 2), carbon_multipliers=(1.2, 1.0), gpus_per_node=4)
        jobs = [
            synthetic_job(i, submit=DAY_START + 18 * 3600 + i * 300, runtime=7200.0, gpus=4)
            for i in range(6)
        ]
        env_sef = tiny_env(jobs=jobs, carbon=carbon, topology=top)
        env_esef = env_sef.clone_empty()
        env_csef = env_sef.clone_empty()

        m_sef = run_sef_scheduler(env_sef, SEFConfig("sef", mode="sef", cleanest_vc_first=False), verify=True)
        m_esef = run_sef_scheduler(env_esef, SEFConfig("easy_sef", mode="easy_sef", cleanest_vc_first=True), verify=True)
        m_csef = run_sef_scheduler(
            env_csef,
            SEFConfig(
                "carbon_easy_sef",
                mode="carbon_easy_sef",
                cleanest_vc_first=True,
                hold_threshold_gh=4.0,
                hold_cap_hours=24.0,
            ),
            verify=True,
        )

        self.assertEqual(m_sef["jobs"], len(jobs))
        self.assertEqual(m_esef["jobs"], len(jobs))
        self.assertEqual(m_csef["jobs"], len(jobs))
        self.assertLess(m_csef["cohort_carbon_kg"], m_esef["cohort_carbon_kg"])
        self.assertLess(m_esef["cohort_carbon_kg"], m_sef["cohort_carbon_kg"])

    def test_user_history_power_predictor_eq1_to_eq3(self):
        """Verify TPDS '25 Eq. (1)-(3) quadratic recency weights and causal filtering."""
        pred = UserHistoryPowerPredictor(alpha=2.0, window_seconds=100.0)
        fb = PowerEstimate(mean_w=600.0, max_w=700.0, std_w=50.0)

        # Cold start returns fallback
        self.assertEqual(pred.predict("u1", arrival_time=100.0, fallback=fb), fb)

        # Record two completed jobs at C=50 (age=50 => theta=0.25) and C=100 (age=0 => theta=1.0)
        # Plus one future job at C=120 that MUST be ignored at arrival_time=100
        pred.record("u1", 50.0, PowerEstimate(mean_w=400.0, max_w=500.0, std_w=20.0))
        pred.record("u1", 100.0, PowerEstimate(mean_w=800.0, max_w=900.0, std_w=40.0))
        pred.record("u1", 120.0, PowerEstimate(mean_w=2000.0, max_w=2500.0, std_w=200.0))

        est = pred.predict("u1", arrival_time=100.0, fallback=fb)
        expected_mean = (0.25 * 400.0 + 1.0 * 800.0) / 1.25
        expected_max = (0.25 * 500.0 + 1.0 * 900.0) / 1.25
        expected_std = (0.25 * 20.0 + 1.0 * 40.0) / 1.25
        self.assertAlmostEqual(est.mean_w, expected_mean, places=6)
        self.assertAlmostEqual(est.max_w, expected_max, places=6)
        self.assertAlmostEqual(est.std_w, expected_std, places=6)

    def test_gaussian_power_cap_verification_hierarchy(self):
        """Verify mean <= g_68 <= g_95 <= g_99 <= max conservatism under CLT check."""
        cand = PowerEstimate(mean_w=500.0, max_w=900.0, std_w=100.0)
        # Running: mean=500, max=900, var=100^2 => combined mu=1000, sigma=sqrt(20000)=141.42
        # Thresholds: mean=1000, g_68=1141.4, g_95=1282.8, g_99=1424.3, max=1800
        self.assertTrue(power_fits(500.0, 900.0, 10000.0, cand, 1050.0, "mean"))
        self.assertFalse(power_fits(500.0, 900.0, 10000.0, cand, 1050.0, "g_68"))
        self.assertTrue(power_fits(500.0, 900.0, 10000.0, cand, 1200.0, "g_68"))
        self.assertFalse(power_fits(500.0, 900.0, 10000.0, cand, 1200.0, "g_95"))
        self.assertTrue(power_fits(500.0, 900.0, 10000.0, cand, 1350.0, "g_95"))
        self.assertFalse(power_fits(500.0, 900.0, 10000.0, cand, 1350.0, "g_99"))
        self.assertTrue(power_fits(500.0, 900.0, 10000.0, cand, 1500.0, "g_99"))
        self.assertFalse(power_fits(500.0, 900.0, 10000.0, cand, 1500.0, "max"))

    def test_easy_pc_and_knapsack_enforce_cap_and_verify(self):
        """All 4 TPDS '25 policies respect power caps, avoid deadlocks, and pass verify=True."""
        carbon = synthetic_carbon(days=5, step=900.0, base_ci=250.0, amplitude=100.0)
        # 2 VCs x 4 GPUs = 8 GPUs total => P_max = 4800W; cap_fraction=0.5 => P_cap = 2400W (4 GPUs)
        top = simple_topology(node_counts=(2, 2), carbon_multipliers=(1.0, 1.2), gpus_per_node=2)
        jobs = [
            synthetic_job(0, submit=DAY_START + 0, runtime=3600.0, gpus=4),  # 2400W exact cap
            synthetic_job(1, submit=DAY_START + 60, runtime=1800.0, gpus=4),  # must wait for cap/completion
            synthetic_job(2, submit=DAY_START + 120, runtime=900.0, gpus=2),
            synthetic_job(3, submit=DAY_START + 180, runtime=600.0, gpus=1),
            synthetic_job(4, submit=DAY_START + 18 * 3600, runtime=3600.0, gpus=4),
        ]
        base_env = tiny_env(jobs=jobs, carbon=carbon, topology=top)

        for policy, kbf in (
            ("easy_fcfs", False),
            ("easy_saf", False),
            ("knapsack_wait", False),
            ("knapsack_stretch", False),
            ("knapsack_stretch", True),
        ):
            env = base_env.clone_empty()
            cfg = PowerCapConfig(
                name=f"test_{policy}_{kbf}",
                policy=policy,
                verify_mode="g_99",
                cap_fraction=0.5,
                cap_trigger="fixed_window",
                fixed_window_hours=(0.0, 3.0),
                knapsack_backfill=kbf,
            )
            m = run_power_cap_scheduler(env, cfg, verify=True)
            self.assertEqual(m["jobs"], len(jobs))
            self.assertEqual(m["cap_violations"], 0)
            self.assertGreater(m["mean_qos"], 0.0)
            self.assertLessEqual(m["mean_qos"], 1.0)

        # Carbon-triggered Knapsack Stretch on high-CI evening arrivals
        env_ci = base_env.clone_empty()
        m_ci = run_power_cap_scheduler(
            env_ci,
            PowerCapConfig(
                name="ci_knap_stretch",
                policy="knapsack_stretch",
                verify_mode="g_99",
                cap_fraction=0.5,
                cap_trigger="ci_quantile",
                ci_quantile=0.70,
                cleanest_vc_first=True,
                knapsack_backfill=True,
            ),
            verify=True,
        )
        self.assertEqual(m_ci["jobs"], len(jobs))
        self.assertEqual(m_ci["cap_violations"], 0)


if __name__ == "__main__":
    unittest.main()
