"""Unit and integration tests for CarbonScaler Algorithm 1 and cluster simulator."""

from __future__ import annotations

import unittest

import numpy as np

from src.carbon_scaler import (
    CarbonScalerConfig,
    carbon_scaler_schedule,
    marginal_capacity_curve,
    run_carbon_scaler_cluster,
)
from tests.helpers import DAY_START, simple_topology, synthetic_carbon, synthetic_job, tiny_env


class TestCarbonScaler(unittest.TestCase):
    def test_paper_fig5_worked_example(self):
        """Verify exact reproduction of Hanafy et al. (POMACS '23) Fig. 5 / p. 10."""
        ci = np.array([10.0, 100.0, 20.0])

        # Fig. 5(b): Linear scaling MC=[1.0, 1.0], W=2.0 => 2 servers in slot 0, done at T=1.0
        lin = carbon_scaler_schedule(ci, total_work=2.0, marginal_capacity=[1.0, 1.0])
        self.assertTrue(lin["completed"])
        self.assertAlmostEqual(lin["remaining_work"], 0.0, places=9)
        self.assertTrue(np.allclose(lin["gpu_scale_time"], [2.0, 0.0, 0.0]))
        self.assertAlmostEqual(lin["completion_time"], 1.0, places=9)
        self.assertAlmostEqual(lin["total_carbon"], 20.0, places=9)
        self.assertAlmostEqual(lin["total_gpu_scale_time"], 2.0, places=9)

        # Fig. 5(c): Diminishing scaling MC=[1.0, 0.7], W=2.0 =>
        # 2 servers in slot 0 (1.7 work), 0 in slot 1, 1 server for 0.3 of slot 2 => T=2.3, +15% cost
        dim = carbon_scaler_schedule(ci, total_work=2.0, marginal_capacity=[1.0, 0.7])
        self.assertTrue(dim["completed"])
        self.assertAlmostEqual(dim["remaining_work"], 0.0, places=9)
        self.assertTrue(np.allclose(dim["gpu_scale_time"], [2.0, 0.0, 0.3]))
        self.assertAlmostEqual(dim["completion_time"], 2.3, places=9)
        self.assertAlmostEqual(dim["total_gpu_scale_time"], 2.3, places=9)
        self.assertAlmostEqual(dim["total_carbon"], 26.0, places=9)

    def test_non_elastic_suspend_resume_and_tie_breaking(self):
        """With M=m (MC=[1.0]), CarbonScaler picks lowest-CI slots and breaks ties earliest-first."""
        ci_flat = np.array([200.0, 200.0, 200.0, 200.0])
        flat = carbon_scaler_schedule(ci_flat, total_work=1.5, marginal_capacity=[1.0])
        self.assertTrue(flat["completed"])
        self.assertTrue(np.allclose(flat["gpu_scale_time"], [1.0, 0.5, 0.0, 0.0]))
        self.assertAlmostEqual(flat["completion_time"], 1.5, places=9)

        ci_dip = np.array([300.0, 100.0, 400.0, 150.0])
        dip = carbon_scaler_schedule(ci_dip, total_work=1.5, marginal_capacity=[1.0])
        self.assertTrue(dip["completed"])
        self.assertTrue(np.allclose(dip["gpu_scale_time"], [0.0, 1.0, 0.0, 0.5]))
        self.assertAlmostEqual(dip["completion_time"], 3.5, places=9)
        self.assertAlmostEqual(dip["total_carbon"], 100.0 * 1.0 + 150.0 * 0.5, places=9)

    def test_marginal_capacity_curves_and_validation(self):
        """Check Amdahl and linear profiles are monotonically non-increasing and valid."""
        mc_none = marginal_capacity_curve(1, "none")
        self.assertTrue(np.allclose(mc_none, [1.0]))

        mc_lin = marginal_capacity_curve(4, "linear")
        self.assertTrue(np.allclose(mc_lin, [1.0, 1.0, 1.0, 1.0]))

        mc_85 = marginal_capacity_curve(4, "amdahl_85")
        self.assertAlmostEqual(mc_85[0], 1.0, places=9)
        self.assertAlmostEqual(mc_85[1], 1.0 / (0.15 + 0.85 / 2.0) - 1.0, places=9)
        self.assertTrue(np.all(np.diff(mc_85) < 0.0))

        mc_70 = marginal_capacity_curve(4, "amdahl_70")
        self.assertLess(mc_70[1], mc_85[1])
        self.assertTrue(np.all(np.diff(mc_70) < 0.0))

        with self.assertRaises(ValueError):
            marginal_capacity_curve(2, custom_mc=[1.0, 1.2])

    def test_cluster_simulator_reduces_carbon_and_respects_capacity(self):
        """Cluster CarbonScaler cuts CO2 vs immediate EF and never violates VC capacity."""
        carbon = synthetic_carbon(days=6, step=900.0, base_ci=250.0, amplitude=120.0)
        top = simple_topology(node_counts=(4, 4), carbon_multipliers=(1.0, 1.2), gpus_per_node=4)
        jobs = [
            synthetic_job(i, submit=DAY_START + 18 * 3600 + i * 600, runtime=7200.0, gpus=4)
            for i in range(6)
        ]
        env = tiny_env(jobs=jobs, carbon=carbon, topology=top)

        cfg_base = CarbonScalerConfig(
            name="immediate_ef",
            max_scale=1,
            scaling_profile="none",
            deadline_mode="zero_slack",
            threshold_gh=1e9,
            spatial_vc="earliest_finish",
        )
        cfg_nonelastic = CarbonScalerConfig(
            name="cs_nonelastic_cleanvc",
            max_scale=1,
            scaling_profile="none",
            deadline_mode="cap_hours",
            cap_hours=24.0,
            threshold_gh=0.0,
            spatial_vc="cleanest_vc",
        )
        cfg_elastic = CarbonScalerConfig(
            name="cs_elastic_amdahl85_zeroslack",
            max_scale=2,
            scaling_profile="amdahl_85",
            deadline_mode="zero_slack",
            threshold_gh=0.0,
            spatial_vc="cleanest_vc",
        )
        cfg_joint = CarbonScalerConfig(
            name="cs_joint_migrate",
            max_scale=2,
            scaling_profile="linear",
            deadline_mode="slack_ratio",
            slack_ratio=1.0,
            threshold_gh=0.0,
            spatial_vc="joint_migrate",
        )

        r_base, w_base = run_carbon_scaler_cluster(env, cfg_base, verify=True)
        r_ne, w_ne = run_carbon_scaler_cluster(env, cfg_nonelastic, verify=True)
        r_el, w_el = run_carbon_scaler_cluster(env, cfg_elastic, verify=True)
        r_jm, w_jm = run_carbon_scaler_cluster(env, cfg_joint, verify=True)

        self.assertEqual(r_base["jobs"], len(jobs))
        self.assertAlmostEqual(r_base["energy_overhead_pct"], 0.0, places=6)
        self.assertAlmostEqual(r_ne["energy_overhead_pct"], 0.0, places=6)
        self.assertAlmostEqual(r_jm["energy_overhead_pct"], 0.0, places=6)
        self.assertLess(r_ne["cohort_carbon_kg"], r_base["cohort_carbon_kg"])
        self.assertLess(r_el["cohort_carbon_kg"], r_base["cohort_carbon_kg"])
        self.assertLess(r_jm["cohort_carbon_kg"], r_base["cohort_carbon_kg"])
        self.assertGreater(r_ne["mean_qos"], 0.0)
        self.assertLessEqual(r_ne["mean_qos"], 1.0)
        self.assertGreater(r_el["mean_qos"], 0.0)
        self.assertLessEqual(r_el["mean_qos"], 1.0)
        self.assertEqual(w_base.shape, (len(jobs),))
        self.assertEqual(w_ne.shape, (len(jobs),))
        self.assertEqual(w_el.shape, (len(jobs),))
        self.assertEqual(w_jm.shape, (len(jobs),))

    def test_cluster_simulator_handles_congestion_spillover(self):
        """When cluster is oversubscribed, jobs spill cleanly past T without capacity violations."""
        carbon = synthetic_carbon(days=4, step=900.0, base_ci=200.0, amplitude=50.0)
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.15), gpus_per_node=2)
        jobs = [
            synthetic_job(i, submit=DAY_START + i * 60, runtime=3600.0, gpus=2)
            for i in range(8)
        ]
        env = tiny_env(jobs=jobs, carbon=carbon, topology=top)
        cfg = CarbonScalerConfig(
            name="congested_slack",
            max_scale=2,
            scaling_profile="amdahl_85",
            deadline_mode="slack_ratio",
            slack_ratio=0.5,
            threshold_gh=0.0,
            spatial_vc="cleanest_vc",
            finite_capacity=True,
        )
        row, waits = run_carbon_scaler_cluster(env, cfg, verify=True)
        self.assertEqual(row["jobs"], len(jobs))
        self.assertGreater(row["spilled_jobs"], 0)
        self.assertGreater(row["mean_wait_seconds"], 0.0)
        self.assertGreater(row["mean_qos"], 0.0)
        self.assertLess(row["mean_qos"], 1.0)
        self.assertTrue(np.all(waits >= 0.0))


if __name__ == "__main__":
    unittest.main()
