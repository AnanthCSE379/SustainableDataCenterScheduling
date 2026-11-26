"""Unit tests for paper reward equations (Eqs. 5-9, 13-15) and RunningStats."""

from __future__ import annotations

import math
import unittest
import numpy as np

from src.rewards import (
    DEFAULT_PREFERENCES,
    RunningStats,
    actual_running_time,
    qos_reward,
    reward_vector,
    scalarize,
    scaled_carbon_reward,
    scaled_qos_reward,
)


class TestPaperRewards(unittest.TestCase):
    def test_eq5_eq6_eq7_qos_formulas(self):
        jt = actual_running_time(max_wait_seconds=600.0, job_length_seconds=600.0)
        self.assertEqual(jt, 1200.0)
        rq = qos_reward(600.0, jt)
        self.assertAlmostEqual(rq, 0.5, places=12)
        self.assertAlmostEqual(scaled_qos_reward(rq), 1.5, places=12)
        self.assertAlmostEqual(scaled_qos_reward(1.0), 2.0, places=12)

    def test_eq9_carbon_log_scaling_monotonic_and_bounded(self):
        g0 = scaled_carbon_reward(0.0)
        self.assertAlmostEqual(g0, 0.5, places=12)
        g10 = scaled_carbon_reward(10.0)
        g1000 = scaled_carbon_reward(1000.0)
        self.assertTrue(0.0 < g1000 < g10 < g0)
        self.assertAlmostEqual(g10, 1.0 / (1.0 + math.log(math.e + 10.0)), places=12)

    def test_eq13_eq14_multiplicative_scalarization(self):
        vec = reward_vector(r_ce=100.0, r_qos=0.8)
        self.assertEqual(vec.shape, (2,))
        for lam in DEFAULT_PREFERENCES:
            p = scalarize(vec, lam)
            expected = (vec[0] ** lam[0]) * (vec[1] ** lam[1])
            self.assertAlmostEqual(p, expected, places=12)

        # Carbon-heavy preference reacts more strongly to lower carbon than QoS-heavy
        low_ce = reward_vector(r_ce=50.0, r_qos=1.0)
        high_ce = reward_vector(r_ce=200.0, r_qos=1.0)
        ratio_ce_agent = scalarize(low_ce, (1.8, 0.2)) / scalarize(high_ce, (1.8, 0.2))
        ratio_qos_agent = scalarize(low_ce, (0.2, 1.8)) / scalarize(high_ce, (0.2, 1.8))
        self.assertGreater(ratio_ce_agent, ratio_qos_agent)

        # Batch scalarization matches scalar loop
        batch = np.vstack([low_ce, high_ce])
        b_out = scalarize(batch, (1.0, 1.0))
        self.assertTrue(
            np.allclose(b_out, [scalarize(low_ce, (1.0, 1.0)), scalarize(high_ce, (1.0, 1.0))])
        )

    def test_eq15_running_stats_exact_welford_merge(self):
        rng = np.random.default_rng(42)
        data = rng.normal(loc=5.0, scale=2.5, size=500)
        stats = RunningStats()
        # Mix scalar and batch updates
        stats.update(data[0])
        stats.update(data[1:100])
        stats.update(data[100:350])
        stats.update(data[350:])

        self.assertEqual(stats.count, 500)
        self.assertAlmostEqual(stats.mean, float(data.mean()), places=10)
        self.assertAlmostEqual(stats.std, float(data.std(ddof=0)), places=10)

        z = stats.standardize(data)
        self.assertAlmostEqual(float(z.mean()), 0.0, places=10)
        self.assertAlmostEqual(float(z.std(ddof=0)), 1.0, places=10)

        # Checkpoint round-trip
        restored = RunningStats()
        restored.load_state_dict(stats.state_dict())
        self.assertEqual(restored.count, stats.count)
        self.assertAlmostEqual(restored.mean, stats.mean, places=12)
        self.assertAlmostEqual(restored.std, stats.std, places=12)


if __name__ == "__main__":
    unittest.main()
