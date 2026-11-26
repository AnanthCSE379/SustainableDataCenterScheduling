"""Unit tests for data loading and exact carbon-intensity integration (Eq. 8)."""

from __future__ import annotations

import unittest
import numpy as np

from src.data import Carbon, Outcome, PUESeries, gpu_branch_cost, profile_cost, resolve_gpu_demand


class TestDataAndCarbon(unittest.TestCase):
    def test_carbon_integration_resolutions_and_exactness(self):
        for step in (300.0, 900.0, 1800.0):
            n = int(86400 // step)
            times = np.arange(0, 86400, step, dtype=np.float64)
            vals = np.linspace(100.0, 400.0, n)
            c = Carbon(times, vals)
            self.assertEqual(c.step, step)
            # Constant-slice check inside bin 0
            self.assertAlmostEqual(
                c.integrate_hours([0.0], [step])[0], vals[0] * (step / 3600.0), places=9
            )
            # Full-day integral equals mean CI * 24 hours
            full_day = c.integrate_hours([0.0], [86400.0])[0]
            self.assertAlmostEqual(full_day, float(vals.mean()) * 24.0, places=7)

    def test_carbon_diurnal_wrap_prevents_tail_crashes(self):
        times = np.arange(0, 2 * 86400, 300.0, dtype=np.float64)
        vals = np.where(times < 86400, 100.0, 250.0)
        c = Carbon(times, vals)
        # Beyond end with allow_wrap=False raises ValueError
        with self.assertRaises(ValueError):
            c.at(2 * 86400 + 600.0, allow_wrap=False)
        # Beyond end with allow_wrap=True repeats last 24h cycle (250.0)
        self.assertAlmostEqual(c.at(2 * 86400 + 600.0, allow_wrap=True), 250.0)
        integ = c.integrate_hours([2 * 86400 - 1800.0], [2 * 86400 + 1800.0])[0]
        self.assertAlmostEqual(integ, 250.0 * 1.0, places=9)

    def test_gpu_branch_cost_600w_paper_formula(self):
        c = Carbon(np.arange(0, 86400, 300.0), np.full(288, 200.0))
        # 2 GPUs x 1 hour x 0.6 kW = 1.2 kWh; 1.2 kWh * 200 gCO2/kWh = 240 gCO2
        energy_kwh, emissions_g = gpu_branch_cost(
            [0.0, 300.0], [3600.0, 3900.0], c, gpu_power_watts=600.0
        )
        self.assertAlmostEqual(energy_kwh, 1.2, places=9)
        self.assertAlmostEqual(emissions_g, 240.0, places=9)

    def test_profile_cost_matches_constant_power(self):
        c = Carbon(np.arange(0, 86400, 300.0), np.full(288, 300.0))
        out = Outcome(
            runtime=3600.0,
            original_start=0.0,
            original_end=3600.0,
            edges=np.array([0.0, 1800.0, 3600.0]),
            watts=np.array([1000.0, 2000.0], dtype=np.float32),
            quality="trace_provisional",
        )
        energy_kwh, kg = profile_cost(out, c, start=0.0)
        self.assertAlmostEqual(energy_kwh, 1.5, places=9)
        self.assertAlmostEqual(kg, 0.45, places=9)

    def test_carbon_rejects_gaps_and_negative(self):
        with self.assertRaises(ValueError):
            Carbon([0.0, 300.0, 900.0], [100.0, 100.0, 100.0])
        with self.assertRaises(ValueError):
            Carbon([0.0, 300.0], [100.0, -5.0])

    def test_resolve_gpu_demand_filters_and_rejects_inconsistent(self):
        # Valid positive GPU request accepted in all modes
        self.assertEqual(resolve_gpu_demand(4, 2, 4, "requested_only"), (4, "requested"))
        # Inconsistent (> 4*nodes, negative, non-integer) ALWAYS rejected
        self.assertEqual(resolve_gpu_demand(8, 1, 4, "all_with_proxy"), (None, "inconsistent_gpu"))
        self.assertEqual(resolve_gpu_demand(-1, 1, 4, "all_with_proxy"), (None, "inconsistent_gpu"))
        self.assertEqual(resolve_gpu_demand(1.5, 1, 4, "all_with_proxy"), (None, "inconsistent_gpu"))
        # CPU-only (0) skipped under requested_only and proxy_missing, proxied under all_with_proxy
        self.assertEqual(resolve_gpu_demand(0, 2, 4, "requested_only"), (None, "cpu_only_skipped"))
        self.assertEqual(resolve_gpu_demand(0, 2, 4, "proxy_missing"), (None, "cpu_only_skipped"))
        self.assertEqual(resolve_gpu_demand(0, 2, 4, "all_with_proxy"), (8, "cpu_only_proxy"))
        # Missing (None) skipped under requested_only, proxied under proxy_missing
        self.assertEqual(resolve_gpu_demand(None, 3, 4, "requested_only"), (None, "missing_gpu_skipped"))
        self.assertEqual(resolve_gpu_demand(None, 3, 4, "proxy_missing"), (12, "missing_gpu_proxy"))

    def test_pue_series_scaling(self):
        c = Carbon(np.arange(0, 86400, 300.0), np.full(288, 200.0))
        pue = PUESeries(np.arange(0, 86400, 60.0), np.full(1440, 1.5))
        e_base, g_base = gpu_branch_cost([0.0], [3600.0], c, gpu_power_watts=600.0)
        e_pue, g_pue = gpu_branch_cost([0.0], [3600.0], c, gpu_power_watts=600.0, pue=pue)
        self.assertAlmostEqual(e_pue, e_base * 1.5, places=9)
        self.assertAlmostEqual(g_pue, g_base * 1.5, places=9)


if __name__ == "__main__":
    unittest.main()
