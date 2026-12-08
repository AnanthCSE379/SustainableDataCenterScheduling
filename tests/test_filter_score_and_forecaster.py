"""Unit tests for Kubernetes Filter-Score scheduler and causal carbon forecasters."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.carbon_forecaster import (
    CausalHourlyGrid,
    GBDTCarbonForecaster,
    LSTMCarbonForecaster,
    OracleCarbonForecaster,
    PersistenceCarbonForecaster,
    build_predicted_window_table,
    eval_carbon_easy_with_forecaster,
    eval_exp10_with_forecaster,
    eval_filter_score_with_forecaster,
    evaluate_forecaster_accuracy,
)
from src.data import Carbon, Job, Outcome, Request
from src.environment import SchedulingEnv
from src.evaluate import rollout, run_queue_baseline
from src.filter_score import FilterScoreConfig, FilterScorePolicy, standard_filter_score_suite


def _make_synthetic_carbon(
    start_utc: float = 1_620_000_000.0, n_days: int = 18, step: float = 900.0
) -> Carbon:
    """Synthetic diurnal + weekend + AR(1) mean-reverting carbon trace."""
    n = int(round(n_days * 86400.0 / step))
    times = start_utc + np.arange(n, dtype=np.float64) * step
    hod = (times % 86400.0) / 3600.0
    dow = (np.floor(times / 86400.0) + 3.0) % 7.0
    diurnal = 240.0 + 70.0 * np.sin(2.0 * np.pi * (hod - 7.0) / 24.0)
    weekend = np.where(dow >= 5.0, -35.0, 0.0)
    # Slow predictable mean-reverting wave (period ~4 days)
    wave = 30.0 * np.sin(2.0 * np.pi * (times - start_utc) / (4.0 * 86400.0))
    vals = np.maximum(50.0, diurnal + weekend + wave)
    return Carbon(times, vals)


def _make_jobs(start_utc: float) -> list[Job]:
    specs = [
        (1, 0.0, 4, 7200.0),
        (2, 600.0, 8, 14400.0),
        (3, 1200.0, 2, 1800.0),
        (4, 3600.0, 4, 10800.0),
        (5, 7200.0, 8, 18000.0),
        (6, 10800.0, 2, 3600.0),
        (7, 14400.0, 4, 7200.0),
        (8, 21600.0, 8, 14400.0),
    ]
    jobs: list[Job] = []
    for jid, off, gpus, rt in specs:
        sub = start_utc + off
        jobs.append(
            Job(
                request=Request(
                    job_id=jid,
                    submit=sub,
                    nodes=max(1, (gpus + 3) // 4),
                    cores=gpus * 4,
                    gpus=gpus,
                    walltime=rt,
                ),
                outcome=Outcome(runtime=rt, original_start=sub, original_end=sub + rt),
            )
        )
    return jobs


def _make_topology() -> dict:
    return dict(
        node_counts=[4, 4, 2, 2],  # VC caps: 16, 16, 8, 8 GPUs
        carbon_multipliers=[1.20, 1.05, 1.00, 1.15],
        gpus_per_node=4,
    )


class _DummyQStats:
    count = 10
    mean = 0.0
    std = 1.0


class _DummyAgent:
    q_stats = _DummyQStats()


class _DummyScheduler:
    """Deterministic linear-Q scheduler stub matching EDRLScheduler batched interface."""

    def __init__(self, state_dim: int, action_dim: int, n_agents: int = 3):
        self.device = torch.device("cpu")
        self.agents = [_DummyAgent() for _ in range(n_agents)]
        rng = np.random.default_rng(7)
        self.W = torch.tensor(
            rng.normal(0.0, 0.2, size=(n_agents, state_dim, action_dim)), dtype=torch.float32
        )

    def _batched_net(self, x_exp: torch.Tensor) -> torch.Tensor:
        # x_exp: (n_agents, k_pol, state_dim) -> (n_agents, k_pol, action_dim)
        return torch.einsum("nks,nsa->nka", x_exp, self.W)


class TestFilterScoreScheduler(unittest.TestCase):
    def test_stage1_capacity_filter_and_stage2_plugins(self) -> None:
        start = 1_620_000_000.0
        carbon = _make_synthetic_carbon(start, n_days=4)
        top = _make_topology()  # caps: [16, 16, 8, 8], factors: [1.20, 1.05, 1.00, 1.15]
        # Job 1 needs 12 GPUs -> only VCs 0 and 1 are capacity-feasible
        jobs = [
            Job(
                Request(1, start, 3, 12, 12, 3600.0),
                Outcome(3600.0, start, start + 3600.0),
            ),
            Job(
                Request(2, start + 60.0, 1, 4, 4, 3600.0),
                Outcome(3600.0, start + 60.0, start + 3660.0),
            ),
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=12,
            start=start,
            arrivals_end=start + 86400.0,
            topology=top,
        )

        # Carbon-only picks VC 1 (factor 1.05) over VC 0 (1.20); VCs 2,3 filtered out (<12 GPUs)
        pol_c = FilterScorePolicy(FilterScoreConfig("c_only", w_carbon=1.0, w_load=0.0, w_wait=0.0))
        survivors, _ = pol_c.score_vcs(env)
        self.assertEqual(survivors, [0, 1])
        self.assertEqual(pol_c.act(env), 1)
        env.step(1)  # VC 1 now has 4/16 free (0.25 free); VC 0 has 16/16; VC 2,3 have 8/8

        # For 4-GPU job 2:
        # - LeastAllocated (w_load=1, bin_pack=False) picks VC 0 (free_after = 12/16 = 0.75)
        pol_la = FilterScorePolicy(
            FilterScoreConfig("la", w_carbon=0.0, w_load=1.0, w_wait=0.0, bin_pack=False)
        )
        self.assertEqual(pol_la.act(env), 0)

        # - MostAllocated (w_load=1, bin_pack=True) picks VC 1 (free_after = 0/16 = 0.0 -> score 1.0)
        pol_ma = FilterScorePolicy(
            FilterScoreConfig("ma", w_carbon=0.0, w_load=1.0, w_wait=0.0, bin_pack=True)
        )
        self.assertEqual(pol_ma.act(env), 1)

        # - Carbon-only picks VC 2 (factor 1.00)
        self.assertEqual(pol_c.act(env), 2)

    def test_spatio_temporal_filter_score_defers_and_verifies(self) -> None:
        start = 1_620_000_000.0
        # High CI at t=0..6h (400 g), low CI at t=6h..24h (100 g)
        times = start + np.arange(0, 4 * 96, dtype=np.float64) * 900.0
        vals = np.where((times - start) < 6 * 3600.0, 400.0, 100.0)
        carbon = Carbon(times, vals)
        jobs = _make_jobs(start)
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)

        env_spatial = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=12,
            start=start,
            arrivals_end=start + 86400.0,
            topology=_make_topology(),
            state_mode="paper_ci_window_effective_wait",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=3600.0,
        )
        env_st = env_spatial.clone_empty()

        m_sp = rollout(
            env_spatial,
            FilterScorePolicy(FilterScoreConfig("sp", w_carbon=0.8, w_load=0.1, w_wait=0.1)),
        )
        m_st = rollout(
            env_st,
            FilterScorePolicy(
                FilterScoreConfig(
                    "st",
                    w_carbon=0.8,
                    w_load=0.1,
                    w_wait=0.1,
                    allow_defer=True,
                    defer_threshold_gh=8.0,
                    min_defer_runtime=3600.0,
                    w_defer_ci=1.0,
                    w_defer_occ=0.20,
                    w_defer_qos=0.10,
                )
            ),
        )
        self.assertGreater(m_st["total_defer_actions"], 0)
        self.assertLess(m_st["cohort_carbon_kg"], m_sp["cohort_carbon_kg"])

    def test_standard_suite_all_verify(self) -> None:
        start = 1_620_000_000.0
        carbon = _make_synthetic_carbon(start, n_days=5)
        base_env = SchedulingEnv(
            jobs=_make_jobs(start),
            carbon=carbon,
            capacity=12,
            start=start,
            arrivals_end=start + 86400.0,
            topology=_make_topology(),
            state_mode="paper_ci_window_effective_wait",
            defer_horizons=(3600.0, 10800.0, 21600.0, 43200.0, 86400.0),
            max_total_defer=86400.0,
            min_defer_runtime=3600.0,
        )
        for cfg in standard_filter_score_suite():
            env = base_env.clone_empty()
            m = rollout(env, FilterScorePolicy(cfg))
            self.assertEqual(m["jobs"], len(base_env.jobs))
            self.assertGreater(m["cohort_carbon_kg"], 0.0)


class TestCausalCarbonForecasters(unittest.TestCase):
    def test_strict_causality_and_zero_leakage_cutoff(self) -> None:
        start = 1_620_000_000.0
        carbon_clean = _make_synthetic_carbon(start, n_days=18, step=900.0)
        train_end_utc = start + 12.0 * 86400.0

        # Corrupt carbon strictly after train_end_utc to verify zero target leakage in fit()
        vals_corrupt_post_train = carbon_clean.values.copy()
        vals_corrupt_post_train[carbon_clean.times >= train_end_utc] += 500.0
        carbon_post_train = Carbon(carbon_clean.times, vals_corrupt_post_train)

        gbdt_a = GBDTCarbonForecaster(n_estimators=20, max_depth=3, seed=0).fit(
            carbon_clean, train_end_utc
        )
        gbdt_b = GBDTCarbonForecaster(n_estimators=20, max_depth=3, seed=0).fit(
            carbon_post_train, train_end_utc
        )
        lstm_a = LSTMCarbonForecaster(epochs=6, hidden_dim=16, num_layers=1, seed=0).fit(
            carbon_clean, train_end_utc
        )
        lstm_b = LSTMCarbonForecaster(epochs=6, hidden_dim=16, num_layers=1, seed=0).fit(
            carbon_post_train, train_end_utc
        )

        grid_clean = CausalHourlyGrid.from_carbon(carbon_clean)
        anchor_idx = grid_clean.index_at_or_before(start + 14.0 * 86400.0)
        anchor_t = float(grid_clean.times[anchor_idx])

        # 1. Fit zero-leakage check: models trained with corrupted post-cutoff trace are identical
        np.testing.assert_allclose(
            gbdt_a.predict_72h(grid_clean, anchor_idx),
            gbdt_b.predict_72h(grid_clean, anchor_idx),
            atol=1e-10,
        )
        np.testing.assert_allclose(
            lstm_a.predict_72h(grid_clean, anchor_idx),
            lstm_b.predict_72h(grid_clean, anchor_idx),
            atol=1e-6,
        )

        # 2. Inference strict-causality check: corrupting carbon strictly > anchor_t has 0.0 effect
        vals_future_corrupt = carbon_clean.values.copy()
        vals_future_corrupt[carbon_clean.times > anchor_t] += 900.0
        grid_future_corrupt = CausalHourlyGrid.from_carbon(
            Carbon(carbon_clean.times, vals_future_corrupt)
        )
        for model in (PersistenceCarbonForecaster(), gbdt_a, lstm_a):
            p1 = model.predict_72h(grid_clean, anchor_idx)
            p2 = model.predict_72h(grid_future_corrupt, anchor_idx)
            np.testing.assert_allclose(p1, p2, atol=1e-10, err_msg=f"leakage in {model.name}")

    def test_gbdt_and_lstm_beat_persistence_on_synthetic_wave(self) -> None:
        start = 1_620_000_000.0
        carbon = _make_synthetic_carbon(start, n_days=24, step=900.0)
        train_end_utc = start + 18.0 * 86400.0
        grid = CausalHourlyGrid.from_carbon(carbon)

        pers = PersistenceCarbonForecaster()
        gbdt = GBDTCarbonForecaster(n_estimators=45, max_depth=4, learning_rate=0.08, seed=0).fit(
            carbon, train_end_utc
        )
        lstm = LSTMCarbonForecaster(epochs=25, hidden_dim=32, num_layers=1, lr=3e-3, seed=0).fit(
            carbon, train_end_utc
        )

        eval_anchors = [
            grid.index_at_or_before(start + (18.0 + d) * 86400.0 + h * 3600.0)
            for d in range(3)
            for h in range(0, 24, 2)
        ]
        oracle_p = OracleCarbonForecaster().predict_batch_72h(grid, eval_anchors)[:, 1:49]
        mae_pers = float(np.mean(np.abs(pers.predict_batch_72h(grid, eval_anchors)[:, 1:49] - oracle_p)))
        mae_gbdt = float(np.mean(np.abs(gbdt.predict_batch_72h(grid, eval_anchors)[:, 1:49] - oracle_p)))
        mae_lstm = float(np.mean(np.abs(lstm.predict_batch_72h(grid, eval_anchors)[:, 1:49] - oracle_p)))

        self.assertLess(mae_gbdt, mae_pers)
        self.assertLess(mae_lstm, mae_pers)

    def test_oracle_parity_and_non_oracle_scheduler_wrappers(self) -> None:
        start = 1_620_000_000.0
        carbon = _make_synthetic_carbon(start, n_days=16, step=900.0)
        train_end_utc = start + 11.0 * 86400.0
        day_start = start + 12.0 * 86400.0
        jobs = _make_jobs(day_start)
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)

        base_env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=12,
            start=day_start,
            arrivals_end=day_start + 86400.0,
            topology=_make_topology(),
            state_mode="paper_ci_window_effective_wait",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=3600.0,
        )

        # 1. OracleCarbonForecaster window table matches base_env._window_forecast identically
        oracle = OracleCarbonForecaster()
        tab = build_predicted_window_table(oracle, carbon, jobs, horizons)
        np.testing.assert_allclose(tab, base_env._window_forecast, atol=1e-6)

        # 2. Carbon-Aware EASY wrapper with Oracle matches run_queue_baseline identically
        m_ref = run_queue_baseline(
            base_env.clone_empty(),
            kind="carbon_easy",
            hold_threshold_gh=8.0,
            hold_cap_hours=24.0,
            lookahead_horizons=horizons,
            min_hold_runtime=3600.0,
        )
        env_wrap_oracle = eval_carbon_easy_with_forecaster(
            base_env,
            oracle,
            hold_threshold_gh=8.0,
            hold_cap_hours=24.0,
            lookahead_horizons=horizons,
            min_hold_runtime=3600.0,
        )
        m_wrap = env_wrap_oracle.metrics(verify=False)
        self.assertAlmostEqual(m_ref["cohort_carbon_kg"], m_wrap["cohort_carbon_kg"], places=6)
        self.assertAlmostEqual(m_ref["mean_qos"], m_wrap["mean_qos"], places=6)

        # 3. Exp10 wrapper with Oracle vs GBDT vs Persistence all verify cleanly
        sched = _DummyScheduler(base_env.state_dim, base_env.action_dim)
        policies = [("ws_test", "step_gh", [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 8.0)]
        gbdt = GBDTCarbonForecaster(n_estimators=15, max_depth=3, seed=0).fit(carbon, train_end_utc)
        grid = CausalHourlyGrid.from_carbon(carbon)

        for fc in (oracle, PersistenceCarbonForecaster(), gbdt):
            envs_rl = eval_exp10_with_forecaster(sched, base_env, fc, policies, grid=grid)
            m_rl = envs_rl["ws_test"].metrics(verify=True)
            self.assertEqual(m_rl["jobs"], len(jobs))
            self.assertGreater(m_rl["cohort_carbon_kg"], 0.0)

            env_ce = eval_carbon_easy_with_forecaster(
                base_env,
                fc,
                hold_threshold_gh=8.0,
                hold_cap_hours=24.0,
                lookahead_horizons=horizons,
                min_hold_runtime=3600.0,
                grid=grid,
            )
            self.assertEqual(env_ce.metrics(verify=False)["jobs"], len(jobs))

            env_fs = eval_filter_score_with_forecaster(
                base_env,
                FilterScoreConfig(
                    "st_fc",
                    w_carbon=0.8,
                    w_load=0.1,
                    w_wait=0.1,
                    allow_defer=True,
                    defer_threshold_gh=8.0,
                ),
                fc,
                grid=grid,
            )
            self.assertEqual(env_fs.metrics(verify=True)["jobs"], len(jobs))


if __name__ == "__main__":
    unittest.main()
