"""Unit tests for CVaR-Constrained Primal-Dual Lagrangian AC-D3QN."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.cvar_lagrangian_d3qn import (
    CVaRLagrangianAgent,
    CVaRLagrangianConfig,
    CVaRLagrangianPolicy,
    empirical_var_cvar,
    train_cvar_episode,
)
from src.data import Carbon, Job, Outcome, Request
from src.environment import SchedulingEnv
from src.evaluate import rollout


def _make_env(start: float = 1_620_000_000.0) -> SchedulingEnv:
    times = start + np.arange(0, 4 * 96, dtype=np.float64) * 900.0
    hod = (times % 86400.0) / 3600.0
    vals = 260.0 + 90.0 * np.sin(2.0 * np.pi * (hod - 6.0) / 24.0)
    carbon = Carbon(times, vals)
    top = dict(
        node_counts=[2, 2, 2, 2],
        carbon_multipliers=[1.20, 1.12, 1.05, 1.00],
        gpus_per_node=4,
    )
    jobs: list[Job] = []
    for i in range(16):
        sub = start + i * 1800.0
        gpus = 4 if i % 3 == 0 else 2
        rt = 7200.0 if i % 2 == 0 else 1800.0
        jobs.append(
            Job(
                Request(i + 1, sub, max(1, (gpus + 3) // 4), gpus * 4, gpus, rt),
                Outcome(rt, sub, sub + rt),
            )
        )
    return SchedulingEnv(
        jobs=jobs,
        carbon=carbon,
        capacity=8,
        start=start,
        arrivals_end=start + 86400.0,
        topology=top,
        state_mode="paper_ci_window_effective_wait",
        reward_mode="additive_energy_weighted",
        defer_horizons=(3600.0, 10800.0, 21600.0, 43200.0),
        max_total_defer=43200.0,
        min_defer_runtime=3600.0,
    )


class TestCVaRLagrangianD3QN(unittest.TestCase):
    def test_empirical_cvar_matches_rockafellar_uryasev_minimum(self) -> None:
        rng = np.random.default_rng(42)
        for n in (17, 50, 200):
            costs = rng.exponential(scale=0.3, size=n)
            for alpha in (0.80, 0.90, 0.95):
                var_a, cvar_a = empirical_var_cvar(costs, alpha=alpha)
                # Rockafellar-Uryasev variational objective minimized over all sample points
                ru_vals = [
                    float(eta + np.mean(np.maximum(0.0, costs - eta)) / (1.0 - alpha))
                    for eta in costs
                ]
                ru_min = min(ru_vals)
                self.assertAlmostEqual(cvar_a, ru_min, places=10)
                self.assertGreaterEqual(cvar_a + 1e-12, var_a)

    def test_pid_dual_ascent_warmup_direction_and_bounds(self) -> None:
        env = _make_env()
        cfg = CVaRLagrangianConfig(
            alpha=0.95,
            cvar_budget=0.50,
            lambda_init=0.20,
            lambda_max=1.50,
            lambda_lr=0.10,
            pid_kp=0.10,
            pid_kd=0.05,
            dual_warmup_episodes=2,
            seed=0,
        )
        agent = CVaRLagrangianAgent(
            state_dim=env.state_dim,
            action_dim=env.action_dim,
            vc_factors=env.factors.tolist(),
            defer_horizons=env.defer_horizons,
            vc_capacities=env.vc_capacities.tolist(),
            config=cfg,
        )
        high_costs = np.linspace(0.0, 1.0, 100)  # CVaR_95 > 0.95 > 0.50
        low_costs = np.zeros(100)  # CVaR_95 = 0.0 < 0.50

        # Warmup episodes: eta updates, lambda remains frozen at lambda_init
        for _ in range(2):
            info = agent.end_episode(high_costs)
            self.assertAlmostEqual(info["lam"], 0.20, places=10)
            self.assertGreater(info["eta"], 0.0)

        # Post-warmup violation -> lambda rises strictly
        lam_before = agent.lam
        agent.end_episode(high_costs)
        self.assertGreater(agent.lam, lam_before)

        # Repeated violations clamp at lambda_max
        for _ in range(40):
            agent.end_episode(high_costs)
        self.assertLessEqual(agent.lam, cfg.lambda_max + 1e-12)
        self.assertAlmostEqual(agent.lam, cfg.lambda_max, places=6)

        # Repeated feasible episodes drive lambda back down to 0
        for _ in range(60):
            agent.end_episode(low_costs)
        self.assertAlmostEqual(agent.lam, 0.0, places=10)

    def test_training_save_load_roundtrip_and_verified_rollout(self) -> None:
        for cost_mode in ("qos_shortfall", "wait_hours"):
            env = _make_env()
            cfg = CVaRLagrangianConfig(
                alpha=0.95,
                cvar_budget=0.60 if cost_mode == "qos_shortfall" else 4.0,
                cost_mode=cost_mode,
                batch_size=8,
                learning_starts=8,
                update_every=2,
                buffer_size=500,
                dual_warmup_episodes=1,
                seed=3,
            )
            agent = CVaRLagrangianAgent(
                state_dim=env.state_dim,
                action_dim=env.action_dim,
                vc_factors=env.factors.tolist(),
                defer_horizons=env.defer_horizons,
                vc_capacities=env.vc_capacities.tolist(),
                config=cfg,
            )
            for _ in range(3):
                ep = train_cvar_episode(agent, env)
                self.assertEqual(ep["jobs"], len(env.jobs))
                self.assertTrue(np.isfinite(ep["mean_loss_r"]))
                self.assertTrue(np.isfinite(ep["mean_loss_c"]))
            self.assertGreater(agent.updates, 0)

            obs = env.reset()
            qr1, qc1 = agent.q_rc(obs)
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / f"cvar_{cost_mode}.pt"
                agent.save(ckpt, env.topology, metadata=dict(tag=cost_mode))
                loaded, top_out, meta_out = CVaRLagrangianAgent.load(ckpt)
                self.assertEqual(meta_out["tag"], cost_mode)
                self.assertEqual(top_out["node_counts"], env.topology["node_counts"])
                self.assertAlmostEqual(loaded.eta, agent.eta, places=10)
                self.assertAlmostEqual(loaded.lam, agent.lam, places=10)
                qr2, qc2 = loaded.q_rc(obs)
                np.testing.assert_allclose(qr1, qr2, atol=1e-6)
                np.testing.assert_allclose(qc1, qc2, atol=1e-6)

                m = rollout(env.clone_empty(), CVaRLagrangianPolicy(loaded))
                self.assertEqual(m["jobs"], len(env.jobs))
                self.assertGreater(m["cohort_carbon_kg"], 0.0)


if __name__ == "__main__":
    unittest.main()
