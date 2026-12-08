"""Unit & integration tests for:
- Single-step interval-gap DEFER placement (Cleanest-Idle-at-(t + h), zero overlap,
  short jobs filling [now, t + h) gaps with zero wait, anti-congestion VC spillover)
- Short-job protection via min_defer_runtime masking
- 16-dim paper_ci_forecast state (12 paper_ci + 4 horizon-aligned relative CI deltas)
- Same-scale additive_relative reward mode (r_CE = 1 - actual/ref, linear dot product)
- End-to-end standard single-step Bellman training, checkpoint resume, and Pareto evaluation
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.data import Carbon, Job, Outcome, Request
from src.environment import SchedulingEnv, virtual_topology
from src.evaluate import EDRLScheduler, Heuristic, rollout
from src.model import BatchedD3QNEnsemble, D3QN, D3QNConfig, SharedReplayBuffer
from src.rewards import additive_reward_vector, relative_carbon_reward, scalarize
from src.train import train_edrl


def _make_synthetic_carbon(t0: float = 0.0, hours: int = 72) -> Carbon:
    step = 300.0
    n = int(hours * 3600 // step)
    times = t0 + np.arange(n, dtype=np.float64) * step
    # High CI near t=0 (300 g/kWh), drops steeply toward t=6h (150 g/kWh), rises after
    vals = 225.0 + 75.0 * np.cos(2.0 * np.pi * (times - t0) / 86400.0)
    return Carbon(times, vals)


def _make_job(jid: int, submit: float, gpus: int, runtime: float) -> Job:
    nodes = max(1, (gpus + 3) // 4)
    return Job(
        request=Request(
            job_id=jid,
            submit=submit,
            nodes=nodes,
            cores=nodes * 32,
            gpus=gpus,
            walltime=runtime * 2.0,
        ),
        outcome=Outcome(
            runtime=runtime,
            original_start=submit,
            original_end=submit + runtime,
        ),
    )


class TestCustomMechanisms(unittest.TestCase):
    def test_single_step_interval_gap_packing_and_zero_overlap(self):
        """Long job deferred to [3h, 6h] leaves [0, 3h) open for short jobs with 0 wait,
        while an overlapping 4h job cleanly avoids [3h, 6h] with zero GPU overlap.
        """
        carbon = _make_synthetic_carbon()
        # 2 VCs, each 4 GPUs (1 node); VC 1 is strictly cleaner (1.02 vs 1.18)
        topo = dict(
            node_counts=[1, 1],
            vc_gpus=[4, 4],
            carbon_multipliers=[1.18, 1.02],
            gpus_per_node=4,
            seed=0,
        )
        jobs = [
            _make_job(1, 0.0, gpus=4, runtime=10800.0),      # 3h long job -> DEFER_3h to [3h, 6h] on VC 1
            _make_job(2, 600.0, gpus=4, runtime=3600.0),     # 1h job fits in [600, 4200] gap on VC 1
            _make_job(3, 4500.0, gpus=4, runtime=14400.0),   # 4h job does not fit before 10800, starts at 21600
            _make_job(4, 5000.0, gpus=4, runtime=60.0),      # 60s job has DEFER masked; fits in [5000, 5060] gap
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=2,
            start=0.0,
            topology=topo,
            state_mode="paper_ci",
            defer_horizons=(900.0, 10800.0),
            max_total_defer=21600.0,
            min_defer_runtime=3600.0,
        )
        obs0 = env.reset()
        self.assertEqual(env.state_dim, 6)  # 3 + 2 + 1
        self.assertEqual(env.action_dim, 4)  # 2 VCs + 2 defers
        self.assertEqual(obs0.shape, (6,))

        # Job 1 (runtime=3h >= 1h) can defer; action 3 = DEFER_3h -> picks cleanest VC 1 at [10800, 21600]
        self.assertTrue(env.mask()[2] and env.mask()[3])
        obs1, _, done, _, info1 = env.step(3)
        self.assertFalse(done)
        self.assertTrue(info1["deferred"])
        self.assertEqual(info1["virtual_cluster"], 1)
        self.assertAlmostEqual(info1["wait_seconds"], 10800.0)
        self.assertAlmostEqual(info1["qos"], 10800.0 / (10800.0 + 10800.0))
        # At t=600, VC 1 still has 4 idle GPUs because the booking starts at 10800
        self.assertAlmostEqual(float(obs1[3]), 4.0)
        self.assertAlmostEqual(float(obs1[4]), 4.0)

        # Job 2 (1h at t=600) fits into the [600, 4200] gap on VC 1 with zero wait
        _, _, done, _, info2 = env.step(1)
        self.assertFalse(done)
        self.assertAlmostEqual(info2["wait_seconds"], 0.0)
        self.assertAlmostEqual(info2["qos"], 1.0)

        # Job 3 (4h at t=4500) does not fit before 10800, so it starts at 21600
        _, _, done, _, info3 = env.step(1)
        self.assertFalse(done)
        self.assertAlmostEqual(env.starts[3], 21600.0)
        self.assertAlmostEqual(info3["wait_seconds"], 21600.0 - 4500.0)

        # Job 4 (60s < min_defer_runtime) has DEFER actions masked out
        mask4 = env.mask()
        self.assertFalse(mask4[2] or mask4[3])
        # Still fits into the free [5000, 5060] gap before Job 1
        _, _, done, _, info4 = env.step(1)
        self.assertTrue(done)
        self.assertAlmostEqual(info4["wait_seconds"], 0.0)
        self.assertAlmostEqual(info4["qos"], 1.0)

        # Confirm all 4 bookings on VC 1 are non-overlapping
        m = env.metrics()
        self.assertEqual(m["jobs"], 4)
        self.assertEqual(m["completed"], 4)
        self.assertEqual(m["deferred_jobs"], 1)
        self.assertEqual(m["total_defer_actions"], 1)

    def test_defer_anti_congestion_spillover_to_next_cleanest_vc(self):
        """Once cleanest VC fills up at t + h, the next DEFER_h spills to the next cleanest VC
        at t + h instead of piling onto the congested cleanest VC.
        """
        carbon = _make_synthetic_carbon()
        topo = dict(
            node_counts=[1, 1, 1],
            vc_gpus=[4, 4, 4],
            carbon_multipliers=[1.19, 1.01, 1.05],  # cleanest: VC 1 (1.01), then VC 2 (1.05), then VC 0 (1.19)
            gpus_per_node=4,
            seed=0,
        )
        jobs = [
            _make_job(1, 0.0, gpus=4, runtime=7200.0),
            _make_job(2, 10.0, gpus=4, runtime=7200.0),
            _make_job(3, 20.0, gpus=4, runtime=7200.0),
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=3,
            start=0.0,
            topology=topo,
            state_mode="paper_ci",
            defer_horizons=(3600.0,),
            min_defer_runtime=3600.0,
        )
        env.reset()
        _, _, _, _, i1 = env.step(3)  # DEFER_1h -> VC 1 (1.01) at t=3600
        _, _, _, _, i2 = env.step(3)  # VC 1 busy at 3610, spills to VC 2 (1.05)
        _, _, done, _, i3 = env.step(3)  # VC 1 and 2 busy, spills to VC 0 (1.19)
        self.assertTrue(done)
        self.assertEqual([i1["virtual_cluster"], i2["virtual_cluster"], i3["virtual_cluster"]], [1, 2, 0])
        self.assertAlmostEqual(i1["wait_seconds"], 3600.0)
        self.assertAlmostEqual(i2["wait_seconds"], 3600.0)
        self.assertAlmostEqual(i3["wait_seconds"], 3600.0)
        env.metrics()

    def test_paper_ci_forecast_16dim_exact_deltas(self):
        carbon = _make_synthetic_carbon()
        topo = virtual_topology(capacity_nodes=32, largest_job_gpus=16, count=8, seed=0)
        jobs = [_make_job(1, 0.0, gpus=8, runtime=7200.0)]
        horizons = (900.0, 3600.0, 10800.0, 21600.0)
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=32,
            start=0.0,
            topology=topo,
            state_mode="paper_ci_forecast",
            defer_horizons=horizons,
            max_total_defer=21600.0,
            min_defer_runtime=3600.0,
        )
        obs0 = env.reset()
        # 12 (paper_ci) + 4 (relative CI deltas) = 16 dims (no elapsed_wait_frac in 1-step DEFER)
        self.assertEqual(env.state_dim, 16)
        self.assertEqual(len(env.observation_scale()), 16)
        self.assertEqual(obs0.shape, (16,))
        ci0 = carbon.at(0.0)
        for idx, h in enumerate(horizons):
            expected = (carbon.at(h) - ci0) / ci0
            self.assertAlmostEqual(float(obs0[12 + idx]), expected, places=5)

    def test_additive_relative_reward_math_and_defer_directionality(self):
        """Verify additive_relative rewards give strictly positive gain when deferring into
        cleaner CI and strictly negative gain when deferring into dirtier CI for Agent 0 (1.8, 0.2).
        """
        # Unit check on relative_carbon_reward & additive scalarize
        self.assertAlmostEqual(relative_carbon_reward(850.0, 1000.0), 0.15)
        self.assertAlmostEqual(relative_carbon_reward(1100.0, 1000.0), -0.10)
        v = additive_reward_vector(850.0, 1000.0, 0.75)
        self.assertAlmostEqual(float(scalarize(v, (1.8, 0.2), reward_mode="additive_relative")), 1.8 * 0.15 + 0.2 * 0.75)

        # Build a 2-phase carbon trace:
        #   t in [0, 3h): high CI = 300 g/kWh
        #   t in [3h, 12h): low CI = 200 g/kWh (-33.3%)
        #   t in [12h, 36h): high CI = 320 g/kWh (+60%)
        step = 300.0
        times = np.arange(int(48 * 3600 // step), dtype=np.float64) * step
        vals = np.where(times < 10800.0, 300.0, np.where(times < 43200.0, 200.0, 320.0))
        carbon = Carbon(times, vals)
        topo = dict(node_counts=[4, 4], vc_gpus=[16, 16], carbon_multipliers=[1.0, 1.0], gpus_per_node=4, seed=0)

        # Job A arrives at t=0 (high CI=300, falling to 200 at t+3h); runtime=6h (21600s)
        job_falling = _make_job(1, 0.0, gpus=4, runtime=21600.0)
        env_place = SchedulingEnv([job_falling], carbon, 8, 0.0, topology=topo, reward_mode="additive_relative", defer_horizons=(10800.0,))
        env_place.reset()
        _, r_place, _, _, _ = env_place.step(0)

        env_defer = SchedulingEnv([job_falling], carbon, 8, 0.0, topology=topo, reward_mode="additive_relative", defer_horizons=(10800.0,))
        env_defer.reset()
        _, r_defer, _, _, _ = env_defer.step(2)  # DEFER_3h runs [3h, 9h] at CI=200

        p_place = scalarize(r_place, (1.8, 0.2), reward_mode="additive_relative")
        p_defer = scalarize(r_defer, (1.8, 0.2), reward_mode="additive_relative")
        self.assertGreater(p_defer, p_place)

        # Job B arrives at t=32400 (9h, low CI=200, rising to 320 at t+3h=12h); runtime=6h
        job_rising = _make_job(2, 32400.0, gpus=4, runtime=21600.0)
        env_p2 = SchedulingEnv([job_rising], carbon, 8, 0.0, topology=topo, reward_mode="additive_relative", defer_horizons=(10800.0,))
        env_p2.reset()
        _, rp2, _, _, _ = env_p2.step(0)

        env_d2 = SchedulingEnv([job_rising], carbon, 8, 0.0, topology=topo, reward_mode="additive_relative", defer_horizons=(10800.0,))
        env_d2.reset()
        _, rd2, _, _, _ = env_d2.step(2)  # DEFER_3h runs [12h, 18h] at CI=320

        p_p2 = scalarize(rp2, (1.8, 0.2), reward_mode="additive_relative")
        p_d2 = scalarize(rd2, (1.8, 0.2), reward_mode="additive_relative")
        self.assertGreater(p_p2, p_d2)

    def test_heuristics_ignore_defer_actions(self):
        carbon = _make_synthetic_carbon()
        topo = virtual_topology(capacity_nodes=16, largest_job_gpus=8, count=4, seed=0)
        jobs = [_make_job(i, 60.0 * i, 4, 7200.0) for i in range(1, 10)]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=16,
            start=0.0,
            topology=topo,
            state_mode="paper_ci_forecast",
            reward_mode="additive_relative",
            defer_horizons=(900.0, 3600.0),
        )
        for kind in ("earliest_finish", "cleanest_idle", "round_robin", "lowest_carbon"):
            m = rollout(env, Heuristic(kind))
            self.assertEqual(m["completed"], len(jobs))
            self.assertEqual(m["total_defer_actions"], 0)

    def test_end_to_end_training_additive_forecast_single_step_defer(self):
        carbon = _make_synthetic_carbon()
        topo = virtual_topology(capacity_nodes=16, largest_job_gpus=8, count=4, seed=0)
        jobs = [
            _make_job(i, 300.0 * i, 4 if i % 3 else 8, 7200.0 if i % 2 else 300.0)
            for i in range(1, 25)
        ]
        config = dict(
            protocol="edrl-paper-v1",
            mode="case_study",
            case_day="2021-05-01",
            iterations=6,
            val_every=3,
            checkpoint_every=6,
            pareto_snapshot_iterations=[6],
            virtual_clusters=4,
            gpus_per_node=4,
            state_mode="paper_ci_forecast",
            reward_mode="additive_relative",
            defer_horizons=[900.0, 3600.0, 10800.0, 21600.0],
            max_total_defer=21600.0,
            min_defer_runtime=3600.0,
            preferences=[[1.8, 0.2], [1.0, 1.0], [0.2, 1.8]],
            training_ensemble_weights=[1.0, 1.0, 1.0],
            gamma=0.95,
            learning_rate=1e-4,
            tau=0.005,
            loss_type="huber",
            huber_delta=10.0,
            layer_norm=True,
            epsilon_start=0.5,
            epsilon_min=0.1,
            epsilon_decay=0.95,
            hidden=[64, 64],
            heads=[32],
            batch_size=16,
            learning_starts=32,
            replay_capacity=2000,
            update_every=4,
            max_grad_norm=10.0,
            ensemble_resolution=0.5,
            device="cpu",
            cpu_threads=1,
            seed=0,
        )

        def factory():
            return SchedulingEnv(
                jobs=jobs,
                carbon=carbon,
                capacity=16,
                start=0.0,
                topology=topo,
                state_mode="paper_ci_forecast",
                reward_mode="additive_relative",
                defer_horizons=(900.0, 3600.0, 10800.0, 21600.0),
                max_total_defer=21600.0,
                min_defer_runtime=3600.0,
            )

        with tempfile.TemporaryDirectory() as td:
            res = train_edrl(
                env_factories={"2021-05-01": factory},
                train_days=["2021-05-01"],
                eval_day="2021-05-01",
                topology=topo,
                config=config,
                run_dir=Path(td),
                verbose=False,
            )
            sched = EDRLScheduler.load(res["final_model"], device="cpu")
            pareto = sched.evaluate_pareto(factory, resolution=0.5)
            self.assertGreaterEqual(len(pareto["pareto_front"]), 1)
            self.assertTrue(all(r["completed"] == len(jobs) for r in pareto["all_solutions"]))

        # Also verify standalone D3QN learns cleanly with additive_relative negative/positive rewards
        buf = SharedReplayBuffer(capacity=100, state_dim=4, action_dim=2)
        agent = D3QN(
            state_dim=4,
            action_dim=2,
            preference=(1.8, 0.2),
            config=D3QNConfig(
                batch_size=8,
                learning_starts=16,
                replay_capacity=100,
                hidden=(16,),
                heads=(8,),
                reward_mode="additive_relative",
                loss_type="huber",
                layer_norm=True,
            ),
        )
        rng = np.random.default_rng(0)
        for _ in range(24):
            s = rng.normal(size=4).astype(np.float32)
            ns = rng.normal(size=4).astype(np.float32)
            vr = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0.1, 1.0)], dtype=np.float32)
            agent.observe_reward(vr)
            buf.append(s, int(rng.integers(0, 2)), vr, ns, False, np.ones(2, dtype=bool))
        loss = agent.learn(buf)
        self.assertIsNotNone(loss)
        self.assertTrue(np.isfinite(loss))

    def test_paper_ci_window_forecast_18dim_short_vs_long_job(self):
        """Verify 18-dim (12 + 6 horizons up to 24h) job-window average CI deltas:
        - Short jobs match point-CI deltas.
        - Long jobs integrate over [t+h, t+h+L] and expose point-CI traps (e.g. -33% point vs +10% window).
        """
        step = 300.0
        n_steps = int(72 * 3600 // step)
        times = np.arange(n_steps, dtype=np.float64) * step
        tod = times % 86400.0
        # Diurnal pattern matching concrete example:
        # [0h,3h): 300, [3h,6h): 200, [6h,12h): 350, [12h,24h): 150
        vals = np.where(
            tod < 10800.0,
            300.0,
            np.where(tod < 21600.0, 200.0, np.where(tod < 43200.0, 350.0, 150.0)),
        )
        carbon = Carbon(times, vals)
        topo = virtual_topology(capacity_nodes=32, largest_job_gpus=16, count=8, seed=0)
        horizons = (900.0, 3600.0, 10800.0, 21600.0, 43200.0, 86400.0)

        short_job = _make_job(1, 0.0, gpus=4, runtime=120.0)
        long_job = _make_job(2, 0.0, gpus=4, runtime=21600.0)  # 6h job

        env = SchedulingEnv(
            jobs=[short_job, long_job],
            carbon=carbon,
            capacity=32,
            start=0.0,
            topology=topo,
            state_mode="paper_ci_window_forecast",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
        )
        obs_short = env.reset()
        self.assertEqual(env.state_dim, 18)
        self.assertEqual(env.action_dim, 14)
        self.assertEqual(len(env.observation_scale()), 18)
        self.assertEqual(obs_short.shape, (18,))
        self.assertTrue(env.mask().all())

        # Short job (2 min at t=0): window avg equals point CI = 300
        self.assertAlmostEqual(float(obs_short[11]), 300.0, places=4)
        for idx, h in enumerate(horizons):
            expected_pt = (carbon.at(h) - 300.0) / 300.0
            self.assertAlmostEqual(float(obs_short[12 + idx]), expected_pt, places=5)

        # Step short job -> observe long 6h job at t=0
        obs_long, _, done, _, _ = env.step(0)
        self.assertFalse(done)
        # Immediate window [0h, 6h]: half 300, half 200 -> exact mean = 250
        self.assertAlmostEqual(float(obs_long[11]), 250.0, places=4)
        # Defer 3h (s[14]): runs [3h, 9h], mean CI 275 (+10%), even though point CI at 3h is 200 (-33.3%)
        self.assertAlmostEqual(float(obs_long[14]), 0.10, places=5)
        # Defer 12h (index 4 -> s[16]): runs [12h, 18h] entirely at 150 -> (150-250)/250 = -40%
        self.assertAlmostEqual(float(obs_long[16]), -0.40, places=5)
        # Verify every horizon matches exact manual integrate_hours
        for idx, h in enumerate(horizons):
            base = float(carbon.integrate_hours(0.0, 21600.0)) / 6.0
            fut = float(carbon.integrate_hours(h, h + 21600.0)) / 6.0
            self.assertAlmostEqual(float(obs_long[12 + idx]), (fut - base) / base, places=5)

        # Verify live fallback path when env.time differs from job.request.submit
        env.time = 600.0
        obs_shifted = env.observation()
        base_s = float(carbon.integrate_hours(600.0, 600.0 + 21600.0)) / 6.0
        fut_s = float(carbon.integrate_hours(600.0 + 10800.0, 600.0 + 10800.0 + 21600.0)) / 6.0
        self.assertAlmostEqual(float(obs_shifted[11]), base_s, places=4)
        self.assertAlmostEqual(float(obs_shifted[14]), (fut_s - base_s) / base_s, places=5)

    def test_24h_defer_gap_packing_and_end_to_end_training(self):
        """Verify 24h single-step DEFER leaves [0, 24h) idle for immediate jobs and trains cleanly."""
        carbon = _make_synthetic_carbon(hours=96)
        topo = dict(node_counts=[2, 2], vc_gpus=[8, 8], carbon_multipliers=[1.0, 1.1], gpus_per_node=4, seed=0)
        horizons = (900.0, 3600.0, 10800.0, 21600.0, 43200.0, 86400.0)
        jobs = [
            _make_job(1, 0.0, gpus=8, runtime=3600.0),      # deferred 24h onto VC 0 -> [24h, 25h]
            _make_job(2, 60.0, gpus=8, runtime=7200.0),     # runs immediately on VC 0 in [60s, 7260s]
            _make_job(3, 3600.0, gpus=4, runtime=1800.0),   # deferred 12h onto VC 0 -> [13h, 13.5h]
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=4,
            start=0.0,
            topology=topo,
            state_mode="paper_ci_window_forecast",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
        )
        env.reset()
        # Action 2 + 5 = 7 -> DEFER 24h (86400s)
        obs2, _, done, _, info1 = env.step(7)
        self.assertFalse(done)
        self.assertAlmostEqual(info1["wait_seconds"], 86400.0)
        # VC 0 still reports 8 idle GPUs at t=60s despite the [24h, 25h] booking
        self.assertAlmostEqual(float(obs2[3]), 8.0)
        # Place job 2 immediately on VC 0 with zero wait
        _, _, _, _, info2 = env.step(0)
        self.assertAlmostEqual(info2["wait_seconds"], 0.0)
        # Defer job 3 by 12h (action 2 + 4 = 6) -> [13h, 13.5h] on VC 0
        _, _, done, _, info3 = env.step(6)
        self.assertTrue(done)
        self.assertAlmostEqual(info3["wait_seconds"], 43200.0)
        m = env.metrics()  # invokes verify_schedule() checking zero overlap
        self.assertEqual(m["completed"], 3)
        self.assertEqual(m["total_defer_actions"], 2)

        # End-to-end 18-dim / 14-action smoke train + checkpoint reload
        topo4 = virtual_topology(capacity_nodes=16, largest_job_gpus=8, count=4, seed=0)
        tjobs = [_make_job(i, 300.0 * i, 4, 3600.0 if i % 2 else 180.0) for i in range(1, 20)]
        cfg = dict(
            protocol="edrl-paper-v1",
            mode="case_study",
            case_day="2021-05-01",
            iterations=4,
            val_every=2,
            checkpoint_every=4,
            pareto_snapshot_iterations=[4],
            virtual_clusters=4,
            gpus_per_node=4,
            state_mode="paper_ci_window_forecast",
            reward_mode="additive_relative",
            defer_horizons=list(horizons),
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
            preferences=[[1.8, 0.2], [1.0, 1.0], [0.2, 1.8]],
            training_ensemble_weights=[1.0, 1.0, 1.0],
            gamma=0.95,
            learning_rate=1e-4,
            tau=0.005,
            loss_type="huber",
            huber_delta=10.0,
            layer_norm=True,
            epsilon_start=0.5,
            epsilon_min=0.1,
            epsilon_decay=0.95,
            hidden=[64, 64],
            heads=[32],
            batch_size=16,
            learning_starts=16,
            replay_capacity=2000,
            update_every=4,
            max_grad_norm=10.0,
            ensemble_resolution=0.5,
            device="cpu",
            cpu_threads=1,
            seed=0,
        )

        def factory():
            return SchedulingEnv(
                jobs=tjobs,
                carbon=carbon,
                capacity=16,
                start=0.0,
                topology=topo4,
                state_mode="paper_ci_window_forecast",
                reward_mode="additive_relative",
                defer_horizons=horizons,
                max_total_defer=86400.0,
                min_defer_runtime=0.0,
            )

        with tempfile.TemporaryDirectory() as td:
            res = train_edrl(
                env_factories={"2021-05-01": factory},
                train_days=["2021-05-01"],
                eval_day="2021-05-01",
                topology=topo4,
                config=cfg,
                run_dir=Path(td),
                verbose=False,
            )
            sched = EDRLScheduler.load(res["final_model"], device="cpu")
            self.assertEqual(sched.metadata["config"]["state_mode"], "paper_ci_window_forecast")
            pareto = sched.evaluate_pareto(factory, resolution=0.5)
            self.assertGreaterEqual(len(pareto["pareto_front"]), 1)
            self.assertTrue(all(r["completed"] == len(tjobs) for r in pareto["all_solutions"]))

    def test_idle_heap_and_early_exit_defer_exact_equivalence(self):
        """Assert O(1) idle event heap, cleanest-first preview_defer early-exit, clone_empty,
        and record_assignments=False match brute-force step-by-step with zero drift.
        """
        carbon = _make_synthetic_carbon(hours=120)
        topo = virtual_topology(capacity_nodes=16, largest_job_gpus=8, count=4, seed=3)
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)
        rng = np.random.default_rng(42)

        # Include warm jobs occupying slots across t=0
        warm = [
            Job(
                request=Request(job_id=9001, submit=-1800.0, nodes=1, cores=4, gpus=4, walltime=7200.0),
                outcome=Outcome(runtime=5400.0, original_start=-1800.0, original_end=3600.0),
            ),
            Job(
                request=Request(job_id=9002, submit=-600.0, nodes=2, cores=8, gpus=8, walltime=7200.0),
                outcome=Outcome(runtime=4200.0, original_start=-600.0, original_end=3600.0),
            ),
        ]
        wb = {9001: [0], 9002: [4, 5]}

        jobs = []
        t_cur = 0.0
        for i in range(1, 151):
            t_cur += float(rng.integers(30, 900))
            gpus = int(rng.choice([1, 2, 4, 8]))
            rt = float(rng.choice([60.0, 300.0, 1800.0, 7200.0, 21600.0]))
            jobs.append(_make_job(i, t_cur, gpus=gpus, runtime=rt))

        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=16,
            start=0.0,
            arrivals_end=max(t_cur + 1.0, 86400.0),
            topology=topo,
            warm_jobs=warm,
            warm_bindings=wb,
            state_mode="paper_ci_window_forecast",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
        )
        env_fast = env.clone_empty(record_assignments=False)
        env.reset()

        for _ in range(len(jobs)):
            # 1) Exact idle count match against brute-force scan
            self.assertEqual(
                env._idle_gpus_per_vc(env.time),
                env._idle_gpus_per_vc_bruteforce(env.time),
            )
            mask = env.mask()
            legal = np.flatnonzero(mask)
            if rng.random() < 0.45:
                act = int(rng.integers(env.num_vcs, env.action_dim))
                # 2) Verify early-exit preview_defer matches full brute-force VC scan
                got_vc, got_ch, got_st, got_et = env.preview_defer(act)
                earliest = max(env.jobs[env.cursor].request.submit, env.time) + horizons[act - env.num_vcs]
                best_key, best_bf = None, None
                for vc in range(env.num_vcs):
                    if env.vc_capacities[vc] < env.jobs[env.cursor].gpus:
                        continue
                    ch, st, et = env._preview_vc(vc, earliest)
                    k = (round(float(st.max()), 6), round(float(st.mean()), 6), float(env.factors[vc]), vc)
                    if best_key is None or k < best_key:
                        best_key, best_bf = k, (vc, ch, st, et)
                self.assertEqual(got_vc, best_bf[0])
                np.testing.assert_array_equal(got_ch, best_bf[1])
                np.testing.assert_allclose(got_st, best_bf[2])
                np.testing.assert_allclose(got_et, best_bf[3])
            else:
                act = int(rng.choice(legal[: env.num_vcs]))

            o1, r1, d1, _, _ = env.step(act)
            o2, r2, d2, _, _ = env_fast.step(act)
            np.testing.assert_allclose(o1, o2, atol=1e-6)
            np.testing.assert_allclose(r1, r2, atol=1e-6)
            self.assertEqual(d1, d2)

        m_full = env.metrics()  # runs full verify_schedule()
        m_fast = env_fast.metrics()  # verify skipped when record_assignments=False
        self.assertAlmostEqual(m_full["cohort_carbon_kg"], m_fast["cohort_carbon_kg"], places=6)
        self.assertAlmostEqual(m_full["mean_qos"], m_fast["mean_qos"], places=6)
        self.assertAlmostEqual(m_full["mean_wait_seconds"], m_fast["mean_wait_seconds"], places=6)

    def test_option_b_split_disjoint_and_5horizon_dims(self):
        from src.train import OPTION_B_TRAIN_DAYS, OPTION_B_VAL_DAYS

        self.assertEqual(len(OPTION_B_TRAIN_DAYS), 40)
        self.assertEqual(len(OPTION_B_VAL_DAYS), 8)
        self.assertEqual(len(set(OPTION_B_TRAIN_DAYS) & set(OPTION_B_VAL_DAYS)), 0)
        self.assertLess(max(OPTION_B_TRAIN_DAYS), min(OPTION_B_VAL_DAYS))
        self.assertLess(max(OPTION_B_VAL_DAYS), "2021-07-01")
        # Confirm Jun 11-15 maintenance days excluded from both train and val
        for maint in ("2021-06-11", "2021-06-12", "2021-06-13", "2021-06-14", "2021-06-15"):
            self.assertNotIn(maint, OPTION_B_TRAIN_DAYS)
            self.assertNotIn(maint, OPTION_B_VAL_DAYS)

        carbon = _make_synthetic_carbon(hours=72)
        topo = virtual_topology(capacity_nodes=32, largest_job_gpus=16, count=8, seed=0)
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)
        env = SchedulingEnv(
            jobs=[_make_job(1, 0.0, gpus=4, runtime=1800.0)],
            carbon=carbon,
            capacity=32,
            start=0.0,
            topology=topo,
            state_mode="paper_ci_window_forecast",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
        )
        self.assertEqual(env.state_dim, 17)
        self.assertEqual(env.action_dim, 13)
        self.assertEqual(len(env.observation_scale()), 17)

    def test_may15_jun10_split_disjoint_and_counts(self):
        from src.train import MAY15_JUN10_TRAIN_DAYS, OPTION_B_VAL_DAYS

        self.assertEqual(len(MAY15_JUN10_TRAIN_DAYS), 27)
        self.assertEqual(MAY15_JUN10_TRAIN_DAYS[0], "2021-05-15")
        self.assertEqual(MAY15_JUN10_TRAIN_DAYS[-1], "2021-06-10")
        self.assertEqual(len(set(MAY15_JUN10_TRAIN_DAYS) & set(OPTION_B_VAL_DAYS)), 0)
        self.assertLess(max(MAY15_JUN10_TRAIN_DAYS), min(OPTION_B_VAL_DAYS))
        self.assertLess(max(OPTION_B_VAL_DAYS), "2021-07-01")
        for maint in ("2021-06-11", "2021-06-12", "2021-06-13", "2021-06-14", "2021-06-15"):
            self.assertNotIn(maint, MAY15_JUN10_TRAIN_DAYS)

    def test_future_occupancy_state_mode_exact_accounting(self):
        carbon = _make_synthetic_carbon(hours=96)
        topo = virtual_topology(
            capacity_nodes=16,
            largest_job_gpus=8,
            count=8,
            seed=0,
            gpus_per_node=4,
            node_labels=list(range(16)),
        )
        # 8 VCs x 8 GPUs = 64 total GPUs; top-2 clean VCs = 16 GPUs
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)
        clean_order = sorted(range(8), key=lambda v: (topo["carbon_multipliers"][v], v))
        cleanest_vc, second_vc = clean_order[0], clean_order[1]
        dirtiest_vc = clean_order[-1]

        # Warm job occupying 4 GPUs (1 node) on cleanest VC from t=0 to t=7200s (2h)
        cleanest_node = int(np.cumsum([0, *topo["node_counts"]])[cleanest_vc])
        warm = [_make_job(900, submit=-100.0, gpus=4, runtime=7300.0)]
        warm_bindings = {900: [cleanest_node]}

        jobs = [
            # Job 1: defer 3h (runs [3h, 7h), crossing both 3h and 6h bins on cleanest VC)
            _make_job(1, submit=0.0, gpus=4, runtime=14400.0),
            # Job 2: short 60s job placed immediately on dirtiest VC at t=10s (does not touch clean VC)
            _make_job(2, submit=10.0, gpus=8, runtime=3600.0),
            # Job 3: short 60s job deferred to 12h (partial bin: 60/300 = 0.2 of its GPUs in 12h bin)
            _make_job(3, submit=20.0, gpus=4, runtime=60.0),
            # Job 4: observer job at t=30s
            _make_job(4, submit=30.0, gpus=4, runtime=600.0),
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=16,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            warm_jobs=warm,
            warm_bindings=warm_bindings,
            state_mode="paper_ci_window_forecast_occ",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
        )
        self.assertEqual(env.state_dim, 27)
        self.assertEqual(env.action_dim, 13)
        scales = env.observation_scale()
        self.assertEqual(len(scales), 27)
        self.assertEqual(list(scales[-10:]), [1.0] * 10)
        self.assertEqual(env._clean_vc_indices, (cleanest_vc, second_vc))

        total_gpus = float(sum(topo["vc_gpus"]))
        clean_cap = float(topo["vc_gpus"][cleanest_vc] + topo["vc_gpus"][second_vc])

        # Initial obs at t=0: warm job covers [0, 7200s] -> 1h bin [3600, 3900) has 4 GPUs on cleanest VC
        obs0 = env.observation()
        clus0 = obs0[17:22]
        clean0 = obs0[22:27]
        np.testing.assert_allclose(clus0, [4.0 / total_gpus, 0.0, 0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(clean0, [4.0 / clean_cap, 0.0, 0.0, 0.0, 0.0], atol=1e-6)

        # Step 1: defer Job 1 by 3h (action index 8 + 1 = 9) -> booked on cleanest VC over [10800, 25200)
        obs1, _, _, _, info1 = env.step(8 + 1)
        self.assertEqual(info1["virtual_cluster"], cleanest_vc)
        # At t=10s: 1h=[3600,3900) has warm(4), 3h=[10800,11100) has job1(4), 6h=[21600,21900) has job1(4)
        np.testing.assert_allclose(
            obs1[17:22],
            [4.0 / total_gpus, 4.0 / total_gpus, 4.0 / total_gpus, 0.0, 0.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            obs1[22:27],
            [4.0 / clean_cap, 4.0 / clean_cap, 4.0 / clean_cap, 0.0, 0.0],
            atol=1e-6,
        )

        # Step 2: place Job 2 (8 GPUs, [10, 3610)) on dirtiest VC, overlapping 1h bin [3600, 3900) by 10s
        obs2, _, _, _, _ = env.step(dirtiest_vc)
        # Cluster 1h bin gets warm(4*300) + job2(8*10) = 1280 GPU-s; clean 1h bin stays 1200
        self.assertAlmostEqual(float(obs2[17]), (4.0 * 300.0 + 8.0 * 10.0) / (300.0 * total_gpus), places=6)
        self.assertAlmostEqual(float(obs2[22]), 4.0 / clean_cap, places=6)

        # Step 3: defer Job 3 (4 GPUs, 60s) by 12h (action 8+3=11) -> [43220, 43280) inside 12h bin [43200, 43500)
        obs3, _, _, _, info3 = env.step(8 + 3)
        self.assertEqual(info3["virtual_cluster"], cleanest_vc)
        self.assertAlmostEqual(float(obs3[20]), (4.0 * 60.0) / (300.0 * total_gpus), places=6)
        self.assertAlmostEqual(float(obs3[25]), (4.0 * 60.0) / (300.0 * clean_cap), places=6)

        # Verify state_dict round-trip (both with occ arrays and legacy rebuild fallback)
        snap = env.state_dict()
        env_copy = env.clone_empty()
        env_copy.load_state_dict(snap)
        np.testing.assert_allclose(env.observation(), env_copy.observation(), atol=1e-6)

        snap_legacy = dict(snap)
        snap_legacy.pop("occ_all", None)
        snap_legacy.pop("occ_clean", None)
        env_legacy = env.clone_empty()
        env_legacy.load_state_dict(snap_legacy)
        np.testing.assert_allclose(env.observation(), env_legacy.observation(), atol=1e-6)

    def test_future_occupancy_random_rollout_matches_bruteforce_integral(self):
        rng = np.random.default_rng(77)
        carbon = _make_synthetic_carbon(hours=120)
        topo = virtual_topology(capacity_nodes=16, largest_job_gpus=16, count=8, seed=2, gpus_per_node=4)
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)
        jobs = []
        t_cur = 0.0
        for i in range(60):
            t_cur += float(rng.uniform(30.0, 900.0))
            jobs.append(
                _make_job(
                    i + 1,
                    submit=t_cur,
                    gpus=int(rng.choice([1, 2, 4, 8])),
                    runtime=float(rng.choice([45.0, 250.0, 1800.0, 7200.0, 18000.0])),
                )
            )
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=16,
            start=0.0,
            arrivals_end=max(t_cur + 1.0, 86400.0),
            topology=topo,
            state_mode="paper_ci_window_forecast_occ",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=0.0,
        )
        total_gpus = float(env.vc_capacities.sum())
        clean_set = set(env._clean_vc_indices)
        clean_cap = float(sum(env.vc_capacities[v] for v in clean_set))
        bin_sec = env._occ_bin_sec

        for step_i in range(len(jobs)):
            obs = env.observation()
            # All 10 occupancy features must be strictly in [0, 1]
            self.assertTrue(np.all((obs[17:27] >= 0.0) & (obs[17:27] <= 1.0 + 1e-6)))
            if step_i % 10 == 0:
                now = env.time
                for h_idx, h in enumerate(horizons):
                    b = int((now + h - env.start) // bin_sec)
                    b_s = env.start + b * bin_sec
                    b_e = b_s + bin_sec
                    bf_all = 0.0
                    bf_clean = 0.0
                    for branches in env.vc_slot_assignments.values():
                        for vc_b, _, st_b, et_b in branches:
                            ov = min(et_b, b_e) - max(st_b, b_s)
                            if ov > 0.0:
                                bf_all += ov
                                if vc_b in clean_set:
                                    bf_clean += ov
                    self.assertAlmostEqual(float(obs[17 + h_idx]), bf_all / (bin_sec * total_gpus), places=5)
                    self.assertAlmostEqual(float(obs[22 + h_idx]), bf_clean / (bin_sec * clean_cap), places=5)
            legal = np.flatnonzero(env.mask())
            act = int(rng.choice(legal))
            env.step(act)
        self.assertTrue(env.verify_schedule())

    def test_effective_state_mode_and_energy_weighted_reward(self):
        import math
        from src.model import BatchedD3QNEnsemble, D3QNConfig, SharedReplayBuffer

        carbon = _make_synthetic_carbon(hours=96)
        topo = virtual_topology(
            capacity_nodes=16,
            largest_job_gpus=8,
            count=8,
            seed=0,
            gpus_per_node=4,
            node_labels=list(range(16)),
        )
        horizons = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0)
        clean_order = sorted(range(8), key=lambda v: (topo["carbon_multipliers"][v], v))
        cleanest_vc = clean_order[0]
        cleanest_node = int(np.cumsum([0, *topo["node_counts"]])[cleanest_vc])

        # Warm job occupying 4 GPUs on cleanest VC over [0, 7200s] (covers 1h bin, not 3h..24h)
        warm = [_make_job(901, submit=-100.0, gpus=4, runtime=7300.0)]
        wb = {901: [cleanest_node]}
        jobs = [
            _make_job(1, submit=0.0, gpus=1, runtime=45.0),      # tiny 45s job (< 300s mask)
            _make_job(2, submit=10.0, gpus=8, runtime=7200.0),   # heavy 16 GPU-h job
            _make_job(3, submit=20.0, gpus=4, runtime=3600.0),   # medium 4 GPU-h job
        ]
        env_eff = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=16,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            warm_jobs=warm,
            warm_bindings=wb,
            state_mode="paper_ci_window_effective",
            reward_mode="additive_energy_weighted",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=300.0,
        )
        env_raw = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=16,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            warm_jobs=warm,
            warm_bindings=wb,
            state_mode="paper_ci_window_forecast_occ",
            reward_mode="additive_relative",
            defer_horizons=horizons,
            max_total_defer=86400.0,
            min_defer_runtime=300.0,
        )
        self.assertEqual(env_eff.state_dim, 17)
        self.assertEqual(len(env_eff.observation_scale()), 17)
        self.assertEqual(list(env_eff.observation_scale()[12:17]), [0.25] * 5)

        # Tiny 45s job has DEFER masked out under min_defer_runtime=300
        self.assertTrue(np.all(~env_eff.mask()[8:]))

        # Verify exact delta_eff = delta_win + 0.20 * ((clus + clean)/2)^2 at t=0
        o_eff = env_eff.observation()
        o_raw = env_raw.observation()
        d_win = o_raw[12:17]
        occ_avg = 0.5 * (o_raw[17:22] + o_raw[22:27])
        expected_eff = d_win + 0.20 * (occ_avg ** 2)
        np.testing.assert_allclose(o_eff[12:17], expected_eff, atol=1e-6)
        # 1h bin has warm job -> strictly higher than raw d_win; 3h..24h empty -> equal
        self.assertGreater(float(o_eff[12]), float(d_win[0]))
        np.testing.assert_allclose(o_eff[13:17], d_win[1:5], atol=1e-6)

        # Step 1 (tiny 45s job on cleanest VC): verify energy weight ln(1 + 45/3600)
        _, r_eff1, _, _, _ = env_eff.step(cleanest_vc)
        _, r_raw1, _, _, _ = env_raw.step(cleanest_vc)
        self.assertAlmostEqual(float(r_eff1[0]), float(r_raw1[0]) * math.log1p(1.0 * 45.0 / 3600.0), places=6)
        self.assertAlmostEqual(float(r_eff1[1]), float(r_raw1[1]), places=6)

        # Step 2 (heavy 8-GPU x 2h = 16 GPU-h job deferred 3h): DEFER legal & weight = ln(1 + 16)
        self.assertTrue(np.all(env_eff.mask()[8:]))
        o_eff2, r_eff2, _, _, _ = env_eff.step(8 + 1)
        o_raw2, r_raw2, _, _, _ = env_raw.step(8 + 1)
        self.assertAlmostEqual(float(r_eff2[0]), float(r_raw2[0]) * math.log1p(16.0), places=5)
        self.assertGreater(abs(float(r_eff2[0])), 100.0 * abs(float(r_eff1[0])))

        # After deferring Job 2 to [3h, 5h), Job 3's 3h effective score reflects exact occupancy penalty
        d_win2 = o_raw2[12:17]
        occ_avg2 = 0.5 * (o_raw2[17:22] + o_raw2[22:27])
        np.testing.assert_allclose(o_eff2[12:17], d_win2 + 0.20 * (occ_avg2 ** 2), atol=1e-6)
        self.assertGreater(float(o_eff2[13]), float(d_win2[1]))

        # State dict round-trip preserves exact observation
        snap = env_eff.state_dict()
        env_clone = env_eff.clone_empty()
        env_clone.load_state_dict(snap)
        np.testing.assert_allclose(env_eff.observation(), env_clone.observation(), atol=1e-6)

        # Verify BatchedD3QNEnsemble learns cleanly with additive_energy_weighted
        cfg = D3QNConfig(
            batch_size=4,
            learning_starts=4,
            replay_capacity=32,
            hidden=(16,),
            heads=(8,),
            reward_mode="additive_energy_weighted",
            lr_schedule="cosine",
            lr_min=1e-5,
            lr_total_episodes=10,
            input_scale=env_eff.observation_scale(),
        )
        ens = BatchedD3QNEnsemble(17, 13, [(1.8, 0.2), (1.0, 1.0), (0.2, 1.8)], cfg)
        buf = SharedReplayBuffer(32, 17, 13)
        for _ in range(8):
            ens.observe_reward(r_eff2)
            buf.append(o_eff, 9, r_eff2, o_eff2, False, env_eff.mask())
        losses = ens.learn(buf)
        self.assertIsNotNone(losses)
        self.assertTrue(all(np.isfinite(x) for x in losses))

    def test_effective_wait_signed_vc_load(self):
        """Signed per-VC load encodes free fraction when immediate and exact QoS hit when queued."""
        carbon = _make_synthetic_carbon()
        topo = dict(
            node_counts=[1, 2],  # VC 0 = 4 GPUs, VC 1 = 8 GPUs
            carbon_multipliers=[1.0, 1.1],
            gpus_per_node=4,
            node_labels=[0, 1, 2],
        )
        horizons = (3600.0, 10800.0)
        # Warm job fills all 4 GPUs on VC 0 until t = 300s; VC 1 is completely idle
        warm = [_make_job(801, submit=-100.0, gpus=4, runtime=400.0)]
        wb = {801: [0]}
        jobs = [
            _make_job(1, submit=0.0, gpus=4, runtime=30.0),     # short job facing 300s queue on VC 0
            _make_job(2, submit=0.0, gpus=4, runtime=14400.0),  # long 4h job facing same 300s queue
            _make_job(3, submit=0.0, gpus=8, runtime=600.0),    # 8-GPU job > VC 0 capacity (4 GPUs)
            _make_job(4, submit=0.0, gpus=4, runtime=7200.0),   # deferred 1h onto VC 1 -> books [3600, 10800)
            _make_job(5, submit=1800.0, gpus=8, runtime=3600.0),  # overlaps VC 1 booking at 3600 -> must wait
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=3,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            warm_jobs=warm,
            warm_bindings=wb,
            state_mode="paper_ci_window_effective_wait",
            reward_mode="additive_energy_weighted",
            defer_horizons=horizons,
            max_total_defer=10800.0,
            min_defer_runtime=300.0,
        )
        # 3 job + 2 VCs + 1 CI + 2 horizons = 8 dims; VC slots already scaled in [-1, 1]
        self.assertEqual(env.state_dim, 8)
        self.assertEqual(list(env.observation_scale()[3:5]), [1.0, 1.0])

        # Job 1 (30s): VC 0 has 300s wait -> -300 / (300 + 30), VC 1 is empty -> +1.0
        o1 = env.observation()
        self.assertAlmostEqual(float(o1[3]), -300.0 / 330.0, places=5)
        self.assertAlmostEqual(float(o1[4]), 1.0, places=5)

        # Put Job 1 on VC 1 (uses 4 of 8 GPUs for 30s) -> Job 2 (4h) arrives at t=0
        o2, _, _, _, _ = env.step(1)
        # VC 0 still has 300s wait, but for a 4h job that is only -300 / 14700 = -0.0204
        self.assertAlmostEqual(float(o2[3]), -300.0 / 14700.0, places=5)
        self.assertGreater(float(o2[3]), float(o1[3]) + 0.85)
        # VC 1 has 4 of 8 GPUs still idle -> +0.5
        self.assertAlmostEqual(float(o2[4]), 0.5, places=5)

        # Schedule Job 2 on VC 0 -> Job 3 (8 GPUs) cannot fit on VC 0 (cap 4 -> -1.0)
        o3, _, _, _, _ = env.step(0)
        self.assertAlmostEqual(float(o3[3]), -1.0, places=5)
        # VC 1 only has 4 GPUs idle (needs 8), waits 30s for Job 1 -> -30 / (30 + 600)
        self.assertAlmostEqual(float(o3[4]), -30.0 / 630.0, places=5)

        # Schedule Job 3 on VC 1 ([30, 630)) -> defer Job 4 by 1h onto VC 1 ([3600, 10800))
        env.step(1)
        o5, _, _, _, _ = env.step(2)  # action 2 = DEFER +1h (lands on VC 1 since VC 0 is busy until 14700)
        # Job 5 arrives at t=1800 needing 8 GPUs for 3600s; VC 1 has 4 slots booked [3600, 10800)
        # so 4 slots can only start at 10800 -> wait = 10800 - 1800 = 9000s
        self.assertAlmostEqual(float(o5[3]), -1.0, places=5)
        self.assertAlmostEqual(float(o5[4]), -9000.0 / (9000.0 + 3600.0), places=5)

    def test_carbon_easy_holds_heavy_jobs_and_prefers_clean_vc(self):
        """Carbon-aware EASY holds >=threshold jobs to cleanest horizon, runs short jobs immediately, prefers clean VC."""
        from src.evaluate import run_queue_baseline

        step = 300.0
        times = np.arange(int(72 * 3600 / step), dtype=np.float64) * step
        # [0h, 6h): 350 g/kWh, [6h, 18h): 120 g/kWh, [18h, 72h): 300 g/kWh
        vals = np.where(times < 21600.0, 350.0, np.where(times < 64800.0, 120.0, 300.0))
        carbon = Carbon(times, vals)
        # VC 1 is cleaner (1.0) than VC 0 (1.2)
        topo = dict(
            node_counts=[1, 1],
            vc_gpus=[4, 4],
            carbon_multipliers=[1.2, 1.0],
            gpus_per_node=4,
            seed=0,
            node_labels=[0, 1],
        )
        # Job 1: 4 GPUs x 6h = 24 GPU-h (>= 16 GPU-h) arrives at t=0 -> should hold to +6h (21600s) on clean VC 1
        # Job 2: 4 GPUs x 1h = 4 GPU-h (< 16 GPU-h) arrives at t=60s -> runs immediately on clean VC 1 without waiting
        jobs = [
            _make_job(1, submit=0.0, gpus=4, runtime=21600.0),
            _make_job(2, submit=60.0, gpus=4, runtime=3600.0),
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=2,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            state_mode="paper",
            reward_mode="paper",
            defer_horizons=(),
            max_total_defer=0.0,
            record_assignments=True,
        )
        run_queue_baseline(
            env,
            "carbon_easy",
            hold_threshold_gh=16.0,
            hold_cap_hours=24.0,
            lookahead_horizons=(3600.0, 10800.0, 21600.0, 43200.0, 86400.0),
            cleanest_vc_first=True,
        )
        self.assertEqual(env.routes[2], 1)
        self.assertAlmostEqual(env.starts[2], 60.0, places=3)
        self.assertEqual(env.routes[1], 1)
        self.assertAlmostEqual(env.starts[1], 21600.0, places=3)
        self.assertEqual(env.defer_counts.get(1, 0), 1)
        self.assertEqual(env.defer_counts.get(2, 0), 0)

    def test_per_vc_easy_backfill_mode_leaves_gap_for_short_jobs(self):
        """With vc_backfill=True, a waiting gang job leaves open gaps on early-free slots for short jobs."""
        carbon = _make_synthetic_carbon(hours=48)
        topo = dict(
            node_counts=[2, 2],
            vc_gpus=[8, 8],
            carbon_multipliers=[1.0, 1.1],
            gpus_per_node=4,
            seed=0,
            node_labels=[0, 1, 2, 3],
        )
        # Warm job occupies 4 GPUs on VC 0 until t = 1000s; remaining 4 GPUs on VC 0 are free at t = 0
        warm = [_make_job(901, submit=-200.0, gpus=4, runtime=1200.0)]
        wb = {901: [0]}
        # Job 1: 8 GPUs, 3600s arrives at t=0 -> must wait until t=1000s, leaving [0, 1000) open on 4 GPUs
        # Job 2: 4 GPUs, 600s arrives at t=10s -> backfills into [10, 610) with 0 wait
        # Job 3: 4 GPUs, 1200s arrives at t=20s -> cannot fit before t=1000s, runs at t=4600s
        jobs = [
            _make_job(1, submit=0.0, gpus=8, runtime=3600.0),
            _make_job(2, submit=10.0, gpus=4, runtime=600.0),
            _make_job(3, submit=20.0, gpus=4, runtime=1200.0),
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=4,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            warm_jobs=warm,
            warm_bindings=wb,
            state_mode="paper_ci_window_effective_wait",
            reward_mode="additive_energy_weighted",
            defer_horizons=(3600.0, 10800.0),
            max_total_defer=10800.0,
            min_defer_runtime=300.0,
            vc_backfill=True,
        )
        env.reset()
        env.step(0)  # Job 1 -> VC 0 at [1000, 4600)
        env.step(0)  # Job 2 -> backfills VC 0 at [10, 610)
        env.step(0)  # Job 3 -> waits after Job 1 at [4600, 5800)
        m = env.metrics(verify=True)
        self.assertEqual(m["jobs"], 3)
        self.assertAlmostEqual(env.starts[1], 1000.0, places=3)
        self.assertAlmostEqual(env.starts[2], 10.0, places=3)
        self.assertAlmostEqual(env.waits[2], 0.0, places=3)
        self.assertAlmostEqual(env.starts[3], 4600.0, places=3)

    def test_min_defer_gpu_hours_masks_small_jobs_only(self):
        """Jobs below min_defer_gpu_hours have DEFER masked even if runtime >= min_defer_runtime."""
        carbon = _make_synthetic_carbon(hours=48)
        topo = dict(
            node_counts=[2, 2],
            vc_gpus=[8, 8],
            carbon_multipliers=[1.0, 1.1],
            gpus_per_node=4,
            seed=0,
            node_labels=[0, 1, 2, 3],
        )
        # Job 1: 4 GPUs x 2h = 8 GPU-h (< 16) -> DEFER masked
        # Job 2: 4 GPUs x 4h = 16 GPU-h (>= 16) -> DEFER allowed
        jobs = [
            _make_job(1, submit=0.0, gpus=4, runtime=7200.0),
            _make_job(2, submit=60.0, gpus=4, runtime=14400.0),
        ]
        env = SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=4,
            start=0.0,
            arrivals_end=86400.0,
            topology=topo,
            state_mode="paper_ci_window_effective_wait",
            reward_mode="additive_energy_weighted",
            defer_horizons=(3600.0, 10800.0),
            max_total_defer=10800.0,
            min_defer_runtime=300.0,
            min_defer_gpu_hours=16.0,
        )
        env.reset()
        m1 = env.mask()
        self.assertTrue(m1[:2].all())
        self.assertFalse(m1[2:].any())
        env.step(0)
        m2 = env.mask()
        self.assertTrue(m2.all())


if __name__ == "__main__":
    unittest.main()
