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
            _make_job(2, 600.0, gpus=4, runtime=3600.0),     # 1h job -> fits in [600, 4200] gap on VC 1!
            _make_job(3, 4500.0, gpus=4, runtime=14400.0),   # 4h job -> cannot fit [4500, 18900] before 10800 -> starts at 21600 on VC 1!
            _make_job(4, 5000.0, gpus=4, runtime=60.0),      # 60s short job -> DEFER masked; fits in [5000, 5060] gap on VC 1!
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
        # At t=600 (Job 2 arrival), VC 1's 4 GPUs are still IDLE right now (future booking is at 10800)!
        self.assertAlmostEqual(float(obs1[3]), 4.0)
        self.assertAlmostEqual(float(obs1[4]), 4.0)

        # Job 2 (runtime=1h at t=600) placed immediately on VC 1 -> slips into [600, 4200] gap with 0 wait!
        _, _, done, _, info2 = env.step(1)
        self.assertFalse(done)
        self.assertAlmostEqual(info2["wait_seconds"], 0.0)
        self.assertAlmostEqual(info2["qos"], 1.0)

        # Job 3 (runtime=4h at t=4500) placed on VC 1 -> cannot fit before 10800 -> must start at 21600!
        _, _, done, _, info3 = env.step(1)
        self.assertFalse(done)
        self.assertAlmostEqual(env.starts[3], 21600.0)
        self.assertAlmostEqual(info3["wait_seconds"], 21600.0 - 4500.0)

        # Job 4 (runtime=60s < min_defer_runtime=3600s) -> DEFER actions masked out!
        mask4 = env.mask()
        self.assertFalse(mask4[2] or mask4[3])
        # Placed on VC 1 -> STILL slips into the free gap [5000, 5060] before Job 1's [10800, 21600]!
        _, _, done, _, info4 = env.step(1)
        self.assertTrue(done)
        self.assertAlmostEqual(info4["wait_seconds"], 0.0)
        self.assertAlmostEqual(info4["qos"], 1.0)

        # verify_schedule() confirms strict non-overlap across all 4 bookings on VC 1!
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
        _, _, _, _, i2 = env.step(3)  # DEFER_1h -> VC 1 busy at 3610 -> spills to VC 2 (1.05) at t=3610!
        _, _, done, _, i3 = env.step(3)  # DEFER_1h -> VC 1,2 busy -> spills to VC 0 (1.19) at t=3620!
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
        #   t in [3h, 12h): low CI = 200 g/kWh (-33.3% drop!)
        #   t in [12h, 36h): high CI = 320 g/kWh (+60% rise!)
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
        _, r_defer, _, _, _ = env_defer.step(2)  # DEFER_3h -> runs [3h, 9h] entirely at CI=200!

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
        _, rd2, _, _, _ = env_d2.step(2)  # DEFER_3h -> runs [12h, 18h] at CI=320!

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
        # Defer 3h (index 2 -> s[14]): runs [3h, 9h] -> half 200, half 350 -> mean 275 (+10%!)
        # Even though point CI at 3h is 200 (-33.3% vs 300)!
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
        # VC 0 must still report 8 idle GPUs at t=60s despite the future [24h, 25h] reservation!
        self.assertAlmostEqual(float(obs2[3]), 8.0)
        # Place job 2 immediately on VC 0 -> zero wait!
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


if __name__ == "__main__":
    unittest.main()
