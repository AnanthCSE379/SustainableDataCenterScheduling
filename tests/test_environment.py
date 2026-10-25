"""Arrival/FIFO/resource mechanics and current observation layout."""

from helpers import shaped_environment, shaped_topology
from dataclasses import replace
import numpy as np
import pytest
from src.data import Carbon, Request, Outcome, Job, profile_cost
from src.environment import SchedulingEnv, virtual_topology, gpu_demand
from src.evaluate import Heuristic, rollout

T = 86400.0


def carbon(value=100, step=300):
    times = np.arange(0, 10 * 86400, step)
    return Carbon(times, np.full(len(times), value, dtype=float))


def job(i, submit=T, nodes=1, runtime=60, power=1000, gpus=1):
    return Job(
        Request(i, submit, nodes, nodes * 4, gpus, 600, 999, 99999),
        Outcome(
            runtime,
            np.array([0.0, runtime]),
            np.array([power]),
            "trace_provisional",
            submit,
            submit + runtime,
            "COMPLETED",
        ),
    )


def env(jobs, **kwargs):
    topology = kwargs.pop(
        "topology",
        dict(node_counts=[1, 1], carbon_multipliers=[1.0, 1.2], gpus_per_node=1),
    )
    # Isolate routing mechanics using current unshaped additive utility.
    # Full v4 centering/shaping and service protection are checked in test_rewards.
    topology = {
        "reward_mode": "additive",
        "reward_scale": {"carbon_scale_kg": 0.1},
    } | topology
    return SchedulingEnv(
        jobs,
        kwargs.pop("carbon", carbon()),
        sum(topology["node_counts"]),
        T,
        T + 3600,
        kwargs.pop("deadline", T + 86400),
        topology=topology,
        **kwargs,
    )


def test_arrival_clock_not_minute_and_explicit_node_assignments():
    e = env(
        [
            job(1, submit=T + 17, runtime=60),
            job(2, submit=T + 29),
            job(3, submit=T + 77),
        ]
    )
    assert e.time == T + 17
    e.step(0)
    assert e.time == T + 29
    e.step(0)
    e.step(1)
    assert e.starts == {1: T + 17, 2: T + 77, 3: T + 77}
    assert e.assignments[1] == [(0, 0, T + 17, T + 77)]
    assert e.assignments[3] == [(1, 0, T + 77, T + 137)]
    assert e.metrics()["decision_steps"] == 3
    assert e.metrics()["unfinished"] == 0


def test_fifo_no_short_job_backfill_and_exact_completion_boundary():
    e = env([job(1, runtime=120), job(2, runtime=60), job(3, submit=T + 10, runtime=1)])
    for _ in range(3):
        e.step(0)
    assert e.starts[2] == T + 120 and e.starts[3] == T + 180
    assert e.ends[3] == T + 181
    e.verify_assignments()


def test_busy_vc_is_valid_route_not_hold_or_idle_only_mask():
    e = env([job(1), job(2)])
    e.step(0)
    assert e.mask().tolist() == [True, True]
    e.step(0)
    assert e.starts[2] == T + 60
    with pytest.raises(ValueError):
        e.step(0)


def test_known_duration_state_excludes_future_power_and_carbon():
    a = job(1)
    b = replace(
        a,
        request=replace(a.request, predicted_runtime=1, predicted_power_w=1),
        outcome=replace(a.outcome, watts=np.array([99999.0])),
    )
    e1, e2 = env([a]), env([b])
    e2.carbon.values[int(T / 300) :] = 9999
    assert np.array_equal(e1.observation(), e2.observation())
    assert e1.observation() == pytest.approx([0, 1, 60 / 86400, 1, 1])
    e3 = env(
        [
            replace(
                a, outcome=replace(a.outcome, runtime=120, edges=np.array([0.0, 120.0]))
            )
        ]
    )
    assert e3.observation()[2] == pytest.approx(120 / 86400)


def test_gpu_branches_eq5_qos_and_power_conservation():
    topology = dict(node_counts=[1, 1], carbon_multipliers=[1.0, 1.0], gpus_per_node=2)
    e = env(
        [job(1, runtime=120), job(2, runtime=60), job(3, runtime=60, gpus=2)],
        topology=topology,
    )
    e.step(0)
    e.step(0)
    _, reward, done, truncated, info = e.step(0)
    assert done and not truncated
    assert e.assignments[3] == [(0, 1, T + 60, T + 120), (0, 0, T + 120, T + 180)]
    assert info["qos"] == pytest.approx(1 / 3)
    assert reward == pytest.approx(info["qos"] - info["carbon_kg"] / 0.1)
    assert e.metrics()["energy_kwh"] == pytest.approx(240 / 3600)
    assert e.metrics()["emissions_kg_provisional"] == pytest.approx(240 / 36000)


def test_constant_carbon_shift_invariance_and_multiplier():
    a = env([job(1, runtime=1800)])
    b = env([job(1, submit=T + 17, runtime=1800)])
    c = env([job(1, runtime=1800)])
    a.step(0)
    b.step(0)
    c.step(1)
    assert a.total_kg == pytest.approx(b.total_kg)
    assert c.total_kg == pytest.approx(a.total_kg * 1.2)
    assert a.total_energy == c.total_energy


def test_varying_carbon_hand_calculation_and_reward_direction():
    c = carbon()
    c.values[int(T / 300) + 1] = 300
    c.prefix = np.r_[0.0, np.cumsum(c.values * c.step)]
    j = job(1, runtime=600)
    assert profile_cost(j.outcome, c, T) == pytest.approx((1 / 6, 1 / 30))
    e = env([j], carbon=c)
    _, reward, _, _, info = e.step(0)
    assert info["carbon_grams"] == pytest.approx(100 / 3)
    assert reward == pytest.approx(1.0 - (1 / 30) / 0.1)


def test_deficient_vc_mask_and_invalid_request():
    topology = dict(node_counts=[1, 2], carbon_multipliers=[1.0, 1.1], gpus_per_node=1)
    e = env([job(1, nodes=2, gpus=2)], topology=topology)
    assert e.mask().tolist() == [False, True]
    with pytest.raises(ValueError):
        e.step(0)
    with pytest.raises(ValueError):
        env([job(1, gpus=2)])
    with pytest.raises(ValueError):
        gpu_demand(job(1, gpus=8), 4)


def test_gpu_proxies_are_explicit_not_missing_jobs():
    assert gpu_demand(job(1, nodes=3, gpus=-1)) == (12, "missing_gpu_proxy")
    assert gpu_demand(job(1, gpus=0)) == (4, "cpu_only_proxy")


def test_complete_tail_or_reject_no_partial_savings():
    e = env([job(1, runtime=2 * 86400)])
    _, _, done, truncated, _ = e.step(0)
    assert truncated and not done and e.total_kg == 0
    with pytest.raises(ValueError):
        e.metrics()
    e = env([job(1)])
    with pytest.raises(ValueError):
        e.metrics()


def test_compact_checkpoint_equivalence_and_legacy_rejection():
    jobs = [job(1, runtime=120), job(2, submit=T + 17), job(3, submit=T + 23)]
    a, b = env(jobs), env(jobs)
    a.step(0)
    state = a.state_dict()
    assert "jobs" not in state["state"] and "carbon" not in state["state"]
    b.load_state_dict(state)
    assert np.array_equal(a.observation(), b.observation())
    for action in (0, 1):
        assert a.step(action)[1:4] == b.step(action)[1:4]
    assert a.metrics() == b.metrics()
    with pytest.raises(ValueError):
        b.load_state_dict({"cursor": 0})


def test_shared_warm_nodes_reserved_once_and_energy_partial_interval():
    a = job(10, submit=T - 120, runtime=180)
    b = job(11, submit=T - 120, runtime=240)
    e = env([job(1)], warm_jobs=[a, b], warm_bindings={10: [55], 11: [55]})
    assert e.warm_reserved == 1
    assert e.observation().tolist()[-2:] == [0, 1]
    e.step(0)
    assert e.starts[1] == T + 120
    assert e.warm_energy == pytest.approx((60 + 120) / 3600)
    e.verify_assignments()


def test_topology_eight_vcs_preserves_m100_capacity_and_seed():
    a = virtual_topology(973, 256)
    assert len(a["node_counts"]) == 8 and sum(a["node_counts"]) == 973
    assert max(a["node_counts"]) == 256
    assert a == virtual_topology(973, 256)
    assert all(1 <= x <= 1.2 for x in a["carbon_multipliers"])


def test_randomized_resource_sweep_and_full_energy_accounting():
    rng = np.random.default_rng(123)
    jobs = [
        job(
            i,
            submit=T + int(rng.integers(0, 3600)),
            runtime=int(rng.integers(1, 300)),
            gpus=int(rng.integers(1, 5)),
        )
        for i in range(200)
    ]
    topology = dict(node_counts=[1, 1], carbon_multipliers=[1.0, 1.2], gpus_per_node=4)
    e = env(jobs, topology=topology)
    metrics = rollout(e, Heuristic("round_robin"))
    assert metrics["completed"] == len(jobs) == metrics["decision_steps"]
    assert metrics["energy_kwh"] == pytest.approx(
        sum(j.outcome.runtime for j in jobs) / 3600
    )
    e.assignments[0] = []
    with pytest.raises(ValueError):
        e.verify_assignments()


def test_staggered_branches_cross_carbon_bins_hand_calculation():
    c = carbon()
    c.values[int(T / 300) + 1] = 200.0
    c.values[int(T / 300) + 2] = 400.0
    c.prefix = np.r_[0.0, np.cumsum(c.values * c.step)]
    topology = dict(node_counts=[1, 1], carbon_multipliers=[1.0, 1.0], gpus_per_node=2)
    e = env(
        [job(1, runtime=600), job(2, runtime=300), job(3, runtime=300, gpus=2)],
        carbon=c,
        topology=topology,
    )
    e.step(0)
    e.step(0)
    _, _, _, _, info = e.step(0)
    assert info["qos"] == pytest.approx(1 / 3)
    assert info["carbon_kg"] == pytest.approx(0.025)
    assert e.job_energy[3] == pytest.approx(1 / 12)


def test_nonfinite_power_and_gpu_rejected_before_simulation():
    with pytest.raises(ValueError):
        env([job(1, power=float("nan"))])
    with pytest.raises(ValueError):
        env([job(1, gpus=float("nan"))])
    with pytest.raises(ValueError):
        env(
            [job(1)],
            warm_jobs=[job(2, submit=T - 120, runtime=180, power=float("nan"))],
        )


def test_eight_vc_observation_blocks_match_the_documented_indices_and_units():
    """Check actual values, not only that the current vector has 28 elements."""
    simulator = shaped_environment(
        top=shaped_topology()
        | {"node_counts": [1] * 8, "carbon_multipliers": [1.0] * 8}
    )
    before = simulator.observation()
    np.testing.assert_allclose(before[:3], [0.0, 1.0, 120.0 / 86400.0])
    np.testing.assert_array_equal(before[3:11], np.ones(8))
    np.testing.assert_array_equal(before[11:19], np.zeros(8))
    assert before[19] == 100.0
    np.testing.assert_array_equal(before[20:28], np.zeros(8))

    simulator.step(0)
    after = simulator.observation()
    np.testing.assert_allclose(after[:3], [1.0 / 86400.0, 1.0, 60.0 / 86400.0])
    np.testing.assert_array_equal(after[3:11], [0.0] + [1.0] * 7)
    np.testing.assert_allclose(after[11:19] * 86400.0, [119.0] + [0.0] * 7, atol=1e-5)
    np.testing.assert_allclose(after[20:28] * 86400.0, [119.0] + [0.0] * 7, atol=1e-5)
    expected_scales = [1.0, 1.0, 1 / 24] + [1.0] * 8
    expected_scales += [1 / 24] * 8 + [1000.0] + [1 / 24] * 8
    np.testing.assert_array_equal(simulator.observation_scale(), expected_scales)
