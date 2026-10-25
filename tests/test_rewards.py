"""Current business reward, service protection and v4 shaping invariants.

Unshaped fixtures isolate utility/guards; shaped fixtures verify the actual v4
feedback. Both are needed to distinguish objective errors from shaping errors.
"""

from dataclasses import replace
import copy
import itertools
import json
import numpy as np
import pytest
import torch
from src import train
from src.data import Carbon, timestamp
from src.environment import SchedulingEnv, PROTOCOL
from src.evaluate import combined_q
from src.model import D3QN, D3QNConfig, double_target
from src.rewards import (
    components,
    scalarize,
    fit_carbon_scale,
    reservation_potential,
    potential_difference,
)
from helpers import (
    synthetic_job,
    synthetic_carbon,
    capture_learner_rewards,
    T,
    PREFERENCES,
    tiny_bundle,
    tiny_config,
    topology,
    shaped_topology,
    shaped_environment,
)


def additive_topology(**extra):
    return dict(
        node_counts=[1, 1],
        carbon_multipliers=[1.0, 1.2],
        gpus_per_node=1,
        reward_mode="additive",
        reward_scale={"carbon_scale_kg": 1.0},
        **extra,
    )


def make(jobs, top=None, warm=(), bindings=None):
    top = top or additive_topology()
    return SchedulingEnv(
        jobs,
        synthetic_carbon(),
        sum(top["node_counts"]),
        T,
        T + 3600,
        T + 86400,
        topology=top,
        warm_jobs=warm,
        warm_bindings=bindings,
    )


@pytest.mark.parametrize("preference", PREFERENCES)
def test_actual_additive_reward_prefers_lower_carbon_at_identical_qos(preference):
    top = dict(
        node_counts=[250, 250],
        carbon_multipliers=[1.0, 1.2],
        gpus_per_node=4,
        reward_mode="additive",
        reward_scale={"carbon_scale_kg": 1.0},
        service_min_qos=0.95,
    )
    jobs = [synthetic_job(0), synthetic_job(1, gpus=1000, nodes=250, watts=600000.0)]
    rows = []
    for actions in ((0, 1), (1, 0)):
        env = SchedulingEnv(
            jobs,
            synthetic_carbon(),
            500,
            T,
            T + 3600,
            T + 86400,
            topology=top,
            weights=preference,
        )
        rewards = [env.step(action)[1] for action in actions]
        m = env.metrics()
        assert m["training_reward_sum"] == pytest.approx(sum(rewards))
        assert m["energy_kwh"] == pytest.approx(10.01) and m["completed"] == 2
        rows.append(m)
    assert rows[1]["training_reward_sum"] > rows[0]["training_reward_sum"]
    assert (
        rows[1]["cohort_emissions_kg_provisional"]
        < rows[0]["cohort_emissions_kg_provisional"]
    )
    assert rows[0]["paper_mean_qos"] == rows[1]["paper_mean_qos"] == 1.0


def test_additive_alignment_survives_redistribution_between_jobs():
    rng = np.random.default_rng(9)
    for _ in range(100):
        a_cost = rng.uniform(0, 100, 20)
        b_cost = rng.uniform(0, 100, 20)
        b_cost *= 0.8 * a_cost.sum() / b_cost.sum()
        a_qos = rng.uniform(0.1, 0.4, 20)
        b_qos = rng.uniform(0.5, 0.9, 20)
        for weights in PREFERENCES:
            a = sum(
                scalarize(components(c, q, "additive", 3.0), weights, "additive")
                for c, q in zip(a_cost, a_qos)
            )
            b = sum(
                scalarize(components(c, q, "additive", 3.0), weights, "additive")
                for c, q in zip(b_cost, b_qos)
            )
            assert b > a
    assert np.array_equal(
        components(0.2, 0.7, "additive", 0.4), components(200, 0.7, "additive", 400)
    )


def test_penalty_size_and_reward_sign_are_preserved_at_actual_target():
    assert D3QNConfig().reward_normalization == "none"
    for penalty in (1.0, 100.0, 1e6):
        raw = np.array([2 - penalty, 2, 2, 2], np.float32)
        assert np.array_equal(capture_learner_rewards(raw, "none"), raw)
    assert capture_learner_rewards([1.5, 1, 1, 1], "none")[0] == 1.5
    assert capture_learner_rewards([1.5, 2, 2, 2], "none")[0] == 1.5


def test_service_mask_rejects_avoidable_delay_without_changing_job_accounting():
    jobs = [synthetic_job(0, runtime=3600), synthetic_job(1)]
    env = make(
        jobs, additive_topology(service_min_qos=0.95, observation_mode="queue_carbon")
    )
    env.step(0)
    assert env.capacity_mask().tolist() == [True, True]
    assert env.mask().tolist() == [False, True]
    # Masked VC's wait remains observable; a zero does not masquerade as idle.
    assert env.observation()[5:7] == pytest.approx([3600 / 86400, 0])
    before = copy.deepcopy(env.slots)
    with pytest.raises(ValueError, match="masked"):
        env.step(0)
    assert env.slots == before and env.cursor == 1
    _, _, done, truncated, info = env.step(1)
    assert done and not truncated and not info["service"]["violation"]
    m = env.metrics()
    assert m["service_violations"] == m["service_fallbacks"] == 0
    assert m["completed"] == m["jobs"] == 2 and m["service_restricted_decisions"] == 1


def test_infeasible_service_uses_best_wait_and_records_fallback():
    jobs = [
        synthetic_job(0, runtime=3600),
        synthetic_job(1, runtime=60),
        synthetic_job(2, submit=T + 1),
    ]
    env = make(jobs, additive_topology(service_min_qos=0.95))
    env.step(0)
    env.step(1)
    assert env.mask().tolist() == [False, True]
    with pytest.raises(ValueError):
        env.preview(0)
    _, _, done, _, info = env.step(1)
    assert done and info["service"]["fallback"] and info["service"]["violation"]
    assert info["service"]["wait_seconds"] == 59
    m = env.metrics()
    assert m["service_violation_job_ids"] == [2] and m["service_fallbacks"] == 1
    assert m["service_excess_wait_by_job"]["2"] == pytest.approx(59 - 60 / 19)
    assert m["completed"] == 3


def test_absolute_bound_and_fallback_ties():
    warm = [
        synthetic_job(100, submit=T - 60, runtime=62),
        synthetic_job(101, submit=T - 60, runtime=63),
    ]
    top = additive_topology(service_min_qos=0.95, node_labels=[10, 11])
    env = make([synthetic_job(0)], top, warm, {100: [10], 101: [11]})
    assert env.mask().tolist() == [True, True]  # both waits <=60/19
    top["service_max_wait_seconds"] = 1.0
    env = make([synthetic_job(0)], top, warm, {100: [10], 101: [11]})
    assert env.mask().tolist() == [True, False] and env.service_decision()["fallback"]
    warm[1] = replace(warm[0], request=replace(warm[0].request, job_id=101))
    env = make([synthetic_job(0)], top, warm, {100: [10], 101: [11]})
    assert env.mask().tolist() == [True, True] and env.service_decision()["fallback"]


def test_service_gate_catches_manufactured_fallback_even_at_same_count():
    baseline = {"service_excess_wait_by_job": {"10": 5.0}}
    assert train.service_gate({"service_excess_wait_by_job": {"10": 4.0}}, baseline)[
        "passed"
    ]
    assert not train.service_gate(
        {"service_excess_wait_by_job": {"10": 6.0}}, baseline
    )["passed"]
    assert not train.service_gate(
        {"service_excess_wait_by_job": {"11": 1.0}}, baseline
    )["passed"]


def test_service_mask_is_causal_and_empty_after_truncation():
    top = additive_topology(service_min_qos=0.95, observation_mode="queue_carbon")
    jobs = [synthetic_job(0, runtime=3600), synthetic_job(1)]
    altered = [
        replace(j, outcome=replace(j.outcome, watts=j.outcome.watts * 10000))
        for j in jobs
    ]
    a, b = make(jobs, top), make(altered, top)
    b.carbon.values[b.carbon.times >= T] = 99999
    a.step(0)
    b.step(0)
    assert np.array_equal(a.mask(), b.mask())
    assert np.array_equal(a.observation(), b.observation())
    # Populate the decision cache before triggering a tail-coverage failure.
    e = make([synthetic_job(0, runtime=2 * 86400)], top)
    assert e.mask().any()
    assert e.step(0)[3]
    assert not e.mask().any() and not e.observation().any()


def test_service_gate_alone_refuses_failed_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    top = topology() | {
        "reward_mode": "additive",
        "reward_scale": {"carbon_scale_kg": 1.0},
        "service_min_qos": 0.95,
    }
    config = tiny_config() | {
        "reward_mode": "additive",
        "validation_every": 2,
        "minimum_qos_ratio": 0.0,
        "require_service_gate": True,
    }

    def metrics(env, policy):
        return dict(
            paper_mean_qos=1.0,
            jobs=2,
            training_reward_mean=1.0,
            objective_reward_mean=1.0,
            service_excess_wait_by_job=(
                {} if isinstance(policy, train.Heuristic) else {"0": 1.0}
            ),
        )

    monkeypatch.setattr(train, "rollout", metrics)
    run = tmp_path / "failed"
    run.mkdir()
    with pytest.raises(ValueError, match="no acceptable checkpoint"):
        train.train_ensemble(
            tiny_bundle(), run, config, "test", 0, top, ["2021-05-01"], ["2021-05-01"]
        )


def test_service_snapshot_resume_and_export_retain_contract(tmp_path):
    top = additive_topology(service_min_qos=0.95, observation_mode="queue_carbon")
    jobs = [synthetic_job(0, runtime=3600), synthetic_job(1), synthetic_job(2)]
    a, b = make(jobs, top), make(jobs, top)
    a.step(0)
    a.step(1)
    snapshot = a.state_dict()
    b.load_state_dict(snapshot)
    assert np.array_equal(a.observation(), b.observation()) and np.array_equal(
        a.mask(), b.mask()
    )
    assert a.step(1)[1] == b.step(1)[1] and a.metrics() == b.metrics()
    agent = D3QN(len(a.observation()), 2, D3QNConfig(hidden=(8,), heads=(4,)))
    cp = tmp_path / "model.pt"
    train.save_ensemble(cp, [agent], dict(topology=top))
    out = tmp_path / "export.pt"
    train.export_ensemble(cp, out)
    assert torch.load(out, weights_only=True)["topology"] == top
    with pytest.raises(ValueError):
        make(jobs, top | {"reward_scale": {"carbon_scale_kg": 2.0}}).load_state_dict(
            snapshot
        )


def test_scale_fits_only_may_training_arrivals_and_complete_training_outcomes():
    bundle = tiny_bundle()
    top = topology()
    initial = fit_carbon_scale(bundle, ["2021-05-01"], top)
    assert initial["fitting_jobs"] == 2
    assert initial["carbon_scale_kg"] == pytest.approx(
        (1000 * 60 / 3_600_000) * 100 / 1000 * 1.1
    )
    source = bundle["jobs"][0]
    for jid, date in ((100, "2021-05-22"), (101, "2021-06-01")):
        t = timestamp(date)
        bundle["jobs"].append(
            replace(
                source,
                request=replace(source.request, job_id=jid, submit=t),
                outcome=replace(
                    source.outcome,
                    original_start=t,
                    original_end=t + 60,
                    watts=np.array([1e12]),
                ),
            )
        )
    # A fitting-day arrival whose recorded tail crosses the cutoff is purged too.
    t = timestamp("2021-05-22")
    bundle["jobs"].append(
        replace(
            source,
            request=replace(source.request, job_id=102),
            outcome=replace(
                source.outcome,
                original_start=t - 30,
                original_end=t + 30,
                watts=np.array([1e12]),
            ),
        )
    )
    assert fit_carbon_scale(bundle, ["2021-05-01"], top) == initial
    with pytest.raises(ValueError, match="fitting days"):
        fit_carbon_scale(bundle, ["2021-05-22"], top)
    with pytest.raises(ValueError, match="fitting days"):
        fit_carbon_scale(bundle, ["2021-06-01"], top)


def test_new_config_and_legacy_inference_are_separated(tmp_path):
    config = json.loads((train.ROOT / "config.json").read_text())
    train.validate_config(config)
    assert config["protocol"] == PROTOCOL == "paper-vc-v4"
    with pytest.raises(ValueError, match="fixed scaling"):
        train.validate_config(config | {"reward_normalization": "batch_zscore"})
    with pytest.raises(ValueError, match="positive frozen"):
        make([synthetic_job(0)], additive_topology() | {"reward_scale": {}})
    agent = D3QN(5, 2, D3QNConfig(hidden=(8,), heads=(4,)))
    path = tmp_path / "legacy.pt"
    torch.save(
        dict(protocol="paper-vc-v2", agents=[agent.checkpoint_payload()], context={}),
        path,
    )
    with pytest.raises(ValueError, match="incompatible"):
        train.load_ensemble(path)
    assert len(train.load_ensemble(path, inference=True)[0]) == 1


def test_additive_checkpoint_score_uses_pooled_jobs_not_legacy_utility(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    bundle = tiny_bundle()
    for job in list(bundle["jobs"]):
        shift = 2 * 86400
        bundle["jobs"].append(
            replace(
                job,
                request=replace(
                    job.request,
                    job_id=job.request.job_id + 10,
                    submit=job.request.submit + shift,
                ),
                outcome=replace(
                    job.outcome,
                    original_start=job.outcome.original_start + shift,
                    original_end=job.outcome.original_end + shift,
                ),
            )
        )
    top = topology() | {
        "reward_mode": "additive",
        "reward_scale": {"carbon_scale_kg": 1.0},
    }
    config = tiny_config() | {
        "reward_mode": "additive",
        "validation_every": 2,
        "minimum_qos_ratio": 0.0,
    }

    def metrics(env, policy):
        first = env.start == timestamp("2021-05-01")
        return dict(
            paper_mean_qos=1.0,
            jobs=1 if first else 3,
            objective_reward_mean=1.0 if first else -1.0,
            paper_multiplicative_mean=999999.0,
        )

    monkeypatch.setattr(train, "rollout", metrics)
    run = tmp_path / "score"
    run.mkdir()
    train.train_ensemble(
        bundle,
        run,
        config,
        "test",
        0,
        top,
        ["2021-05-01"],
        ["2021-05-01", "2021-05-03"],
    )
    records = [
        json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()
    ]
    assert records and all(r["score"] == pytest.approx(-0.5) for r in records)


@pytest.mark.parametrize("weights", PREFERENCES)
def test_all_schedules_preserve_discounted_order_and_remove_only_fixed_reference(
    weights,
):
    offsets = []
    base = []
    shaped = []
    for actions in itertools.product(range(2), repeat=4):
        env = shaped_environment(preference=weights)
        raw = []
        actual = []
        reference = []
        potentials = []
        for action in actions:
            _, reward, _, _, info = env.step(action)
            assert reward == pytest.approx(
                scalarize(info["learning_reward_components"], weights, "additive")
                + info["shaping_reward"]
            )
            raw.append(info["objective_reward"])
            actual.append(reward)
            reference.append(
                weights[0] * info["reference_carbon_kg"] / env.carbon_scale_kg
                - weights[1]
            )
            potentials.append(info)
        d = 0.99 ** np.arange(4)
        m = env.metrics()
        offsets.append(float(d @ (np.array(actual) - raw)))
        base.append(float(d @ raw))
        shaped.append(float(d @ actual))
        assert d @ (np.array(actual) - raw) == pytest.approx(
            d @ reference - env.initial_potential
        )
        assert potentials[-1]["potential_after"] == 0.0
        assert m["discounted_shaping_return"] == pytest.approx(
            -env.initial_potential, abs=1e-12
        )
        assert m["objective_reward_sum"] == pytest.approx(sum(raw))
        assert m["training_reward_sum"] == pytest.approx(sum(actual))
        assert m["jobs"] == m["completed"] == 4
    assert np.ptp(offsets) < 1e-10
    assert np.asarray(shaped) - shaped[0] == pytest.approx(np.asarray(base) - base[0])


def test_reference_cannot_be_changed_by_route_or_existing_congestion():
    a, b = shaped_environment(), shaped_environment()
    a.step(0)
    b.step(1)
    # Same job after different reservation histories, different current routes.
    ia = a.step(0)[4]
    ib = b.step(1)[4]
    assert ia["reference_carbon_kg"] == ib["reference_carbon_kg"]
    assert ia["reference_carbon_kg"] > 0
    assert ia["carbon_kg"] != ib["carbon_kg"]


def test_potential_is_bounded_sensitive_to_concentration_and_has_correct_terminal_correction():
    assert reservation_potential([0, 0]) == 0
    assert -0.1 < reservation_potential([3600, 0]) < 0
    assert reservation_potential([7200, 0]) < reservation_potential([3600, 3600])
    assert reservation_potential([1e308, 1e308]) == pytest.approx(-0.1)
    assert potential_difference(-0.07, -0.03, 0.99, terminal=True) == pytest.approx(
        0.07
    )
    for kwargs in ({"strength": -1}, {"time_scale_seconds": 0}):
        with pytest.raises(ValueError):
            reservation_potential([0], **kwargs)
    for bad in ([np.nan], [-1], []):
        with pytest.raises(ValueError):
            reservation_potential(bad)


def test_pressure_change_and_recovery_cannot_generate_free_discounted_return():
    # A repeated work/recovery cycle, closed by an absorbing terminal state.
    phi = [0.0, -0.08, -0.02, -0.08, -0.02, 0.0]
    rewards = [
        potential_difference(a, b, 0.99, terminal=i == 4)
        for i, (a, b) in enumerate(zip(phi, phi[1:]))
    ]
    assert 0.99 ** np.arange(5) @ rewards == pytest.approx(0.0, abs=1e-12)
    # A prefix must retain its boundary potential, not pretend it is completed.
    assert 0.99 ** np.arange(3) @ rewards[:3] == pytest.approx(0.99**3 * phi[3])


def test_pressure_is_observed_causally_not_hidden_reward_state():
    a, b = shaped_environment(), shaped_environment()
    for action in (0, 1):
        a.step(action)
        b.step(action)
    assert len(a.observation()) == 10  # 3 requests +2 idle +2 waits +1 CI +2 pressure
    assert a.observation()[-2:] * 86400 == pytest.approx(
        a.reservation_pressure(), abs=0.01
    )
    # Future data may settle outcomes but cannot change pre-action state/potential/mask.
    b.carbon = Carbon(b.carbon.times.copy(), b.carbon.values.copy())
    b.carbon.values[b.carbon.times >= b.time] = 99999.0
    b.jobs = [
        replace(j, outcome=replace(j.outcome, watts=j.outcome.watts * 100))
        for j in b.jobs
    ]
    assert np.array_equal(a.observation(), b.observation())
    assert np.array_equal(a.mask(), b.mask()) and a.potential() == b.potential()


def test_endogenous_pressure_does_not_look_only_at_current_job_wait():
    a, b = shaped_environment(), shaped_environment()
    # Current 1-GPU job can start immediately in both, but one VC carries debt.
    a.slots[0][0] = (T + 1000, 0)
    import heapq

    heapq.heapify(a.slots[0])
    a._decision_cache = None
    assert np.array_equal(a.service_decision()["waits"], b.service_decision()["waits"])
    assert a.observation()[-2] > b.observation()[-2] and a.potential() < b.potential()


def test_snapshot_mid_episode_and_terminal_retain_exact_reward_history():
    a, b = shaped_environment(), shaped_environment()
    a.step(0)
    a.step(1)
    b.load_state_dict(a.state_dict())
    for action in (1, 0):
        assert a.step(action)[1] == b.step(action)[1]
    assert (
        a.metrics() == b.metrics() and not a.mask().any() and not a.observation().any()
    )
    for change in (
        {"shaping_gamma": 0.9},
        {"reward_centering": False},
        {"shaping_strength": 0.2},
    ):
        with pytest.raises(ValueError):
            shaped_environment(top=shaped_topology() | change).load_state_dict(
                a.state_dict()
            )


def test_shaping_cannot_bypass_service_mask_or_turn_truncation_into_completion():
    top = shaped_topology() | {"node_counts": [1, 1], "service_min_qos": 0.95}
    env = shaped_environment([synthetic_job(0, runtime=3600), synthetic_job(1)], top)
    env.step(0)
    before = copy.deepcopy(env.state_dict())
    with pytest.raises(ValueError):
        env.step(0)
    assert env.slots == before["state"]["slots"] and len(env.shaping_rewards) == 1
    env = shaped_environment([synthetic_job(0, runtime=2 * 86400)])
    assert env.step(0)[3] and env.shaping_rewards == []
    with pytest.raises(ValueError):
        env.metrics()


def test_shaped_bellman_target_has_same_state_shift_for_every_action():
    # Actual Double-DQN implementation, no optimizer or production learning.
    states = torch.zeros(2, 1)
    masks = torch.ones(2, 2, dtype=torch.bool)
    raw = torch.tensor([2.0, -3.0])
    term = torch.tensor([False, True])
    minutes = torch.ones(2)
    phi_now = torch.tensor([-0.08, -0.02])
    phi_next = torch.tensor([-0.03, 0.0])
    online = lambda s: torch.tensor([[1.0, 3.0], [2.0, 1.0]])
    target = lambda s: torch.tensor([[2.0, 4.0], [3.0, 2.0]])
    original = double_target(online, target, states, masks, raw, term, minutes, 0.99)
    modified = double_target(
        lambda s: online(s) - phi_next[:, None],
        lambda s: target(s) - phi_next[:, None],
        states,
        masks,
        raw + 0.99 * phi_next - phi_now,
        term,
        minutes,
        0.99,
    )
    assert torch.allclose(modified, original - phi_now)

    class Agent:
        def __init__(self, q):
            self.q = np.asarray(q)

        def q_values(self, s):
            return self.q

    assert np.allclose(
        combined_q([Agent([1, 3]), Agent([5, 2])], [1, 1], None, np.ones(2, bool)),
        combined_q(
            [Agent([1.08, 3.08]), Agent([5.02, 2.02])], [1, 1], None, np.ones(2, bool)
        ),
    )


def test_learner_receives_centered_plus_shared_shaping_for_each_preference(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    top = (
        topology()
        | shaped_topology()
        | {"node_counts": [1, 1], "node_labels": [10, 11]}
    )
    config = tiny_config() | {
        "reward_mode": "additive",
        "reward_centering": True,
        "reward_shaping": "reservation_potential",
    }
    run = tmp_path / "learner"
    run.mkdir()
    path = train.train_ensemble(
        tiny_bundle(), run, config, "tiny", 0, top, ["2021-05-01"]
    )
    agents, context = train.load_ensemble(path)
    env = train.make_env(tiny_bundle(), "2021-05-01", top)
    for i in range(2):
        action = int(agents[0].memory.arrays["actions"][i])
        info = env.step(action)[4]
        for agent, weights in zip(agents, PREFERENCES):
            expected = (
                scalarize(info["learning_reward_components"], weights, "additive")
                + info["shaping_reward"]
            )
            assert agent.memory.arrays["rewards"][i] == pytest.approx(expected)
    assert context["topology"]["shaping_gamma"] == 0.99
    with pytest.raises(ValueError, match="gamma"):
        train.train_ensemble(
            tiny_bundle(), run, config | {"gamma": 0.8}, "bad", 0, top, ["2021-05-01"]
        )
    with pytest.raises(ValueError, match="per-decision"):
        train.train_ensemble(
            tiny_bundle(),
            run,
            config | {"discount_mode": "elapsed"},
            "bad",
            0,
            top,
            ["2021-05-01"],
        )


def test_checkpoint_selection_cannot_be_inflated_by_shaping(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    run = tmp_path / "score"
    run.mkdir()
    config = tiny_config() | {
        "reward_mode": "additive",
        "validation_every": 2,
        "minimum_qos_ratio": 0.95,
    }
    top = topology() | {
        "reward_mode": "additive",
        "reward_scale": {"carbon_scale_kg": 0.1},
    }
    calls = iter([(0.0, 0.0), (0.1, 1000.0), (0.2, -1000.0)])

    def metrics(*args):
        objective, shaped = next(calls)
        return dict(
            jobs=2,
            paper_mean_qos=1.0,
            objective_reward_mean=objective,
            training_reward_mean=shaped,
        )

    monkeypatch.setattr(train, "rollout", metrics)
    path = train.train_ensemble(
        tiny_bundle(), run, config, "tiny", 0, top, ["2021-05-01"], ["2021-05-01"]
    )
    assert train.load_ensemble(path)[1]["iteration"] == 4


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_both_preferences_still_learn_controlled_routes_with_shaping(seed):
    # Equal energy: cleaner-but-queued vs dirtier-and-idle; explicit no service floor.
    jobs = [synthetic_job(0, runtime=600, watts=600000.0)]
    rows = []
    top = shaped_topology() | {
        "node_counts": [1, 1],
        "reward_scale": {"carbon_scale_kg": 10.0},
    }
    for weights, expected in (((1.8, 0.2), 0), ((0.2, 1.8), 1)):
        examples = []
        for action in (0, 1):
            env = shaped_environment(jobs, top, weights)
            env.slots[0] = [(T + 300, 0)]
            env._decision_cache = None
            state = env.observation()
            following, reward, done, truncated, info = env.step(action)
            examples.append(
                (state, action, reward, following, done, info["action_mask"])
            )
        assert examples[expected][2] > examples[1 - expected][2]
        agent = D3QN(
            len(examples[0][0]),
            2,
            D3QNConfig(
                seed=seed,
                batch_size=16,
                learning_starts=16,
                replay_capacity=64,
                hidden=(16,),
                heads=(8,),
            ),
        )
        for _ in range(16):
            for example in examples:
                agent.remember(*example)
        for _ in range(350):
            assert np.isfinite(agent.learn())
        assert agent.act(examples[0][0], [True, True], False) == expected
