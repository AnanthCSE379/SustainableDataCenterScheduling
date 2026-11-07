"""Action-ledger, independent queue reconstruction, and read-only UI contracts.

Everything here is synthetic. No M100 data/predictors are loaded and no production
worker starts. Tiny learner updates prove recorder-on/off equivalence only.
"""

from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import pytest
import torch

from src import train
from src.environment import SchedulingEnv
from src.evaluate import Heuristic, combined_q
from src.inspection import (
    DATABASE,
    TraceRecorder,
    action_counts,
    decision_snapshot,
    discover_runs,
    legacy_episodes,
    pack,
    read_database,
    read_episode,
    read_overview,
    reconstruct,
    reward_curves,
    unpack,
)
from src.rewards import scalarize
from helpers import (
    PREFERENCES,
    T,
    shaped_environment,
    shaped_topology,
    synthetic_carbon,
    synthetic_job,
    tiny_bundle,
    tiny_config,
    topology,
)


def metadata():
    return dict(
        run_id="synthetic",
        kind="training",
        protocol="paper-vc-v4",
        preferences=PREFERENCES,
        config={},
        source={},
        files=[],
    )


def sample_environment(warm=False):
    jobs = [
        synthetic_job(0, runtime=120),
        synthetic_job(1, runtime=60),
        synthetic_job(2, runtime=60, gpus=2),
        synthetic_job(3, submit=T + 90, runtime=60),
    ]
    top = shaped_topology() | dict(
        node_counts=[1, 1], gpus_per_node=2, node_labels=[0, 1]
    )
    options = {}
    if warm:
        job = synthetic_job(9, submit=T - 120, runtime=240)
        job = replace(
            job,
            outcome=replace(job.outcome, original_start=T - 120, original_end=T + 120),
        )
        options = dict(warm_jobs=[job], warm_bindings={9: [1]})
    return SchedulingEnv(
        jobs, synthetic_carbon(), 2, T, T + 3600, T + 86400, topology=top, **options
    )


def record_episode(folder, env=None, actions=(0, 0, 0, 1), verify_every_step=False):
    env = env or sample_environment()
    with TraceRecorder(folder, metadata(), batch_size=1) as recorder:
        identity = recorder.begin_episode(env, "test", 0, 1, "1970-01-02", 0)
        for action in actions:
            before = decision_snapshot(env)
            _, _, done, truncated, info = env.step(action)
            assert not truncated
            rewards = [
                scalarize(info["learning_reward_components"], weights, env.reward_mode)
                + info["shaping_reward"]
                for weights in PREFERENCES
            ]
            recorder.record_action(
                identity, env, before, action, info, rewards, iteration=env.steps
            )
            if verify_every_step:
                episode = read_episode(Path(folder) / DATABASE, identity)
                for clock in ("after_action", "next_arrival"):
                    view = reconstruct(episode, env.steps, clock)
                    now = view["time"]
                    for row in view["clusters"]:
                        vc = row["vc"]
                        releases = [end for end, _ in env.slots[vc]]
                        assert row["available"] == sum(end <= now for end in releases)
                        assert row["pressure_seconds"] == pytest.approx(
                            np.maximum(np.array(releases) - now, 0).mean()
                        )
                        running = sum(
                            start <= now < end
                            for job_id, branches in env.assignments.items()
                            if env.routes[job_id] == vc
                            for _, _, start, end in branches
                        )
                        running += sum(
                            env.gpus_per_node
                            for node, end in env.warm_busy.items()
                            if node in env.slot_nodes[vc] and now < end
                        )
                        assert row["running"] == running
                        assert row["idle"] + running == row["capacity"]
            if done:
                recorder.finish_episode(identity, env.metrics())
    return read_episode(Path(folder) / DATABASE, identity), env


@pytest.mark.parametrize("warm", [False, True])
def test_every_step_both_clocks_reconstruct_actual_heap_and_gpu_intervals(
    tmp_path, warm
):
    episode, env = record_episode(
        tmp_path, sample_environment(warm), verify_every_step=True
    )
    assert episode["status"] == "complete"
    initial = reconstruct(episode, 0)
    assert initial["jobs"] == []
    assert sum(row["running"] for row in initial["clusters"]) == (2 if warm else 0)
    after = reconstruct(episode, 3, "after_action")
    assert after["time"] == T
    assert {row["job_id"] for row in after["jobs"]} == {0, 1, 2}
    later = reconstruct(episode, 3, "next_arrival")
    assert later["time"] == T + 90
    assert (
        next(row for row in later["jobs"] if row["job_id"] == 2)["state"]
        == "partially running"
    )
    final = reconstruct(episode, 4, "next_arrival")
    assert all(
        row["running"] == row["waiting_jobs"] == row["partial_jobs"] == 0
        for row in final["clusters"]
    )
    assert env.verify_assignments()


def test_episode_histograms_agent_returns_and_curves_reconcile(tmp_path):
    episode, env = record_episode(tmp_path)
    _, episodes = read_overview(tmp_path / DATABASE)
    assert action_counts(episode, 0).tolist() == [0, 0]
    assert action_counts(episode, 2).tolist() == [2, 0]
    assert action_counts(episode).tolist() == env.metrics()["action_counts"]
    actual = np.asarray([row["agent_rewards"] for row in episode["actions"]])
    assert episode["summary"]["agent_reward_sums"] == pytest.approx(actual.sum(axis=0))
    rows = reward_curves(episodes)
    assert len(rows) == 3
    assert [row["total"] for row in rows] == pytest.approx(actual.sum(axis=0))
    assert all(row["mean"] == row["total"] / len(env.jobs) for row in rows)
    extra = dict(episodes[0], id="test:1:1", seed=1)
    repeated = dict(episodes[0], id="test:0:2", number=2)
    incomplete = dict(episodes[0], id="test:0:3", number=3, status="partial")
    curves = reward_curves(episodes + [extra, repeated, incomplete])
    assert len(curves) == 9
    assert curves[3]["cumulative"] == pytest.approx(2 * curves[0]["total"])
    assert curves[6]["cumulative"] == pytest.approx(curves[0]["total"])


def test_reader_is_readonly_and_sees_only_committed_batches(tmp_path):
    env = sample_environment()
    with TraceRecorder(tmp_path, metadata()) as recorder:
        identity = recorder.begin_episode(env, "test", 0, 1, "1970-01-02", 0)
        before = decision_snapshot(env)
        _, _, _, _, info = env.step(0)
        recorder.record_action(identity, env, before, 0, info, [0, 0, 0], iteration=1)
        assert read_overview(tmp_path / DATABASE)[1] == []
        recorder.flush()
        assert read_overview(tmp_path / DATABASE)[1][0]["steps"] == 1
        with read_database(tmp_path / DATABASE) as connection:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                connection.execute("DELETE FROM actions")
    assert len(read_episode(tmp_path / DATABASE, identity)["actions"]) == 1


def test_checkpoint_reconciliation_rolls_back_suffix_not_committed_history(tmp_path):
    env = sample_environment()
    with TraceRecorder(tmp_path, metadata(), batch_size=1) as recorder:
        identity = recorder.begin_episode(env, "test", 0, 1, "1970-01-02", 0)
        watermark = None
        for iteration in range(1, 4):
            before = decision_snapshot(env)
            info = env.step(0)[4]
            recorder.record_action(
                identity, env, before, 0, info, [1, 2, 3], iteration=iteration
            )
            if iteration == 2:
                watermark = recorder.watermark("test", 0, 2, 1, 2)
        assert len(read_episode(tmp_path / DATABASE, identity)["actions"]) == 3
        recorder.reconcile("test", 0, watermark)
        assert len(read_episode(tmp_path / DATABASE, identity)["actions"]) == 2
        with pytest.raises(ValueError, match="missing inspection"):
            recorder.reconcile("test", 0, dict(watermark, step=3))
    assert len(read_episode(tmp_path / DATABASE, identity)["actions"]) == 2


def assert_payload_equal(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_payload_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_payload_equal(a, b)
    else:
        assert left == right


def test_recording_on_off_preserves_weights_adam_replay_rng_rewards_and_choices(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    config = tiny_config() | {"steps_per_agent": 12}
    paths = []
    for enabled in (False, True):
        folder = tmp_path / str(enabled)
        folder.mkdir()
        paths.append(
            train.train_ensemble(
                tiny_bundle(),
                folder,
                config,
                "final",
                0,
                topology(),
                ["2021-05-01"],
                record_actions=enabled,
            )
        )
    a, ca = train.load_ensemble(paths[0])
    b, cb = train.load_ensemble(paths[1])
    assert ca["history"] == cb["history"]
    assert ca["window_rng"] == cb["window_rng"]
    assert not (tmp_path / "False" / DATABASE).exists()
    for left, right in zip(a, b):
        assert_payload_equal(left.checkpoint_payload(), right.checkpoint_payload())
    _, episodes = read_overview(tmp_path / "True" / DATABASE)
    recorded = [
        row
        for episode in episodes
        for row in read_episode(tmp_path / "True" / DATABASE, episode["id"])["actions"]
    ]
    for index, row in enumerate(recorded):
        assert row["action"] == b[0].memory.arrays["actions"][index]
        assert row["agent_rewards"] == [
            float(agent.memory.arrays["rewards"][index]) for agent in b
        ]
    assert {row["exploration"] for row in recorded} == {True, False}
    assert all(row["q_details"] is None for row in recorded if row["exploration"])
    assert all(
        len(row["q_details"]["agent_q_values"]) == 3
        for row in recorded
        if not row["exploration"]
    )


def test_resume_after_uncheckpointed_action_matches_uninterrupted_trace(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    config = tiny_config() | {"steps_per_agent": 6}
    for name in ("reference", "interrupted"):
        (tmp_path / name).mkdir()
    expected = train.train_ensemble(
        tiny_bundle(),
        tmp_path / "reference",
        config,
        "final",
        0,
        topology(),
        ["2021-05-01"],
    )
    original = TraceRecorder.record_action

    def fail_after_third(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if kwargs["iteration"] == 3:
            raise RuntimeError("crash after uncheckpointed action")

    with monkeypatch.context() as scoped:
        scoped.setattr(TraceRecorder, "record_action", fail_after_third)
        with pytest.raises(RuntimeError, match="uncheckpointed"):
            train.train_ensemble(
                tiny_bundle(),
                tmp_path / "interrupted",
                config,
                "final",
                0,
                topology(),
                ["2021-05-01"],
            )
    actual = train.train_ensemble(
        tiny_bundle(),
        tmp_path / "interrupted",
        config,
        "final",
        0,
        topology(),
        ["2021-05-01"],
    )
    a, ca = train.load_ensemble(expected)
    b, cb = train.load_ensemble(actual)
    assert ca["history"] == cb["history"]
    for left, right in zip(a, b):
        assert_payload_equal(left.checkpoint_payload(), right.checkpoint_payload())
    for name in ("reference", "interrupted"):
        _, rows = read_overview(tmp_path / name / DATABASE)
        assert len(rows) == 3 and sum(row["steps"] for row in rows) == 6
        assert all(row["status"] == "complete" for row in rows)


def test_no_trace_prefix_can_be_fabricated_for_an_old_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    folder = tmp_path / "old"
    folder.mkdir()
    train.train_ensemble(
        tiny_bundle(),
        folder,
        tiny_config(),
        "final",
        0,
        topology(),
        ["2021-05-01"],
        record_actions=False,
    )
    with pytest.raises(ValueError, match="lacks full inspection"):
        train.train_ensemble(
            tiny_bundle(), folder, tiny_config(), "final", 0, topology(), ["2021-05-01"]
        )


def test_truncation_keeps_prefix_but_never_complete_metrics(tmp_path):
    env = sample_environment()
    with TraceRecorder(tmp_path, metadata()) as recorder:
        identity = recorder.begin_episode(env, "test", 0, 1, "1970-01-02", 0)
        recorder.mark_truncated(identity, "missing carbon tail")
    episode = read_episode(tmp_path / DATABASE, identity)
    assert episode["status"] == "truncated"
    assert "jobs" not in episode["summary"]
    assert reward_curves(read_overview(tmp_path / DATABASE)[1]) == []


def test_q_diagnostics_do_not_add_forward_calls_or_change_scores():
    class Agent:
        def __init__(self, values):
            self.values = np.asarray(values, float)
            self.calls = 0

        def q_values(self, state):
            self.calls += 1
            return self.values

    agents = [Agent([1, 2, 999]), Agent([4, 3, -99])]
    mask = np.array([True, True, False])
    expected = combined_q(agents, [0.2, 0.8], None, mask)
    details = {}
    actual = combined_q(agents, [0.2, 0.8], None, mask, details)
    assert np.array_equal(actual, expected)
    assert all(agent.calls == 2 for agent in agents)
    assert details["combined_scores"][2] is None
    assert all(row[2] is None for row in details["agent_standardized_q"])
    assert pack(details)


@pytest.mark.parametrize("value", [b"broken", b"", b"\x00\x00"])
def test_malformed_records_are_rejected(value):
    with pytest.raises(ValueError, match="Invalid inspection"):
        unpack(value)


def test_nonfinite_json_is_not_accepted_as_valid_trace_data():
    for value in (b'{"reward":NaN}', b'{"reward":Infinity}'):
        with pytest.raises(ValueError, match="Nonfinite"):
            unpack(zlib.compress(value))
    with pytest.raises(ValueError):
        pack({"reward": float("inf")})


def test_resume_checks_earlier_completed_history_not_only_current_step(tmp_path):
    record_episode(tmp_path)
    with TraceRecorder(tmp_path, metadata()) as recorder:
        recorder.connection.execute("DELETE FROM actions WHERE iteration=1")
        recorder.flush()
        with pytest.raises(ValueError, match="missing inspection"):
            recorder.reconcile(
                "test", 0, dict(phase="test", seed=0, iteration=4, episode=2, step=0)
            )


def test_recording_failure_propagates_instead_of_saving_a_success_checkpoint(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    folder = tmp_path / "failed"
    folder.mkdir()

    def fail_write(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic disk full")

    monkeypatch.setattr(TraceRecorder, "record_action", fail_write)
    with pytest.raises(sqlite3.OperationalError, match="disk full"):
        train.train_ensemble(
            tiny_bundle(), folder, tiny_config(), "final", 0, topology(), ["2021-05-01"]
        )
    assert not (tmp_path / "models/checkpoints/failed/final_seed0.pt").exists()


def test_schema_identity_gaps_and_reservation_corruption_fail_honestly(tmp_path):
    episode, _ = record_episode(tmp_path)
    episode["actions"][1]["branches"]["start"] = T
    with pytest.raises(ValueError, match="overlapping"):
        # Job 2 originally uses another slot; deliberately collide with Job 1.
        episode["actions"][1]["branches"]["gpu"] = 0
        reconstruct(episode, 2)
    with pytest.raises(ValueError, match="identity differs"):
        TraceRecorder(tmp_path, metadata() | {"config": {"changed": True}})
    connection = sqlite3.connect(tmp_path / DATABASE)
    connection.execute("DELETE FROM actions WHERE step=1")
    connection.commit()
    with pytest.raises(ValueError, match="Missing action"):
        read_episode(tmp_path / DATABASE, "test:0:1")
    connection.execute("PRAGMA user_version=999")
    connection.close()
    with pytest.raises(ValueError, match="Unsupported inspection schema"):
        read_overview(tmp_path / DATABASE)


def test_legacy_summaries_preserve_missing_reward_and_do_not_invent_traces(tmp_path):
    folder = tmp_path / "results/legacy"
    folder.mkdir(parents=True)
    (folder / "selection_seed0_episodes.json").write_text(
        json.dumps(
            [dict(window="2021-05-01", action_counts=[8, 2], mean_carbon_reward=0.2)]
        )
    )
    assert discover_runs(tmp_path) == [folder]
    rows = legacy_episodes(folder)
    assert len(rows) == 1
    assert "training_reward_sum" not in rows[0]["summary"]
    assert not (folder / DATABASE).exists()


def test_streamlit_empty_legacy_and_recorded_navigation_are_readonly(
    tmp_path, monkeypatch
):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("SCHEDULING_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        torch, "load", lambda *args, **kwargs: pytest.fail("Dashboard loaded a model")
    )
    script = Path(__file__).resolve().parents[1] / "dashboard.py"
    app = AppTest.from_file(str(script), default_timeout=20).run()
    assert not app.exception
    assert any("No saved runs" in item.value for item in app.info)
    assert not (tmp_path / "results").exists()
    folder = tmp_path / "results/recorded"
    folder.mkdir(parents=True)
    record_episode(folder)
    app.run()
    assert not app.exception and not app.error
    assert any("Initial state" in item.value for item in app.info)
    next(button for button in app.button if button.label == "Next").click().run()
    assert not app.exception and not app.error
    assert any("Action 1:" in item.value for item in app.subheader)
    app.slider[0].set_value(3).run()
    assert not app.exception and not app.error
    assert any("Action 3:" in item.value for item in app.subheader)
    clock = next(radio for radio in app.radio if radio.label == "Queue clock")
    clock.set_value("At next arrival / final drain").run()
    assert not app.exception and not app.error
    legacy = tmp_path / "results/legacy"
    legacy.mkdir()
    (legacy / "final_seed0_episodes.json").write_text(
        json.dumps([dict(window="2021-05-01", action_counts=[1, 1])])
    )
    app.run()
    app.sidebar.selectbox[0].set_value(legacy).run()
    assert not app.exception
    assert any("Legacy summary only" in item.value for item in app.warning)
    assert any("not saved" in item.value for item in app.info)
