"""Current training pipeline, frozen May selection, safety gates and safe resume.

The end-to-end fixture is synthetic even when its dates say May/June. Nothing
here reads the real workload, starts a worker, or selects a setting on June.
"""

from pathlib import Path
from dataclasses import fields
import json
import pickle
import numpy as np
import pytest
import torch
from src import train
from src.train import write_json
from src.evaluate import pareto, combined_q
from src.data import (
    Carbon,
    Request,
    Outcome,
    Job,
    timestamp,
    input_fingerprints,
    prepare,
)
from src.model import D3QNConfig
from helpers import (
    tiny_bundle,
    tiny_config,
    topology,
    shaped_environment,
    shaped_topology,
)

ROOT = Path(__file__).resolve().parents[1]


def test_progress_json_handles_numpy_scalars(tmp_path):
    path = tmp_path / "status.json"
    write_json(
        path, dict(truncated=np.bool_(False), value=np.float32(1.25), count=np.int64(2))
    )
    assert json.loads(path.read_text()) == dict(truncated=False, value=1.25, count=2)


def test_pareto_keeps_carbon_qos_tradeoffs():
    rows = [
        dict(cohort_emissions_kg_provisional=c, paper_mean_qos=q)
        for c, q in [(1, 0.1), (2, 0.3), (3, 0.2), (4, 0.4)]
    ]
    assert pareto(rows) == [rows[0], rows[1], rows[3]]


def test_q_standardization_is_scale_invariant():
    class Agent:
        def __init__(self, q):
            self.q = np.array(q, float)

        def q_values(self, state):
            return self.q

    mask = np.array([True, True, False])
    a = combined_q([Agent([1, 2, 999]), Agent([6, 3, -999])], [0.2, 0.8], None, mask)
    b = combined_q([Agent([1001, 2001, 0]), Agent([12, 6, 0])], [0.2, 0.8], None, mask)
    assert np.array_equal(a, b) and np.argmax(a) == 0
    with pytest.raises(ValueError):
        combined_q([Agent([1, 2, 3])], [float("nan")], None, mask)


def test_co_training_shared_actions_separate_replay_episode_exploration(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    path = train.train_ensemble(
        tiny_bundle(), run, tiny_config(), "final", 0, topology(), ["2021-05-01"]
    )
    agents, context = train.load_ensemble(path)
    assert context["iteration"] == 4
    assert len({id(a.memory) for a in agents}) == 3
    assert all(a.episodes == 2 and a.steps == 4 for a in agents)
    assert all(a.epsilon == pytest.approx(0.4 * 0.995**2) for a in agents)
    assert all(
        np.array_equal(agents[0].memory.arrays["actions"], a.memory.arrays["actions"])
        for a in agents[1:]
    )
    assert all(
        np.array_equal(agents[0].memory.arrays["states"], a.memory.arrays["states"])
        for a in agents[1:]
    )
    assert not np.array_equal(
        agents[0].memory.arrays["rewards"], agents[2].memory.arrays["rewards"]
    )
    assert all(
        a.last_diagnostics == {} for a in agents
    )  # diagnostics not needed to resume Adam/replay
    assert "jobs" not in context["environment"]["state"]
    assert len(context["history"]) == 2


@pytest.mark.parametrize("mode", ["additive", "shaped"])
def test_atomic_ensemble_resume_matches_uninterrupted_training(
    tmp_path, monkeypatch, mode
):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    reward_mode = "additive" if mode == "shaped" else mode
    config = tiny_config() | {
        "reward_mode": reward_mode,
        "reward_normalization": "none",
    }
    top = topology() | {
        "reward_mode": reward_mode,
        "reward_scale": {"carbon_scale_kg": 0.01},
        "service_min_qos": 0.95,
    }
    if mode == "shaped":
        config.update(reward_centering=True, reward_shaping="reservation_potential")
        top.update(
            reward_centering=True,
            reward_shaping="reservation_potential",
            observation_mode="queue_pressure",
        )
    reference = tmp_path / "reference"
    reference.mkdir()
    ref_path = train.train_ensemble(
        tiny_bundle(), reference, config, "final", 0, top, ["2021-05-01"]
    )
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    original = train.save_ensemble

    def stop_after_checkpoint(path, agents, context):
        original(path, agents, context)
        raise RuntimeError("synthetic interruption after atomic checkpoint")

    monkeypatch.setattr(train, "save_ensemble", stop_after_checkpoint)
    with pytest.raises(RuntimeError):
        train.train_ensemble(
            tiny_bundle(), interrupted, config, "final", 0, top, ["2021-05-01"]
        )
    monkeypatch.setattr(train, "save_ensemble", original)
    resumed_path = train.train_ensemble(
        tiny_bundle(), interrupted, config, "final", 0, top, ["2021-05-01"]
    )
    a, ca = train.load_ensemble(ref_path)
    b, cb = train.load_ensemble(resumed_path)
    assert ca["history"] == cb["history"]
    for x, y in zip(a, b):
        assert x.episodes == y.episodes and x.epsilon == y.epsilon
        assert all(
            torch.equal(p, q)
            for p, q in zip(x.model.parameters(), y.model.parameters())
        )
        assert x.learn() == y.learn()


def test_legacy_ensemble_checkpoint_refused(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({"states": 330, "actions": 8}, path)
    with pytest.raises(ValueError, match="incompatible"):
        train.load_ensemble(path)


def test_worker_lock_prevents_duplicate(tmp_path):
    with train.worker_lock(tmp_path):
        with pytest.raises(ValueError, match="already running"):
            with train.worker_lock(tmp_path):
                pass


def test_carbon_changes_invalidate_v3_cache_without_using_v2(tmp_path):
    external = tmp_path / "data/external"
    external.mkdir(parents=True)
    csv = external / "carbon_emissions_data_15m.csv"
    csv.write_text("original")
    cache = tmp_path / "results/cache"
    cache.mkdir(parents=True)
    result = {"manifest": {"files": input_fingerprints(tmp_path)}}
    with (cache / "selection_vc_v3.pkl").open("wb") as handle:
        pickle.dump(result, handle)
    assert prepare(tmp_path) == result
    csv.write_text("changed")
    with pytest.raises(ValueError, match="carbon inputs changed"):
        prepare(tmp_path)


def test_daily_eligibility_and_no_individual_job_omission():
    bundle = tiny_bundle()
    eligible, excluded = train.eligible_days(
        bundle, ["2021-05-01", "2021-05-02"], topology()
    )
    assert eligible == ["2021-05-01"] and excluded[0]["cohort_jobs"] == 0
    assert train.make_env(bundle, "2021-05-01", topology()).observation().shape == (5,)
    with pytest.raises(ValueError):
        train.eligible_days(bundle, ["2021-05-31"], topology())


def test_daily_case_budget_and_lightweight_ensemble_export(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    config = tiny_config()
    config.pop("steps_per_agent")
    config["episodes_per_phase"] = 3
    run = tmp_path / "episodes"
    run.mkdir()
    checkpoint = train.train_ensemble(
        tiny_bundle(), run, config, "final", 0, topology(), ["2021-05-01"]
    )
    agents, context = train.load_ensemble(checkpoint)
    assert context["iteration"] == 6 and all(a.episodes == 3 for a in agents)
    output = tmp_path / "export.pt"
    train.export_ensemble(checkpoint, output)
    compact = torch.load(output, weights_only=True)
    assert output.stat().st_size < checkpoint.stat().st_size
    assert all("replay" not in a and "optimizer" not in a for a in compact["agents"])
    for full, payload in zip(agents, compact["agents"]):
        light = train.InferenceAgent(payload)
        assert np.array_equal(
            full.q_values(np.zeros(5, np.float32)),
            light.q_values(np.zeros(5, np.float32)),
        )


def test_complete_bounded_pipeline_freezes_may_before_june_and_does_not_reevaluate_on_resume(
    tmp_path, monkeypatch
):
    from argparse import Namespace

    config = json.loads((train.ROOT / "config.json").read_text())
    config.update(
        seeds=[0],
        ensemble_resolution=1.0,
        batch_size=2,
        learning_starts=2,
        replay_capacity=20,
        checkpoint_every=2,
        validation_every=2,
        hidden=[8],
        heads=[4],
        minimum_qos_ratio=0.0,
    )
    # Four updates test plumbing, not convergence. Dedicated gate regressions
    # separately prove rejection of unacceptable May models before June.
    (tmp_path / "config.json").write_text(json.dumps(config))
    bundle = tiny_bundle()
    bundle.update(capacity=8, node_labels=list(range(8)))
    days = [
        "2021-05-01",
        "2021-05-03",
        "2021-05-22",
        "2021-05-23",
        "2021-06-02",
        "2021-06-09",
        "2021-06-16",
        "2021-06-23",
    ]
    jobs = []
    for day in days:
        for i, source in enumerate(bundle["jobs"]):
            from dataclasses import replace

            start = timestamp(day) + i * 17
            jid = len(jobs)
            jobs.append(
                replace(
                    source,
                    request=replace(source.request, job_id=jid, submit=start, gpus=4),
                    outcome=replace(
                        source.outcome, original_start=start, original_end=start + 60
                    ),
                )
            )
    bundle["jobs"] = jobs
    bundle["allocations"] = {j.request.job_id: [j.request.job_id % 2] for j in jobs}
    times = np.arange(timestamp("2021-04-01"), timestamp("2021-07-01"), 300)
    bundle["carbon"] = Carbon(times, np.full(len(times), 100.0))
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "prepare", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(
        train, "profile_cpu", lambda *args, **kwargs: dict(threads=1, batch=2)
    )
    run = tmp_path / "results/e2e"
    run.mkdir(parents=True)
    original_train = train.train_ensemble
    phases = []

    def traced_training(
        bundle, run_dir, config, phase, seed, topology, days, validation_days=()
    ):
        assert all(d.startswith("2021-05-") for d in days)
        assert topology["reward_scale"] == json.loads(
            (run / "reward_scale.json").read_text()
        )
        phases.append(phase)
        return original_train(
            bundle, run_dir, config, phase, seed, topology, days, validation_days
        )

    original_evaluate = train.evaluate_agents
    june_calls = []

    def traced_evaluation(bundle, agents, days, topology, combinations, seed):
        assert topology["reward_scale"] == json.loads(
            (run / "reward_scale.json").read_text()
        )
        if any(d.startswith("2021-06-") for d in days):
            assert (run / "frozen_selection.json").exists() and "final" in phases
            june_calls.append(1)
        return original_evaluate(bundle, agents, days, topology, combinations, seed)

    monkeypatch.setattr(train, "train_ensemble", traced_training)
    monkeypatch.setattr(train, "evaluate_agents", traced_evaluation)
    original_baselines = train.baseline_suite

    def checked_baselines(bundle, days, topology, output):
        if any(d.startswith("2021-06-") for d in days):
            assert (
                "final" in phases
            )  # No June baseline evaluation before final May training passes.
        return original_baselines(bundle, days, topology, output)

    monkeypatch.setattr(train, "baseline_suite", checked_baselines)
    train.run(Namespace(resume=False, steps=4, smoke=False, prepare_only=False), run)
    rows = json.loads((run / "june_results.json").read_text())
    assert len(rows) == 40 and all(
        r["jobs"] == r["completed"] and r["unfinished"] == 0 for r in rows
    )
    assert (run / "benchmark_report.md").exists() and june_calls == [1]
    baseline_mtime = (run / "june_baselines.json").stat().st_mtime_ns
    train.run(Namespace(resume=True, steps=None, smoke=False, prepare_only=False), run)
    assert june_calls == [1]
    assert (run / "june_baselines.json").stat().st_mtime_ns == baseline_mtime


def test_command_refuses_zero_steps_and_preserves_old_run_status(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", "--steps", "0"])
    with pytest.raises(SystemExit):
        train.main()
    old = tmp_path / "results/old"
    old.mkdir(parents=True)
    (old / "configuration.json").write_text('{"gamma":0.999}')
    (old / "status.json").write_text('{"status":"complete"}')
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume", "--run-id", "old"])
    with pytest.raises(SystemExit):
        train.main()
    assert json.loads((old / "status.json").read_text()) == {"status": "complete"}


def test_final_selects_best_passing_may_checkpoint_not_last(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    config = tiny_config() | dict(
        reward_mode="additive", validation_every=2, minimum_qos_ratio=0.95
    )
    calls = iter([(1.0, 1.0), (1.0, 0.5), (0.1, 0.9)])

    def metrics(*args):
        qos, reward = next(calls)
        return dict(jobs=2, paper_mean_qos=qos, objective_reward_mean=reward)

    monkeypatch.setattr(train, "rollout", metrics)
    path = train.train_ensemble(
        tiny_bundle(),
        run,
        config,
        "final",
        0,
        topology()
        | {"reward_mode": "additive", "reward_scale": {"carbon_scale_kg": 1.0}},
        ["2021-05-01"],
        ["2021-05-01"],
    )
    assert path.name == "final_seed0_best.pt"
    _, context = train.load_ensemble(path, inference=True)
    assert context["iteration"] == 2
    validation = [
        __import__("json").loads(l)
        for l in (run / "validation.jsonl").read_text().splitlines()
    ]
    assert [v["qos_gate_passed"] for v in validation] == [True, False]


def test_persistent_bad_may_qos_stops_before_june(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    config = tiny_config() | dict(
        reward_mode="additive",
        steps_per_agent=20,
        validation_every=2,
        minimum_qos_ratio=0.95,
        max_failed_validations=2,
        gate_warmup_decisions=2,
    )
    monkeypatch.setattr(
        train,
        "rollout",
        lambda env, policy: dict(
            paper_mean_qos=1.0 if isinstance(policy, train.Heuristic) else 0.1,
            jobs=2,
            objective_reward_mean=0.8,
        ),
    )
    with pytest.raises(ValueError, match="June evaluation refused"):
        train.train_ensemble(
            tiny_bundle(),
            run,
            config,
            "final",
            0,
            topology()
            | {"reward_mode": "additive", "reward_scale": {"carbon_scale_kg": 1.0}},
            ["2021-05-01"],
            ["2021-05-01"],
        )
    checkpoint = tmp_path / "models/checkpoints/run/final_seed0.pt"
    _, context = train.load_ensemble(checkpoint)
    assert context["iteration"] == 4 and context["failed_validations"] == 2
    assert (run / "final_seed0_early_stop.json").exists()


def test_code_guide_names_every_configuration_record_transition_and_metric_field():
    """A renamed/new field should not silently leave the schema reference stale."""
    guide = (ROOT / "docs/code_guide.md").read_text()
    config = json.loads((ROOT / "config.json").read_text())
    simulator = shaped_environment(
        top=shaped_topology()
        | {
            "node_counts": [1] * 8,
            "carbon_multipliers": [1.0] * 8,
        }
    )
    assert len(simulator.observation()) == 28
    while True:
        _, _, done, truncated, info = simulator.step(0)
        assert not truncated
        if done:
            break
    schema_names = (
        set(config) | set(simulator.metrics()) | set(info) | set(info["service"])
    )
    for record in (Request, Outcome, Job, D3QNConfig):
        schema_names.update(field.name for field in fields(record))
    missing = sorted(name for name in schema_names if f"`{name}`" not in guide)
    assert not missing, missing
