"""Coordinate preparation, ensemble learning, May selection and frozen evaluation.

Order: prepare selection data -> freeze topology/reward scale -> benchmark CPU
settings -> train/check May selection -> freeze choices -> refit on May ->
evaluate frozen choices on June. Importing this module starts none of these.

A decision is ONE arriving job. An episode/case is ONE complete UTC arrival day,
including its execution tails. Neither is a wall-clock second or minute.
See docs/code_guide.md for schemas, configuration and saved artifact formats.
"""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from .data import prepare, timestamp, profile_cost
from .model import D3QN, D3QNConfig, InferenceAgent
from .environment import SchedulingEnv, PROTOCOL, virtual_topology, gpu_demand
from .rewards import fit_carbon_scale, scalarize
from .evaluate import (
    Ensemble,
    Heuristic,
    combined_q,
    rollout,
    weight_grid,
    pareto,
    build_report,
)

ROOT = Path(__file__).resolve().parents[1]


# CORE: full experiment workflow
def run(args, run_dir):
    """Execute the explicitly requested pipeline in an already locked directory.

    args holds resume/steps/smoke/prepare_only. Source/config/input differences
    reject unsafe resume. Final May fitting keeps the original reward scale;
    June is never consulted for fitting, tuning or checkpoint selection.
    """
    # 1. Resolve current/frozen settings and reject incompatible resume requests.
    config = json.loads((ROOT / "config.json").read_text())
    if config.get("protocol") != PROTOCOL:
        raise ValueError("config is not the VC routing protocol")
    if args.resume:
        if args.steps is not None or args.smoke or args.prepare_only:
            raise ValueError("resume preserves frozen settings")
        config = json.loads((run_dir / "configuration.json").read_text())
        if config.get("protocol") != PROTOCOL:
            raise ValueError("old admission experiment cannot resume as VC routing")
        if (
            json.loads((run_dir / "source_fingerprints.json").read_text())
            != source_fingerprints()
        ):
            raise ValueError(
                "source changed since checkpoint; create a new run rather than silently changing protocol"
            )
    else:
        if (run_dir / "configuration.json").exists():
            raise ValueError("run already exists; use --resume or a new run ID")
        if args.steps is not None:
            config["steps_per_agent"] = args.steps
            config.pop("episodes_per_phase", None)
        if args.smoke:
            config.update(
                steps_per_agent=2000, validation_every=2000, checkpoint_every=2000
            )
            config.pop("episodes_per_phase", None)
    validate_config(config)
    bundle = prepare(ROOT)
    if args.prepare_only:
        write_json(run_dir / "data_contract.json", bundle["manifest"])
        return
    topology = make_topology(bundle, config)
    # 2. Identify full-tail May cases before calibrating the fixed reward scale.
    selection, selection_excluded = eligible_days(
        bundle, [f"2021-05-{d:02}" for d in range(1, 22)], topology
    )
    validation, validation_excluded = eligible_days(
        bundle, [f"2021-05-{d:02}" for d in range(22, 27)], topology
    )
    if config.get("reward_mode") == "additive":
        scale_path = run_dir / "reward_scale.json"
        expected = fit_carbon_scale(bundle, selection, topology)
        if scale_path.exists() and json.loads(scale_path.read_text()) != expected:
            raise ValueError("frozen May reward scale differs; create a new run")
        if args.resume and not scale_path.exists():
            raise ValueError("resume requires the saved frozen May reward scale")
        write_json(scale_path, expected)
        topology["reward_scale"] = expected
    write_json(
        run_dir / "eligible_selection.json",
        dict(
            fit=selection,
            validation=validation,
            excluded=selection_excluded + validation_excluded,
            topology=topology,
        ),
    )
    if not args.resume:
        # 3. Freeze the implementation/config/input contract before learning.
        profile = profile_cpu(
            bundle, selection[0], topology, run_dir / "cpu_profile.json"
        )
        config.update(cpu_threads=profile["threads"], batch_size=profile["batch"])
        write_json(run_dir / "configuration.json", config)
        write_json(run_dir / "source_fingerprints.json", source_fingerprints())
        write_json(run_dir / "data_contract.json", bundle["manifest"])
    baseline_suite(
        bundle, validation, topology, run_dir / "may_validation_baselines.json"
    )
    # 4. Fit on early May and validate complete held-out May days.
    selected = train_ensemble(
        bundle, run_dir, config, "selection", 0, topology, selection, validation
    )
    if args.smoke:
        write_json(
            run_dir / "status.json",
            dict(status="smoke_complete", checkpoint=str(selected)),
        )
        return
    agents, _ = load_ensemble(selected, inference=True)
    combinations = weight_grid(config["ensemble_resolution"])
    validation_rows = evaluate_agents(
        bundle, agents, validation, topology, combinations, 0
    )
    write_json(run_dir / "may_validation_frontier.json", validation_rows)
    # 5. Freeze ALL choices before June evaluation, including the evaluated grid.
    frozen = dict(
        protocol=PROTOCOL,
        config=config,
        topology=topology,
        ensemble_combinations=combinations,
        files=bundle["manifest"]["files"],
        selection_checkpoint=str(selected),
        validation_frontier={
            day: pareto([r for r in validation_rows if r["window"] == day])
            for day in validation
        },
    )
    freeze_path = run_dir / "frozen_selection.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != json.loads(
        json.dumps(frozen, default=json_default)
    ):
        raise ValueError("May selection differs from frozen selection")
    write_json(freeze_path, frozen)
    del bundle, agents
    # 6. Refit only the May power predictor; retain the original reward scale.
    final = prepare(ROOT, final=True)
    if final["manifest"]["files"] != frozen["files"]:
        raise ValueError("inputs changed after May selection")
    days, excluded = eligible_days(
        final, [f"2021-05-{d:02}" for d in range(1, 32)], topology
    )
    june, june_excluded = eligible_days(
        final, ["2021-06-02", "2021-06-09", "2021-06-16", "2021-06-23"], topology
    )
    write_json(
        run_dir / "eligible_final.json",
        dict(fit=days, excluded=excluded, june=june, june_excluded=june_excluded),
    )
    baseline_rows = None
    # Evaluation rows commit atomically per seed. Never rerun already evaluated
    # June seeds on resume; a source/config/input change is refused above.
    all_rows = []
    # 7. Run seeds sequentially; evaluate June only after final May health checks.
    for seed in config["seeds"]:
        # Final May checks are training-health checks (these days are now in fit),
        # not a fresh claim of held-out validation. June is never used to select.
        checkpoint = train_ensemble(
            final, run_dir, config, "final", seed, topology, days, validation
        )
        if baseline_rows is None:
            baseline_rows = baseline_suite(
                final, june, topology, run_dir / "june_baselines.json"
            )
        export_ensemble(
            checkpoint, ROOT / f"models/trained/{run_dir.name}/final_seed{seed}.pt"
        )
        output = run_dir / f"june_seed{seed}.json"
        if output.exists():
            seed_rows = json.loads(output.read_text())
            expected = len(june) * (len(combinations) + 3)
            if len(seed_rows) != expected or any(
                r["unfinished"] or r["completed"] != r["jobs"] for r in seed_rows
            ):
                raise ValueError("incomplete cached June evaluation")
        else:
            agents, _ = load_ensemble(checkpoint, inference=True)
            seed_rows = evaluate_agents(
                final, agents, june, topology, combinations, seed
            )
            write_json(output, seed_rows)
        all_rows += seed_rows + [dict(seed=seed, **r) for r in baseline_rows]
    write_json(run_dir / "june_results.json", all_rows)
    build_report(run_dir)
    write_json(
        run_dir / "status.json",
        dict(status="complete", protocol=PROTOCOL, pid=os.getpid()),
    )


# CORE: one training phase and its shared action loop
def train_ensemble(
    bundle,
    run_dir,
    config,
    phase,
    seed,
    topology,
    days,
    validation_days=(),
    *,
    record_actions=True,
):
    """Train with a complete compact trace by default; always close the writer.

    record_actions=False is a diagnostic equivalence-test seam, not a production
    JSON setting. The dashboard never calls this function. Existing runs cannot
    bypass source fingerprints or fabricate missing action history on resume.
    """
    from .inspection import TraceRecorder

    # Invalid learning settings must fail for their original reason BEFORE any
    # trace identity check or filesystem writes, including on diagnostic calls.
    if (
        topology.get("reward_mode", "paper") == "additive"
        and config.get("reward_normalization", "none") != "none"
    ):
        raise ValueError(
            "additive reward requires fixed scaling; minibatch reward normalization refused"
        )
    if (
        topology.get("reward_centering", False)
        or topology.get("reward_shaping", "none") != "none"
    ):
        if config.get("discount_mode", "decision") != "decision":
            raise ValueError("shaped VC rewards require per-decision discounting")
    if topology.get("reward_shaping", "none") != "none" and topology.get(
        "shaping_gamma", 0.99
    ) != config.get("gamma", 0.99):
        raise ValueError("shaping gamma must equal the learner gamma")
    if not record_actions:
        return _train_ensemble(
            bundle, run_dir, config, phase, seed, topology, days, validation_days
        )
    metadata = dict(
        run_id=run_dir.name,
        kind="training",
        protocol=PROTOCOL,
        config=config,
        preferences=config["preferences"],
        files=bundle["manifest"]["files"],
        source=source_fingerprints(),
        warning="Shared training actions; separate agent rewards. Emissions remain provisional.",
    )
    with TraceRecorder(run_dir, metadata) as recorder:
        return _train_ensemble(
            bundle,
            run_dir,
            config,
            phase,
            seed,
            topology,
            days,
            validation_days,
            recorder=recorder,
        )


def _train_ensemble(
    bundle,
    run_dir,
    config,
    phase,
    seed,
    topology,
    days,
    validation_days=(),
    *,
    recorder=None,
):
    """Train one phase/seed; return its best acceptable May checkpoint path.

    bundle comes from data.prepare(); days/validation_days are UTC date strings.
    phase labels checkpoint files ('selection' or 'final'). One shared action
    feeds three independent networks/replays, each with preference-specific
    centered utility plus the SAME potential-difference shaping term.

    decision_count counts jobs; agent.episodes counts complete daily cases.
    Validation uses full cases and UNshaped utility. A finite decision budget
    may stop mid-case: preserve that state as NONterminal for exact resume.
    """
    # SETUP: build the environment and the three learners.
    torch.set_num_threads(config["cpu_threads"])

    # A diagnostic may isolate QoS. Its checkpoint selection must use that same
    # objective, rather than accidentally selecting on the mixed carbon reward.
    def environment(day):
        """Create a fresh case with the phase's fixed evaluation preference."""
        return make_env(
            bundle,
            day,
            topology,
            weights=config.get("evaluation_preferences", (1.0, 1.0)),
        )

    window_rng = np.random.default_rng(seed)
    day = days[0]
    simulator = environment(day)
    if simulator.reward_mode != config.get("reward_mode", "paper"):
        raise ValueError("environment/trainer reward modes differ")
    if (
        simulator.reward_mode == "additive"
        and config.get("reward_normalization", "none") != "none"
    ):
        raise ValueError(
            "additive reward requires fixed scaling; minibatch reward normalization refused"
        )
    if (
        simulator.reward_centering or simulator.reward_shaping != "none"
    ) and config.get("discount_mode", "decision") != "decision":
        raise ValueError("shaped VC rewards require per-decision discounting")
    if simulator.reward_shaping != "none" and simulator.shaping_gamma != config.get(
        "gamma", 0.99
    ):
        raise ValueError("shaping gamma must equal the learner gamma")
    agent_settings = {
        k: config[k] for k in D3QNConfig.__dataclass_fields__ if k in config
    }
    agent_settings.pop("seed", None)
    if config.get("normalize_observations", False):
        agent_settings["input_scale"] = simulator.observation_scale()
    agents = [
        D3QN(
            len(simulator.observation()),
            len(topology["node_counts"]),
            D3QNConfig(**agent_settings, seed=seed * 10 + i),
        )
        for i in range(3)
    ]
    # MISCELLANEOUS: validation baselines, checkpoint restore, and trace recovery.
    checkpoint_path = ROOT / f"models/checkpoints/{run_dir.name}/{phase}_seed{seed}.pt"
    best_checkpoint_path = checkpoint_path.with_name(checkpoint_path.stem + "_best.pt")
    decision_count = 0
    best_validation_score = -float("inf")
    episode_history = []
    failed_validations = 0
    baselines = {
        d: rollout(environment(d), Heuristic("earliest_finish"))
        for d in validation_days
    }
    baseline_qos = {d: m["paper_mean_qos"] for d, m in baselines.items()}
    if checkpoint_path.exists():
        agents, context = load_ensemble(checkpoint_path)
        if (
            context["config"] != config
            or context["files"] != bundle["manifest"]["files"]
        ):
            raise ValueError("checkpoint config/input fingerprints differ")
        decision_count, day, best_validation_score, episode_history = (
            context["iteration"],
            context["day"],
            context["best"],
            context["history"],
        )
        window_rng.bit_generator.state = context["window_rng"]
        failed_validations = context.get("failed_validations", 0)
        simulator = environment(day)
        simulator.load_state_dict(context["environment"])
    if recorder is not None:
        watermark = (
            context.get("trace_watermark")
            if checkpoint_path.exists()
            else dict(phase=phase, seed=seed, iteration=0, episode=1, step=0)
        )
        if watermark is None:
            raise ValueError(
                "Checkpoint lacks full inspection history; use a fresh run"
            )
        recorder.reconcile(phase, seed, watermark)
    started_at = time.perf_counter()
    initial_decision_count = decision_count

    # SETUP: decide when this training phase ends.
    def budget_remaining():
        """Use exactly one clock: shared job decisions OR complete-case count."""
        return (
            decision_count < config["steps_per_agent"]
            if "steps_per_agent" in config
            else agents[0].episodes < config["episodes_per_phase"]
        )

    # MISCELLANEOUS: keep the recorded actions aligned with the saved checkpoint.
    def trace_watermark():
        """The resumable environment may be the empty NEXT case after completion."""
        if recorder is None:
            return None
        return recorder.watermark(
            phase, seed, decision_count, agents[0].episodes + 1, simulator.steps
        )

    # CORE: choose a route, receive feedback, and update each learner.
    while budget_remaining():
        state, mask = simulator.observation(), simulator.mask()
        # MISCELLANEOUS: capture the decision state for dashboard playback.
        if recorder is not None:
            from .inspection import decision_snapshot

            identity = recorder.begin_episode(
                simulator, phase, seed, agents[0].episodes + 1, day, decision_count
            )
            before = decision_snapshot(simulator, state, mask)
        # CORE: choose one route and apply it once.
        exploration = window_rng.random() < agents[0].epsilon
        q_details = {} if recorder is not None and not exploration else None
        if exploration:
            action = int(window_rng.choice(np.flatnonzero(mask)))
        else:
            action = int(
                combined_q(
                    agents,
                    config["training_ensemble_weights"],
                    state,
                    mask,
                    diagnostics=q_details,
                ).argmax()
            )
        next_observation, _, done, truncated, info = simulator.step(action)
        if truncated:
            if recorder is not None:
                recorder.mark_truncated(identity, info["reason"])
            raise ValueError(
                "training tail crossed May boundary; no partial result accepted"
            )
        learning_components = np.asarray(info["learning_reward_components"])
        rewards = []
        # CORE: give each learner its own reward for the shared decision.
        for agent, preference in zip(agents, config["preferences"]):
            reward = (
                scalarize(learning_components, preference, simulator.reward_mode)
                + info["shaping_reward"]
            )
            rewards.append(reward)
            agent.steps += 1
            agent.remember(
                state,
                action,
                reward,
                next_observation,
                done,
                info["action_mask"],
                minutes=1.0,
            )
        decision_count += 1
        # MISCELLANEOUS: save the action and its outcome for playback.
        if recorder is not None:
            recorder.record_action(
                identity,
                simulator,
                before,
                action,
                info,
                rewards,
                iteration=decision_count,
                exploration=exploration,
                q_details=q_details,
            )
        # CORE: train on replay and start another case when the episode ends.
        if decision_count % config["gradient_every"] == 0:
            for agent in agents:
                agent.learn()
        if done:
            # Only complete cases decay episode-based exploration.
            metrics = simulator.metrics()
            episode_history.append(
                dict(iteration=decision_count, window=day, **metrics)
            )
            if recorder is not None:
                recorder.finish_episode(identity, metrics)
            for agent in agents:
                agent.end_episode()
            day = str(window_rng.choice(days))
            simulator = environment(day)
        # MISCELLANEOUS: periodic evaluation and best-model selection.
        if validation_days and decision_count % config["validation_every"] == 0:
            metrics = [
                dict(
                    window=d,
                    **rollout(
                        environment(d),
                        Ensemble(agents, config["training_ensemble_weights"]),
                    ),
                )
                for d in validation_days
            ]
            score = (
                float(
                    np.average(
                        [m["objective_reward_mean"] for m in metrics],
                        weights=[m["jobs"] for m in metrics],
                    )
                )
                if simulator.reward_mode == "additive"
                else float(np.mean([m["paper_multiplicative_mean"] for m in metrics]))
            )
            validation_passed = all(
                m["paper_mean_qos"]
                >= config.get("minimum_qos_ratio", 0.0) * baseline_qos[m["window"]]
                for m in metrics
            )
            service_checks = {
                m["window"]: service_gate(m, baselines[m["window"]]) for m in metrics
            }
            if config.get("require_service_gate", False):
                validation_passed = validation_passed and all(
                    check["passed"] for check in service_checks.values()
                )
            failed_validations = 0 if validation_passed else failed_validations + 1
            with (run_dir / "validation.jsonl").open("a") as handle:
                handle.write(
                    json.dumps(
                        dict(
                            iteration=decision_count,
                            phase=phase,
                            seed=seed,
                            score=score,
                            qos_gate_passed=validation_passed,
                            baseline_qos=baseline_qos,
                            service_checks=service_checks,
                            score_definition=(
                                "pooled mean unshaped additive objective"
                                if simulator.reward_mode == "additive"
                                else "mean paper utility"
                            ),
                            rows=metrics,
                        ),
                        default=json_default,
                    )
                    + "\n"
                )
            if validation_passed and score > best_validation_score:
                best_validation_score = score
                save_ensemble(
                    best_checkpoint_path,
                    agents,
                    dict(
                        iteration=decision_count, validation=metrics, topology=topology
                    ),
                )
        # MISCELLANEOUS: progress logs, checkpoint saves, and the early-stop guard.
        finished = not budget_remaining()
        if decision_count % 1000 == 0 or finished:
            status = dict(
                protocol=PROTOCOL,
                status="training",
                phase=phase,
                seed=seed,
                iteration=decision_count,
                target=config.get("steps_per_agent", config.get("episodes_per_phase")),
                target_unit=(
                    "decisions"
                    if "steps_per_agent" in config
                    else "complete_daily_cases"
                ),
                episodes=agents[0].episodes,
                epsilon=agents[0].epsilon,
                diagnostics=[a.last_diagnostics for a in agents],
                steps_per_second=(decision_count - initial_decision_count)
                / max(time.perf_counter() - started_at, 1e-6),
                last_job={k: v for k, v in info.items() if k != "action_mask"},
                pid=os.getpid(),
            )
            write_json(run_dir / "status.json", status)
            with (run_dir / "progress.jsonl").open("a") as handle:
                handle.write(json.dumps(status, default=json_default) + "\n")
            print(
                "TRAIN", phase, seed, decision_count, status["diagnostics"], flush=True
            )
        if decision_count % config["checkpoint_every"] == 0 or finished:
            # Resumable latest state is distinct from best validated weights.
            save_ensemble(
                checkpoint_path,
                agents,
                dict(
                    iteration=decision_count,
                    day=day,
                    best=best_validation_score,
                    history=episode_history,
                    config=config,
                    files=bundle["manifest"]["files"],
                    topology=topology,
                    environment=simulator.state_dict(),
                    window_rng=window_rng.bit_generator.state,
                    failed_validations=failed_validations,
                    trace_watermark=trace_watermark(),
                ),
            )
        if (
            validation_days
            and config.get("max_failed_validations", 0)
            and decision_count >= config.get("gate_warmup_decisions", 50000)
            and failed_validations >= config["max_failed_validations"]
        ):
            # Save resumable last state even when the guard falls between checkpoints.
            save_ensemble(
                checkpoint_path,
                agents,
                dict(
                    iteration=decision_count,
                    day=day,
                    best=best_validation_score,
                    history=episode_history,
                    config=config,
                    files=bundle["manifest"]["files"],
                    topology=topology,
                    environment=simulator.state_dict(),
                    window_rng=window_rng.bit_generator.state,
                    failed_validations=failed_validations,
                    trace_watermark=trace_watermark(),
                ),
            )
            write_json(
                run_dir / f"{phase}_seed{seed}_early_stop.json",
                dict(
                    iteration=decision_count,
                    reason="consecutive May QoS gate failures",
                    failed_validations=failed_validations,
                ),
            )
            break
    write_json(run_dir / f"{phase}_seed{seed}_episodes.json", episode_history)
    if (
        validation_days
        and (
            config.get("minimum_qos_ratio", 0.0) > 0
            or config.get("require_service_gate", False)
        )
        and not best_checkpoint_path.exists()
    ):
        raise ValueError(
            "May QoS gate failed: no acceptable checkpoint; June evaluation refused"
        )
    return (
        best_checkpoint_path
        if validation_days and best_checkpoint_path.exists()
        else checkpoint_path
    )


# SETUP: topology and eligible daily cases
def make_env(bundle, day, topology, weights=(1.0, 1.0)):
    """Create one submitted-day simulator with the frozen topology/reward settings.

    Deadline is the EARLIER of next month and carbon end. Original allocations
    bind warm historical work only; they do not constrain new routing choices.
    """
    start = timestamp(day)
    jobs, warm = case_jobs(bundle, day)
    return SchedulingEnv(
        jobs,
        bundle["carbon"],
        bundle["capacity"],
        start,
        start + 86400,
        min(month_boundary(day), bundle["carbon"].end),
        topology=topology,
        weights=weights,
        warm_jobs=warm,
        warm_bindings={
            j.request.job_id: bundle["allocations"][j.request.job_id] for j in warm
        },
    )


def make_topology(bundle, config):
    """Build frozen VC/reward settings from May inventory and configuration.

    Keys include VC node counts, GPUs/node, factors, original node labels,
    observation/reward modes, service bounds and shaping settings. reward_scale
    is attached later, AFTER eligible May fitting cases have been identified.
    """
    may = [
        j
        for j in bundle["jobs"]
        if timestamp("2021-05-01") <= j.request.submit < timestamp("2021-06-01")
    ]
    topology = virtual_topology(
        bundle["capacity"],
        max(j.request.nodes for j in may),
        config["virtual_clusters"],
        config["topology_seed"],
        config["gpus_per_node"],
    )
    topology["node_labels"] = bundle["node_labels"]
    topology["observation_mode"] = config.get("observation_mode", "paper")
    topology["reward_mode"] = config.get("reward_mode", "paper")
    topology["service_min_qos"] = config.get("service_min_qos", 0.0)
    topology["service_max_wait_seconds"] = config.get("service_max_wait_seconds")
    topology.update(
        reward_centering=config.get("reward_centering", False),
        reward_shaping=config.get("reward_shaping", "none"),
        shaping_strength=config.get("shaping_strength", 0.1),
        shaping_time_scale_seconds=config.get("shaping_time_scale_seconds", 3600.0),
        shaping_gamma=config.get("gamma", 0.99),
    )
    return topology


def case_jobs(bundle, day):
    """Return (arrival_jobs, already_running_jobs) for one UTC date string.

    Arrival membership uses submission, not original execution. Warm jobs must
    already be executing at midnight; historical queued work is not reconstructed.
    """
    start = timestamp(day)
    jobs = [j for j in bundle["jobs"] if start <= j.request.submit < start + 86400]
    warm = [
        j
        for j in bundle["jobs"]
        if j.request.submit < start
        and j.outcome.original_start < start < j.outcome.original_end
    ]
    return jobs, warm


def month_boundary(day):
    """Return the next UTC month's start as Unix seconds (execution-tail cutoff)."""
    import pandas as pd

    return (pd.Timestamp(day, tz="UTC") + pd.offsets.MonthBegin(1)).timestamp()


def eligible_days(bundle, days, topology):
    """Conservative policy-independent tail bound; never drop individual jobs.

    For any VC: list scheduling finishes by last arrival/warm release + total
    GPU-work / minimum VC capacity + longest branch. This overbounds every
    routing action sequence, not only a favorable heuristic's schedule.
    """
    eligible, excluded = [], []
    for day in days:
        jobs, warm = case_jobs(bundle, day)
        try:
            if not jobs:
                raise ValueError("no arrival cohort")
            deadline = min(month_boundary(day), bundle["carbon"].end)
            if any(j.outcome.original_end > deadline for j in jobs + warm):
                raise ValueError(
                    "historical outcome/profile extends beyond the month boundary"
                )
            demand = [gpu_demand(j, topology["gpus_per_node"])[0] for j in jobs]
            smallest_vc_gpu_capacity = (
                min(topology["node_counts"]) * topology["gpus_per_node"]
            )
            latest_possible_completion = max(
                timestamp(day) + 86400,
                max((j.outcome.original_end for j in warm), default=timestamp(day)),
            )
            latest_possible_completion += sum(
                d * j.outcome.runtime for d, j in zip(demand, jobs)
            ) / smallest_vc_gpu_capacity + max(j.outcome.runtime for j in jobs)
            if latest_possible_completion > deadline:
                raise ValueError(
                    "conservative complete-tail bound exceeds month/carbon coverage"
                )
            # Eligibility validates geometry/coverage, before fitting any reward
            # scale. It does not compute or select a policy reward.
            check_topology = dict(
                topology,
                reward_mode="paper",
                reward_centering=False,
                reward_shaping="none",
            )
            make_env(bundle, day, check_topology)
            eligible.append(day)
        except ValueError as exc:
            excluded.append(dict(day=day, reason=str(exc), cohort_jobs=len(jobs)))
    if not eligible:
        raise ValueError(f"no eligible daily cases: {excluded}")
    return eligible, excluded


# MISCELLANEOUS: baselines, validation checks, and evaluation
def baseline_suite(bundle, days, topology, output):
    """Load/write same-cohort heuristic and retrospective historical metrics.

    Heuristics use identical masks/tails. Historical placement is an explicitly
    retrospective comparison, not a feasible new VC-routing policy. Cached rows
    must account for every job; run-level fingerprints protect their settings.
    """
    if output.exists():
        rows = json.loads(output.read_text())
        expected = {
            (day, policy)
            for day in days
            for policy in (
                "earliest_finish",
                "lowest_carbon",
                "round_robin",
                "historical_log",
            )
        }
        if (
            len(rows) != len(expected)
            or {(r["window"], r["policy"]) for r in rows} != expected
            or any(r["unfinished"] or r["completed"] != r["jobs"] for r in rows)
        ):
            raise ValueError("incomplete cached baseline accounting")
        return rows
    rows = []
    for day in days:
        for kind in ("earliest_finish", "lowest_carbon", "round_robin"):
            metrics = rollout(make_env(bundle, day, topology), Heuristic(kind))
            rows.append(dict(policy=kind, window=day, **metrics))
        rows.append(historical_log(bundle, day, topology))
    write_json(output, rows)
    return rows


def historical_log(bundle, day, topology):
    """Same submitted cohort, original start/end, same synthetic node factors."""
    env = make_env(bundle, day, topology)
    labels = {label: i for i, label in enumerate(topology["node_labels"])}
    boundaries = np.cumsum(topology["node_counts"])
    emissions, energy, qos = [], [], []
    for job in env.jobs:
        nodes = bundle["allocations"][job.request.job_id]
        if not set(nodes).issubset(labels):
            raise ValueError("historical nodes absent from frozen May topology")
        factor = np.mean(
            env.factors[
                np.searchsorted(boundaries, [labels[n] for n in nodes], side="right")
            ]
        )
        energy_kwh, emissions_kg = profile_cost(
            job.outcome, env.carbon, job.outcome.original_start
        )
        emissions.append(emissions_kg * factor)
        energy.append(energy_kwh)
        qos.append(
            job.outcome.runtime / (job.outcome.original_end - job.request.submit)
        )
    waits = np.asarray([j.outcome.original_start - j.request.submit for j in env.jobs])
    bounds = np.asarray(
        [
            (
                j.outcome.runtime * (1 / env.service_min_qos - 1)
                if env.service_min_qos
                else np.inf
            )
            for j in env.jobs
        ]
    )
    if env.service_max_wait is not None:
        bounds = np.minimum(bounds, env.service_max_wait)
    excess = {
        str(j.request.job_id): float(w - b)
        for j, w, b in zip(env.jobs, waits, bounds)
        if w - b > 1e-9
    }
    return dict(
        policy="historical_log",
        window=day,
        jobs=len(env.jobs),
        completed=len(env.jobs),
        unfinished=0,
        service_guard_enabled=env.service_enabled,
        service_violations=len(excess),
        service_violation_job_ids=[int(k) for k in excess],
        service_excess_wait_by_job=excess,
        service_excess_wait_seconds=sum(excess.values()),
        energy_kwh=sum(energy) + env.warm_energy,
        cohort_emissions_kg_provisional=sum(emissions),
        warm_emissions_kg_provisional=env.warm_kg,
        emissions_kg_provisional=sum(emissions) + env.warm_kg,
        paper_mean_qos=float(np.mean(qos)),
        note="Retrospective node-log comparison; original GPU IDs/constraints unavailable; synthetic VC mapping applied.",
    )


def service_gate(metrics, baseline):
    """Prevent manufactured fallback violations from passing a mean-only gate."""
    actual = metrics.get("service_excess_wait_by_job", {})
    reference = baseline.get("service_excess_wait_by_job", {})
    worsened_job_ids = [
        int(job)
        for job, excess in actual.items()
        if excess > reference.get(job, 0.0) + 1e-8
    ]
    return dict(
        passed=not worsened_job_ids,
        worsened_job_ids=sorted(worsened_job_ids),
        definition="no job has greater service-bound excess than earliest-finish on this case",
    )


def evaluate_agents(bundle, agents, days, topology, combinations, seed):
    """Return complete-case rows per agent and frozen ensemble weight combination.

    No fitting/selection occurs here. A June grid is descriptive evaluation,
    never permission to promote a June-best deployment policy.
    """
    rows = []
    for day in days:
        for index, agent in enumerate(agents):
            metrics = rollout(make_env(bundle, day, topology), Ensemble([agent], [1.0]))
            rows.append(dict(seed=seed, window=day, policy=f"agent{index}", **metrics))
        for weights in combinations:
            metrics = rollout(
                make_env(bundle, day, topology), Ensemble(agents, weights)
            )
            rows.append(
                dict(
                    seed=seed,
                    window=day,
                    policy="ensemble",
                    ensemble_weights=weights,
                    **metrics,
                )
            )
    return rows


def profile_cpu(bundle, day, topology, output):
    """Benchmark disposable networks on at most 128 real-case transitions.

    Test (threads in 1,2,4) × (batch in 64,128). No production agent/checkpoint
    is trained. This times learning updates, not end-to-end simulation.
    Return {threads, batch, update_ms} and save all candidates to output.
    """
    env = make_env(bundle, day, topology)
    transitions = []
    for _ in range(min(128, len(env.jobs))):
        state = env.observation()
        action = Heuristic("earliest_finish").act(env)
        following, reward, done, truncated, info = env.step(action)
        if truncated:
            raise ValueError("CPU profile workload lacks tail coverage")
        transitions.append(
            (state, action, reward, following, done, info["action_mask"])
        )
        if done:
            break
    rows = []
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        for batch in (64, 128):
            agent = D3QN(
                len(transitions[0][0]),
                len(topology["node_counts"]),
                D3QNConfig(
                    batch_size=batch, learning_starts=batch, replay_capacity=1024
                ),
            )
            for i in range(max(batch, len(transitions))):
                agent.remember(*transitions[i % len(transitions)])
            for _ in range(5):
                agent.learn()
            clock = time.perf_counter()
            for _ in range(30):
                agent.learn()
            rows.append(
                dict(
                    threads=threads,
                    batch=batch,
                    update_ms=(time.perf_counter() - clock) * 1000 / 30,
                )
            )
    selected = min(rows, key=lambda r: r["update_ms"])
    write_json(output, dict(results=rows, selected=selected))
    return selected


# MISCELLANEOUS: checkpoints, inference exports, and run files
def save_ensemble(path, agents, context):
    """Atomically save {protocol, agents, context}; agents include FULL replay.

    Context stores configuration/input hashes, topology, phase/day/decision
    position, environment, RNG and validation/episode history. Never insert
    immutable datasets into context: that would duplicate traces per checkpoint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            protocol=PROTOCOL,
            agents=[a.checkpoint_payload() for a in agents],
            context=context,
        ),
        temporary,
    )
    temporary.replace(path)


def load_ensemble(path, inference=False):
    """Return (agents, context) from a trusted LOCAL ensemble checkpoint.

    Training requires current protocol. Older VC protocols support historical
    inference only, not silent resume under changed rewards. Full pickle loading
    is unsafe for untrusted external files.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("protocol") != PROTOCOL and not (
        inference
        and payload.get("protocol") in ("paper-vc-v1", "paper-vc-v2", "paper-vc-v3")
    ):
        raise ValueError(
            "checkpoint protocol is incompatible with current VC training; start a distinct run"
        )
    agents = [
        InferenceAgent(p) if inference else D3QN.from_payload(p)
        for p in payload["agents"]
    ]
    return agents, payload["context"]


def export_ensemble(checkpoint, output):
    """Save {protocol, topology, agents} for inference, without replay/Adam/state.

    Each agent keeps config, states(feature count), actions(VC count) and online
    weights only. This compact export cannot resume training.
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("protocol") != PROTOCOL:
        raise ValueError("not a virtual-cluster ensemble checkpoint")
    compact = dict(
        protocol=PROTOCOL,
        topology=payload["context"]["topology"],
        agents=[
            {k: a[k] for k in ("config", "states", "actions", "online")}
            for a in payload["agents"]
        ],
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save(compact, temporary)
    temporary.replace(output)
    return compact


def json_default(value):
    """Convert NumPy scalar/array values for JSON; reject unsupported objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path, value):
    """Atomically replace JSON; reject NaN/Infinity instead of hiding bad metrics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=json_default) + "\n"
    )
    temporary.replace(path)


def source_fingerprints():
    """Return {relative_src_path: SHA256}; comments/formatting also change hashes.

    Do not modify old experiment hashes to bypass source-change resume checks.
    Behavioural-equivalence evidence does not turn changed files into old source.
    """
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "src").glob("*.py"))
    }


# MISCELLANEOUS: configuration checks and command-line entry point
def validate_config(config):
    """Validate experiment budgets, preferences, reward clocks and service gates.

    D3QNConfig handles model-specific settings. This checks the additional
    scheduling/data/ensemble contract without silently coercing JSON values.
    """
    budgets = [k for k in ("steps_per_agent", "episodes_per_phase") if k in config]
    if len(budgets) != 1:
        raise ValueError(
            "choose exactly one budget: daily episodes or individual decisions"
        )
    if (
        not config["seeds"]
        or len(set(config["seeds"])) != len(config["seeds"])
        or any(type(s) != int or s < 0 for s in config["seeds"])
    ):
        raise ValueError("distinct nonnegative training seeds required")
    for key in (
        *budgets,
        "validation_every",
        "checkpoint_every",
        "gradient_every",
        "virtual_clusters",
        "gpus_per_node",
    ):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    preferences = np.asarray(config["preferences"], float)
    weights = np.asarray(config["training_ensemble_weights"], float)
    if (
        preferences.shape != (3, 2)
        or not np.isfinite(preferences).all()
        or (preferences < 0).any()
    ):
        raise ValueError("three finite nonnegative objective preferences required")
    if (
        weights.shape != (3,)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
    ):
        raise ValueError("invalid training ensemble weights")
    weight_grid(config["ensemble_resolution"])
    kwargs = {k: config[k] for k in D3QNConfig.__dataclass_fields__ if k in config}
    D3QNConfig(**kwargs)
    if config.get("reward_mode", "paper") not in ("paper", "additive"):
        raise ValueError("invalid reward mode")
    if (
        config.get("reward_mode") == "additive"
        and config.get("reward_normalization", "none") != "none"
    ):
        raise ValueError(
            "additive reward requires fixed scaling and reward_normalization=none"
        )
    centered, shaping = config.get("reward_centering", False), config.get(
        "reward_shaping", "none"
    )
    if type(centered) is not bool or shaping not in ("none", "reservation_potential"):
        raise ValueError("invalid reward centering/shaping configuration")
    if centered or shaping != "none":
        if (
            config.get("reward_mode", "paper") != "additive"
            or config.get("discount_mode", "decision") != "decision"
        ):
            raise ValueError(
                "reward centering/shaping requires additive per-decision rewards"
            )
    from .rewards import reservation_potential

    reservation_potential(
        [0.0],
        config.get("shaping_strength", 0.1),
        config.get("shaping_time_scale_seconds", 3600.0),
    )
    if shaping != "none" and config.get("observation_mode") != "queue_pressure":
        raise ValueError("shaping requires observed queue_pressure")
    floor, maximum = config.get("service_min_qos", 0.0), config.get(
        "service_max_wait_seconds"
    )
    if (
        not np.isfinite(floor)
        or not 0 <= floor <= 1
        or (maximum is not None and (not np.isfinite(maximum) or maximum < 0))
    ):
        raise ValueError("invalid per-job service limits")
    if config.get("require_service_gate", False) and not (
        floor > 0 or maximum is not None
    ):
        raise ValueError("service gate requires an enabled per-job service bound")
    if config.get("observation_mode", "paper") not in (
        "paper",
        "queue_carbon",
        "queue_pressure",
    ):
        raise ValueError("invalid observation mode")
    if not 0 <= config.get("minimum_qos_ratio", 0.0) <= 1:
        raise ValueError("minimum QoS ratio must be in [0,1]")
    for key in ("max_failed_validations", "gate_warmup_decisions"):
        if key in config and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f"{key} must be a positive integer")


@contextmanager
def worker_lock(run_dir):
    """Hold a nonblocking OS lock: at most one worker per run directory.

    A stale lock FILE is harmless. The active flock, released when a process
    exits, establishes ownership; file existence is not evidence of a worker.
    """
    with (run_dir / "worker.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("worker already running; duplicate refused") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def main():
    """Parse explicit CLI requests, acquire the worker lock, and record failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="may-vc-v4")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if (
        not args.run_id
        or Path(args.run_id).name != args.run_id
        or args.run_id in (".", "..")
    ):
        parser.error("run ID must be a single folder name")
    run_dir = ROOT / "results" / args.run_id
    existing = run_dir / "configuration.json"
    if existing.exists():
        if not args.resume:
            parser.error("run already exists; use --resume or a new run ID")
        if json.loads(existing.read_text()).get("protocol") != PROTOCOL:
            parser.error(
                "cannot resume an admission experiment as virtual-cluster routing"
            )
    elif args.resume:
        parser.error("no VC run configuration exists to resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    # Acquire outside the failure handler: a duplicate must not overwrite the
    # live worker's status with a false failure.
    with worker_lock(run_dir):
        try:
            run(args, run_dir)
        except Exception as exc:
            write_json(
                run_dir / "status.json",
                dict(
                    status="failed",
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    pid=os.getpid(),
                ),
            )
            raise


if __name__ == "__main__":
    main()
