"""Training loop, checkpointing, and CLI for the 3-agent D3QN scheduler."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch

from .data import case_jobs, load_dataset, timestamp
from .environment import PROTOCOL, SchedulingEnv, virtual_topology
from .evaluate import (
    EDRLScheduler,
    Heuristic,
    evaluate_split,
    export_schedule_csv,
    historical_log_baseline,
    plot_convergence,
    plot_pareto_evolution,
    plot_schedule_comparison,
    rollout,
)
from .model import (
    BatchedD3QNEnsemble,
    D3QNConfig,
    InferenceAgent,
    SharedReplayBuffer,
    resolve_device,
)

ROOT = Path(__file__).resolve().parents[1]

# Chronological split presets (June 11-15 skipped due to cluster maintenance; July stays held out)
OPTION_B_TRAIN_DAYS = [f"2021-05-{d:02d}" for d in range(2, 32)] + [
    f"2021-06-{d:02d}" for d in range(1, 11)
]
MAY15_JUN10_TRAIN_DAYS = [f"2021-05-{d:02d}" for d in range(15, 32)] + [
    f"2021-06-{d:02d}" for d in range(1, 11)
]
OPTION_B_VAL_DAYS = [
    "2021-06-17",
    "2021-06-18",
    "2021-06-19",
    "2021-06-22",
    "2021-06-23",
    "2021-06-24",
    "2021-06-25",
    "2021-06-29",
]


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_default) + "\n")
    tmp.replace(path)


@contextmanager
def worker_lock(run_dir: Path):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "worker.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another training worker is already running in {run_dir}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def save_checkpoint(
    path: str | Path,
    ensemble: BatchedD3QNEnsemble,
    buffer: SharedReplayBuffer,
    topology: dict,
    config: dict,
    context: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            protocol=PROTOCOL,
            topology=topology,
            config=config,
            ensemble=ensemble.checkpoint_payload(),
            replay=buffer.state_dict(),
            context=context,
        ),
        tmp,
    )
    tmp.replace(path)


def export_inference_model(
    path: str | Path,
    ensemble: BatchedD3QNEnsemble,
    topology: dict,
    config: dict,
    extra: dict | None = None,
) -> None:
    """Save compact CPU-portable inference model (online weights + Q-stats + topology)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = dict(
        protocol=PROTOCOL,
        topology=topology,
        config=config,
        agents=ensemble.inference_payloads(),
    )
    if extra:
        payload.update(extra)
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("protocol") != PROTOCOL:
        raise ValueError(
            f"incompatible checkpoint protocol {payload.get('protocol')!r}; expected {PROTOCOL!r}"
        )
    ensemble = BatchedD3QNEnsemble.from_checkpoint(payload["ensemble"], device=device)
    rep = payload["replay"]
    buffer = SharedReplayBuffer(rep["capacity"], rep["state_dim"], rep["action_dim"])
    buffer.load_state_dict(rep)
    return ensemble, buffer, payload["topology"], payload["config"], payload["context"]


def make_topology(bundle: dict, days: list[str], config: dict) -> dict:
    """Build a VC topology large enough for the biggest job across `days`."""
    gpus_per_node = int(config.get("gpus_per_node", 4))
    largest_gpus = 1
    for day in days:
        arrivals, _ = case_jobs(bundle, day)
        if arrivals:
            largest_gpus = max(largest_gpus, max(j.gpus for j in arrivals))
    return virtual_topology(
        capacity_nodes=bundle["capacity"],
        largest_job_gpus=largest_gpus,
        count=int(config.get("virtual_clusters", 8)),
        seed=int(config.get("topology_seed", 0)),
        gpus_per_node=gpus_per_node,
        node_labels=bundle["node_labels"],
    )


def make_env_factory(bundle: dict, day: str, topology: dict, config: dict):
    """Pre-slice (jobs, warm) once so repeated Pareto rollouts avoid rescanning 650k+ jobs."""
    jobs, warm = case_jobs(bundle, day)
    if not jobs:
        raise ValueError(f"no arriving jobs found on {day}")
    start = timestamp(day)
    warm_bindings = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
    capacity = sum(topology["node_counts"])
    gpu_power_watts = float(config.get("gpu_power_watts", 600.0))
    power_mode = str(config.get("power_mode", "paper"))
    state_mode = str(config.get("state_mode", "paper"))
    reward_mode = str(config.get("reward_mode", "paper"))
    defer_horizons = tuple(float(h) for h in config.get("defer_horizons", ()))
    max_total_defer = float(config.get("max_total_defer", 21600.0))
    min_defer_runtime = float(config.get("min_defer_runtime", 3600.0))
    min_defer_gpu_hours = float(config.get("min_defer_gpu_hours", 0.0))
    vc_backfill = bool(config.get("vc_backfill", False))
    pue = bundle.get("pue") if config.get("use_pue", False) else None
    carbon = bundle["carbon"]

    def _factory() -> SchedulingEnv:
        return SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=capacity,
            start=start,
            arrivals_end=start + 86400.0,
            topology=topology,
            warm_jobs=warm,
            warm_bindings=warm_bindings,
            gpu_power_watts=gpu_power_watts,
            power_mode=power_mode,
            state_mode=state_mode,
            reward_mode=reward_mode,
            defer_horizons=defer_horizons,
            max_total_defer=max_total_defer,
            min_defer_runtime=min_defer_runtime,
            min_defer_gpu_hours=min_defer_gpu_hours,
            pue=pue,
            vc_backfill=vc_backfill,
        )

    return _factory


def make_env(bundle: dict, day: str, topology: dict, config: dict) -> SchedulingEnv:
    return make_env_factory(bundle, day, topology, config)()


def validate_config(config: dict) -> None:
    if config.get("protocol") != PROTOCOL:
        raise ValueError(f"config protocol must be {PROTOCOL!r}")
    if config.get("mode", "case_study") not in ("case_study", "multiday"):
        raise ValueError("mode must be 'case_study' or 'multiday'")
    if int(config.get("iterations", 0)) < 1:
        raise ValueError("iterations must be >= 1")
    prefs = np.asarray(config["preferences"], dtype=float)
    if prefs.ndim != 2 or prefs.shape[1] != 2 or (prefs < 0).any():
        raise ValueError("preferences must be a list of nonnegative [lambda_CE, lambda_QoS] pairs")
    w = np.asarray(config["training_ensemble_weights"], dtype=float)
    if w.shape != (len(prefs),) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("training_ensemble_weights must match preference count and sum > 0")
    lr_schedule = str(config.get("lr_schedule", "constant"))
    lr_min = float(config["lr_min"]) if config.get("lr_min") is not None else None
    lr_total_ep = (
        int(config["lr_total_episodes"])
        if config.get("lr_total_episodes") is not None
        else (int(config["iterations"]) if lr_schedule != "constant" else None)
    )
    D3QNConfig(
        gamma=float(config["gamma"]),
        learning_rate=float(config["learning_rate"]),
        lr_schedule=lr_schedule,
        lr_min=lr_min,
        lr_total_episodes=lr_total_ep,
        tau=float(config["tau"]),
        batch_size=int(config["batch_size"]),
        learning_starts=int(config["learning_starts"]),
        replay_capacity=int(config["replay_capacity"]),
        epsilon_start=float(config["epsilon_start"]),
        epsilon_min=float(config["epsilon_min"]),
        epsilon_decay=float(config["epsilon_decay"]),
        hidden=tuple(config["hidden"]),
        heads=tuple(config["heads"]),
        max_grad_norm=config.get("max_grad_norm", 10.0),
        loss_type=str(config.get("loss_type", "mse")),
        huber_delta=float(config.get("huber_delta", 1.0)),
        layer_norm=bool(config.get("layer_norm", False)),
        reward_mode=str(config.get("reward_mode", "paper")),
    )


def train_edrl(
    env_factories: dict[str, callable],
    train_days: list[str],
    eval_day: str,
    topology: dict,
    config: dict,
    run_dir: Path,
    resume: bool = False,
    recorder=None,
    verbose: bool = True,
    val_days: list[str] | None = None,
) -> dict:
    """Train the 3-agent D3QN ensemble across episodes and save checkpoints."""
    validate_config(config)
    torch.set_num_threads(int(config.get("cpu_threads", 1)))

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    final_model_path = run_dir / "final_model.pt"
    best_model_path = run_dir / "best_model.pt"

    sample_env = env_factories[train_days[0]]()
    state_dim = sample_env.state_dim
    action_dim = sample_env.action_dim
    input_scale = sample_env.observation_scale()

    preferences = [tuple(float(x) for x in p) for p in config["preferences"]]
    train_weights = [float(x) for x in config["training_ensemble_weights"]]
    max_iterations = int(config["iterations"])
    update_every = int(config.get("update_every", 4))
    checkpoint_every = int(config.get("checkpoint_every", 100))
    val_every = int(config.get("val_every", 100))
    snapshot_iters = (
        set()
        if config.get("mode") == "multiday"
        else set(int(i) for i in config.get("pareto_snapshot_iterations", []))
    )
    ensemble_resolution = float(config.get("ensemble_resolution", 0.1))
    base_seed = int(config.get("seed", 0))
    val_days_list = list(val_days or [])

    device, device_note = resolve_device(
        config.get("device", "auto"),
        num_agents=len(preferences),
        state_dim=state_dim,
        action_dim=action_dim,
        hidden=tuple(config["hidden"]),
        heads=tuple(config["heads"]),
        batch_size=int(config["batch_size"]),
    )
    lr_schedule = str(config.get("lr_schedule", "constant"))
    lr_min = float(config["lr_min"]) if config.get("lr_min") is not None else None
    lr_total_ep = (
        int(config["lr_total_episodes"])
        if config.get("lr_total_episodes") is not None
        else (max_iterations if lr_schedule != "constant" else None)
    )
    if verbose:
        lr_desc = (
            f"{config['learning_rate']}->{lr_min if lr_min is not None else 0.1 * float(config['learning_rate']):g} ({lr_schedule})"
            if lr_schedule != "constant"
            else f"{config['learning_rate']}"
        )
        print(
            f"Device: {device_note} | state_dim={state_dim} ({config.get('state_mode', 'paper')}) | "
            f"reward_mode={config.get('reward_mode', 'paper')} | action_dim={action_dim} | "
            f"batch_size={config['batch_size']} | replay={config['replay_capacity']} | "
            f"loss={config.get('loss_type', 'mse')} | layer_norm={bool(config.get('layer_norm', False))} | "
            f"lr={lr_desc} | eps={config['epsilon_start']}->{config['epsilon_min']} (*{config['epsilon_decay']}) | "
            f"tau={config['tau']}",
            flush=True,
        )

    if resume and checkpoint_path.exists():
        ensemble, buffer, topology, _, context = load_checkpoint(checkpoint_path, device=device)
        start_iter = int(context["iteration"]) + 1
        total_steps = int(context["total_steps"])
        history = list(context["history"])
        val_history = list(context.get("val_history", []))
        best_val_score = float(context.get("best_val_score", -float("inf")))
        pareto_snapshots = dict(context["pareto_snapshots"])
        action_rng = np.random.default_rng()
        action_rng.bit_generator.state = context["action_rng"]
    else:
        ensemble = BatchedD3QNEnsemble(
            state_dim=state_dim,
            action_dim=action_dim,
            preferences=preferences,
            config=D3QNConfig(
                gamma=float(config["gamma"]),
                learning_rate=float(config["learning_rate"]),
                lr_schedule=lr_schedule,
                lr_min=lr_min,
                lr_total_episodes=lr_total_ep,
                tau=float(config["tau"]),
                batch_size=int(config["batch_size"]),
                learning_starts=int(config["learning_starts"]),
                replay_capacity=int(config["replay_capacity"]),
                epsilon_start=float(config["epsilon_start"]),
                epsilon_min=float(config["epsilon_min"]),
                epsilon_decay=float(config["epsilon_decay"]),
                hidden=tuple(config["hidden"]),
                heads=tuple(config["heads"]),
                max_grad_norm=config.get("max_grad_norm", 10.0),
                loss_type=str(config.get("loss_type", "mse")),
                huber_delta=float(config.get("huber_delta", 1.0)),
                layer_norm=bool(config.get("layer_norm", False)),
                reward_mode=str(config.get("reward_mode", "paper")),
                input_scale=input_scale,
                arch=str(config.get("arch", "flat")),
                vc_factors=tuple(float(x) for x in topology["carbon_multipliers"])
                if str(config.get("arch", "flat")) == "action_conditioned"
                else None,
                vc_capacities=tuple(
                    int(n) * int(topology["gpus_per_node"]) for n in topology["node_counts"]
                )
                if str(config.get("arch", "flat")) == "action_conditioned"
                else None,
                defer_horizons=tuple(float(h) for h in config.get("defer_horizons", ()))
                if str(config.get("arch", "flat")) == "action_conditioned"
                else None,
                seed=base_seed,
            ),
            device=device,
        )
        buffer = SharedReplayBuffer(
            capacity=int(config["replay_capacity"]),
            state_dim=state_dim,
            action_dim=action_dim,
        )
        start_iter = 1
        total_steps = 0
        history = []
        val_history = []
        best_val_score = -float("inf")
        pareto_snapshots = {}
        action_rng = np.random.default_rng(base_seed)
        write_json(run_dir / "configuration.json", config)
        write_json(run_dir / "topology.json", topology)

    # Prebuild validation envs & precompute earliest_finish reference carbon once
    val_envs = {d: env_factories[d]() for d in val_days_list}
    val_ref_ce = None
    if val_days_list:
        val_ef = [rollout(val_envs[d], Heuristic("earliest_finish")) for d in val_days_list]
        val_ref_ce = sum(m["cohort_carbon_kg"] for m in val_ef)

    train_envs = {}
    for day in train_days:
        e = env_factories[day]()
        if recorder is None and hasattr(e, "record_assignments"):
            e.record_assignments = False
        train_envs[day] = e
    day_queue: list[str] = []
    ef_reference: dict[str, float] = {}
    t0 = time.perf_counter()

    for iteration in range(start_iter, max_iterations + 1):
        if len(train_days) == 1:
            day = train_days[0]
        else:
            # Shuffled epoch sampling ensures every May training day is visited evenly
            if not day_queue:
                day_queue = list(train_days)
                action_rng.shuffle(day_queue)
            day = day_queue.pop()
        env = train_envs[day]
        state = env.reset()
        eps = ensemble.epsilon
        cur_lr = ensemble.current_lr
        ep_losses = [[] for _ in range(ensemble.num_agents)]

        identity = None
        snapshot_fn = None
        if recorder is not None:
            from .inspection import decision_snapshot

            snapshot_fn = decision_snapshot
            identity = recorder.begin_episode(
                env, "train", base_seed, iteration, day, total_steps
            )

        while True:
            mask = env.mask()
            before = snapshot_fn(env, state, mask) if snapshot_fn is not None else None

            explore = bool(action_rng.random() < eps)
            q_details = {} if (recorder is not None and not explore) else None
            if explore:
                action = int(action_rng.choice(np.flatnonzero(mask)))
            else:
                action = ensemble.select_action(
                    state, train_weights, mask, diagnostics=q_details
                )

            next_state, vec_reward, done, _, info = env.step(action)
            total_steps += 1
            ensemble.steps += 1

            per_agent_p = ensemble.observe_reward(vec_reward)

            buffer.append(
                state=state,
                action=action,
                vector_reward=vec_reward,
                next_state=next_state,
                terminated=done,
                next_mask=info["action_mask"],
            )

            if recorder is not None:
                recorder.record_action(
                    identity,
                    env,
                    before,
                    action,
                    info,
                    per_agent_p,
                    iteration=total_steps,
                    exploration=explore,
                    q_details=q_details,
                )

            if total_steps % update_every == 0 and buffer.size >= ensemble.config.learning_starts:
                losses = ensemble.learn(buffer)
                if losses is not None:
                    for idx, lv in enumerate(losses):
                        ep_losses[idx].append(lv)

            state = next_state
            if done:
                break

        ensemble.end_episode()

        ep_metrics = env.metrics()
        if recorder is not None:
            recorder.finish_episode(identity, ep_metrics)

        # Track carbon relative to the same-day Earliest-Finish baseline
        if day not in ef_reference:
            ef_reference[day] = float(
                rollout(env_factories[day](), Heuristic("earliest_finish"))["cohort_carbon_kg"]
            )
        carbon_ratio = ep_metrics["cohort_carbon_kg"] / max(ef_reference[day], 1e-9)

        mean_losses = [float(np.mean(ls)) if ls else None for ls in ep_losses]
        record = dict(
            iteration=iteration,
            day=day,
            total_steps=total_steps,
            epsilon=eps,
            learning_rate=cur_lr,
            cohort_carbon_kg=ep_metrics["cohort_carbon_kg"],
            ef_carbon_kg=ef_reference[day],
            carbon_ratio_vs_ef=carbon_ratio,
            total_carbon_kg=ep_metrics["total_carbon_kg"],
            mean_carbon_g=ep_metrics["mean_carbon_g"],
            mean_qos=ep_metrics["mean_qos"],
            mean_wait_seconds=ep_metrics["mean_wait_seconds"],
            mean_carbon_reward=ep_metrics["mean_carbon_reward"],
            mean_qos_reward=ep_metrics["mean_qos_reward"],
            action_counts=ep_metrics["action_counts"],
            mean_losses=mean_losses,
        )
        history.append(record)

        # Periodic held-out validation for best-model selection
        if val_days_list and (iteration % val_every == 0 or iteration == max_iterations):
            val_rows = []
            for d in val_days_list:
                ve = val_envs[d]
                st = ve.reset()
                while True:
                    act = ensemble.select_action(st, train_weights, ve.mask())
                    st, _, dn, _, _ = ve.step(act)
                    if dn:
                        break
                val_rows.append(ve.metrics())
            v_jobs = sum(r["jobs"] for r in val_rows)
            v_ce = float(sum(r["cohort_carbon_kg"] for r in val_rows))
            v_qos = float(sum(r["mean_qos"] * r["jobs"] for r in val_rows) / max(v_jobs, 1))
            # Higher QoS and lower carbon ratio vs Earliest-Finish is better
            v_score = v_qos - (v_ce / max(val_ref_ce, 1e-6))
            val_rec = dict(
                iteration=iteration,
                total_steps=total_steps,
                val_days=val_days_list,
                pooled_carbon_kg=v_ce,
                pooled_mean_qos=v_qos,
                ref_ef_carbon_kg=val_ref_ce,
                val_score=v_score,
            )
            val_history.append(val_rec)
            write_json(run_dir / "validation_history.json", val_history)
            if v_score > best_val_score:
                best_val_score = v_score
                export_inference_model(
                    best_model_path,
                    ensemble,
                    topology,
                    config,
                    extra=dict(
                        selected_iteration=iteration,
                        total_steps=total_steps,
                        val_summary=val_rec,
                        device=str(device),
                    ),
                )
            if verbose:
                print(
                    f"  [VAL Iter {iteration:4d}] June pooled carbon={v_ce:.2f}kg "
                    f"(EF ref={val_ref_ce:.2f}kg) | QoS={v_qos:.4f} | score={v_score:.4f}"
                    f"{' *BEST*' if v_score == best_val_score else ''}",
                    flush=True,
                )

        # Save Pareto front snapshots at milestone iterations
        if iteration in snapshot_iters:
            inf_agents = [InferenceAgent(p, device=device) for p in ensemble.inference_payloads()]
            sched = EDRLScheduler(inf_agents, topology, dict(config=config), device=device)
            snap = sched.evaluate_pareto(env_factories[eval_day], resolution=ensemble_resolution)
            pareto_snapshots[f"Iters {iteration}"] = snap["pareto_front"]

        if verbose and (iteration == 1 or iteration % max(1, max_iterations // 20) == 0 or iteration == max_iterations):
            elapsed = time.perf_counter() - t0
            print(
                f"[Iter {iteration:4d}/{max_iterations}] day={day} eps={eps:.3f} lr={cur_lr:.2e} "
                f"carbon={ep_metrics['cohort_carbon_kg']:.2f}kg "
                f"QoS={ep_metrics['mean_qos']:.4f} "
                f"actions={ep_metrics['action_counts']} ({elapsed:.1f}s)",
                flush=True,
            )

        if iteration % checkpoint_every == 0 or iteration == max_iterations:
            ctx = dict(
                iteration=iteration,
                total_steps=total_steps,
                history=history,
                val_history=val_history,
                best_val_score=best_val_score,
                pareto_snapshots=pareto_snapshots,
                action_rng=action_rng.bit_generator.state,
            )
            save_checkpoint(checkpoint_path, ensemble, buffer, topology, config, ctx)
            write_json(
                run_dir / "status.json",
                dict(
                    protocol=PROTOCOL,
                    status="complete" if iteration == max_iterations else "training",
                    device=str(device),
                    iteration=iteration,
                    max_iterations=max_iterations,
                    total_steps=total_steps,
                    epsilon=ensemble.epsilon,
                    learning_rate=ensemble.current_lr,
                    last_carbon_kg=ep_metrics["cohort_carbon_kg"],
                    last_qos=ep_metrics["mean_qos"],
                    best_val_score=(
                        best_val_score
                        if (val_days_list and np.isfinite(best_val_score))
                        else None
                    ),
                    pid=os.getpid(),
                ),
            )

    export_inference_model(
        final_model_path,
        ensemble,
        topology,
        config,
        extra=dict(
            iterations=max_iterations,
            total_steps=total_steps,
            eval_day=eval_day,
            device=str(device),
        ),
    )
    write_json(run_dir / "training_history.json", history)
    conv_label = (
        f"{train_days[0]} to {train_days[-1]}" if len(train_days) > 1 else eval_day
    )
    plot_convergence(
        history,
        run_dir / "convergence.png",
        title=f"EDRL Convergence ({conv_label})",
    )

    return dict(
        run_dir=str(run_dir),
        final_model=str(final_model_path),
        best_model=str(best_model_path) if best_model_path.exists() else str(final_model_path),
        checkpoint=str(checkpoint_path),
        device=str(device),
        history=history,
        val_history=val_history,
        pareto_snapshots=pareto_snapshots,
    )


def run_experiment(args) -> dict:
    config = json.loads((ROOT / "config.json").read_text())
    if args.preset == "paper":
        config.update(
            hidden=[128, 128, 128],
            heads=[64, 32],
            batch_size=128,
            learning_starts=500,
            replay_capacity=100000,
            gamma=0.99,
            learning_rate=0.0001,
            tau=0.01,
            loss_type="mse",
            layer_norm=False,
            update_every=4,
            cpu_threads=1,
        )
    if args.day:
        config["mode"] = "case_study"
        config["case_day"] = args.day
    if getattr(args, "split_preset", None) == "option_b":
        config["split_preset"] = "option_b"
        config["train_days"] = list(OPTION_B_TRAIN_DAYS)
        config["val_days"] = list(OPTION_B_VAL_DAYS)
    elif getattr(args, "split_preset", None) == "may15_jun10":
        config["split_preset"] = "may15_jun10"
        config["train_days"] = list(MAY15_JUN10_TRAIN_DAYS)
        config["val_days"] = list(OPTION_B_VAL_DAYS)
    if args.iterations is not None:
        config["iterations"] = int(args.iterations)
        # Auto-scale Pareto snapshots to fit custom iteration budget
        n = int(args.iterations)
        if n >= 100:
            step = max(1, n // 4)
            snaps = sorted({min(n, step * k) for k in range(1, 5)} | {n})
        else:
            snaps = sorted({max(1, n // 2), n})
        config["pareto_snapshot_iterations"] = snaps
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.update_every is not None:
        config["update_every"] = int(args.update_every)
    if args.device is not None:
        config["device"] = str(args.device)
    if args.batch_size is not None:
        config["batch_size"] = int(args.batch_size)
    if getattr(args, "loss", None) is not None:
        config["loss_type"] = str(args.loss)
    if getattr(args, "state_mode", None) is not None:
        config["state_mode"] = str(args.state_mode)
    if getattr(args, "reward_mode", None) is not None:
        config["reward_mode"] = str(args.reward_mode)
    if getattr(args, "defer_horizons", None) is not None:
        raw_h = str(args.defer_horizons).strip()
        config["defer_horizons"] = [float(x) for x in raw_h.split(",") if x.strip()] if raw_h else []
    if getattr(args, "max_total_defer", None) is not None:
        config["max_total_defer"] = float(args.max_total_defer)
    if getattr(args, "min_defer_runtime", None) is not None:
        config["min_defer_runtime"] = float(args.min_defer_runtime)
    if getattr(args, "min_defer_gpu_hours", None) is not None:
        config["min_defer_gpu_hours"] = float(args.min_defer_gpu_hours)
    if getattr(args, "learning_rate", None) is not None:
        config["learning_rate"] = float(args.learning_rate)
    if getattr(args, "lr_schedule", None) is not None:
        config["lr_schedule"] = str(args.lr_schedule)
    if getattr(args, "lr_min", None) is not None:
        config["lr_min"] = float(args.lr_min)
    if getattr(args, "epsilon_start", None) is not None:
        config["epsilon_start"] = float(args.epsilon_start)
    if getattr(args, "epsilon_min", None) is not None:
        config["epsilon_min"] = float(args.epsilon_min)
    if getattr(args, "epsilon_decay", None) is not None:
        config["epsilon_decay"] = float(args.epsilon_decay)
    if getattr(args, "carbon_file", None) is not None:
        config["carbon_file"] = str(args.carbon_file)
    if getattr(args, "vc_backfill", False):
        config["vc_backfill"] = True
    if getattr(args, "arch", None) is not None:
        config["arch"] = str(args.arch)
    if getattr(args, "hidden", None) is not None:
        config["hidden"] = [int(x) for x in str(args.hidden).split(",") if x.strip()]
    if getattr(args, "heads", None) is not None:
        config["heads"] = [int(x) for x in str(args.heads).split(",") if x.strip()]
    if args.smoke:
        config["iterations"] = min(int(config["iterations"]), 20)
        config["learning_starts"] = 64
        config["batch_size"] = 32
        config["pareto_snapshot_iterations"] = [10, config["iterations"]]
        config["checkpoint_every"] = config["iterations"]
        config["ensemble_resolution"] = 0.2

    validate_config(config)
    run_id = args.run_id or (
        f"case_{config['case_day']}" if config["mode"] == "case_study" else "multiday_edrl"
    )
    run_dir = ROOT / "results" / run_id

    with worker_lock(run_dir):
        try:
            bundle = load_dataset(
                ROOT,
                gpus_per_node=int(config.get("gpus_per_node", 4)),
                load_power_profiles=(config.get("power_mode", "paper") == "trace"),
                gpu_filter=str(config.get("gpu_filter", "requested_only")),
                completed_only=bool(config.get("completed_only", False)),
                load_pue=bool(config.get("use_pue", False)),
                carbon_file=config.get("carbon_file"),
            )
            if config["mode"] == "case_study":
                train_days = [config["case_day"]]
                val_days = []
                eval_days = [config["case_day"]]
                test_days = []
                topology = make_topology(bundle, train_days, config)
            else:
                train_days = list(config["train_days"])
                val_days = list(config.get("val_days", config.get("eval_days", [])))
                test_days = list(config.get("test_days", []))
                # Train, val, and test splits must not overlap
                if set(train_days) & set(val_days) or set(train_days) & set(test_days) or set(val_days) & set(test_days):
                    raise ValueError("train_days, val_days, and test_days must be strictly disjoint")
                eval_days = val_days
                # Size the VC topology using training days only
                topology = make_topology(bundle, train_days, config)

            # Test days are kept out of training/validation environments
            active_days = sorted(set(train_days) | set(val_days))
            env_factories = {
                day: make_env_factory(bundle, day, topology, config)
                for day in active_days
            }
            if set(env_factories) & set(test_days):
                raise RuntimeError("test_days leaked into training/validation environments")

            recorder = None
            if args.record_trace:
                from .inspection import TraceRecorder

                meta = dict(
                    run_id=run_id,
                    kind="training",
                    protocol=PROTOCOL,
                    config=config,
                    preferences=config["preferences"],
                    files=bundle["manifest"]["files"],
                )
                recorder = TraceRecorder(run_dir, meta)

            try:
                result = train_edrl(
                    env_factories=env_factories,
                    train_days=train_days,
                    eval_day=eval_days[0],
                    topology=topology,
                    config=config,
                    run_dir=run_dir,
                    resume=args.resume,
                    recorder=recorder,
                    val_days=val_days,
                )
            finally:
                if recorder is not None:
                    recorder.flush()
                    recorder.connection.close()

            # Copy final & best inference models into models/trained/<run_id>/
            model_out_dir = ROOT / "models" / "trained" / run_id
            model_out_dir.mkdir(parents=True, exist_ok=True)
            (model_out_dir / "final_model.pt").write_bytes(Path(result["final_model"]).read_bytes())
            if Path(result["best_model"]).exists() and result["best_model"] != result["final_model"]:
                (model_out_dir / "best_model.pt").write_bytes(Path(result["best_model"]).read_bytes())

            # Post-training evaluation
            selected_model_path = result["best_model"] if config["mode"] == "multiday" else result["final_model"]
            scheduler = EDRLScheduler.load(selected_model_path, device=result["device"])

            if config["mode"] == "multiday":
                print(f"\nEvaluating selected model ({Path(selected_model_path).name}) on June validation split ({len(val_days)} days)...", flush=True)
                val_report = evaluate_split(
                    scheduler,
                    bundle,
                    val_days,
                    topology,
                    config,
                    frozen_weights=None,
                    resolution=float(config.get("ensemble_resolution", 0.1)),
                )
                write_json(run_dir / "frozen_validation.json", val_report)
                plot_pareto_evolution(
                    {"June Validation Pareto Front": val_report["pooled_pareto_front"]},
                    run_dir / "pareto_front_val.png",
                    baselines={
                        "Historical Log": (
                            val_report["pooled_baselines"]["historical_log"]["cohort_carbon_kg"],
                            val_report["pooled_baselines"]["historical_log"]["mean_qos"],
                        ),
                        "Earliest-Finish": (
                            val_report["pooled_baselines"]["earliest_finish"]["cohort_carbon_kg"],
                            val_report["pooled_baselines"]["earliest_finish"]["mean_qos"],
                        ),
                        "Cleanest-Idle": (
                            val_report["pooled_baselines"]["cleanest_idle"]["cohort_carbon_kg"],
                            val_report["pooled_baselines"]["cleanest_idle"]["mean_qos"],
                        ),
                        "Lowest-Carbon": (
                            val_report["pooled_baselines"]["lowest_carbon"]["cohort_carbon_kg"],
                            val_report["pooled_baselines"]["lowest_carbon"]["mean_qos"],
                        ),
                    },
                    title=f"Pooled June Validation Pareto Front ({train_days[0]} to {train_days[-1]})",
                )
                reports = dict(validation=val_report)

                if args.eval_test and test_days:
                    print(f"\nRunning ONE-SHOT frozen evaluation on untouched July test split ({len(test_days)} days)...", flush=True)
                    test_report = evaluate_split(
                        scheduler,
                        bundle,
                        test_days,
                        topology,
                        config,
                        frozen_weights=val_report["selected_weights"],
                    )
                    write_json(run_dir / "test_report.json", test_report)
                    reports["test"] = test_report
                else:
                    print(
                        f"\nJuly test split ({len(test_days)} days) kept UNTOUCHED.\n"
                        f"When ready for final one-shot test evaluation, run:\n"
                        f"  python3 schedule.py --model {selected_model_path} --split test",
                        flush=True,
                    )
                write_json(run_dir / "evaluation_report.json", reports)
                print(f"\nMulti-day training complete ({train_days[0]}..{train_days[-1]} -> {len(val_days)}d val). Outputs in: {run_dir}")
                return reports

            # Case-study mode evaluation & paper plots
            eval_reports = {}
            for day in eval_days:
                day_dir = run_dir if len(eval_days) == 1 else run_dir / f"eval_{day}"
                day_dir.mkdir(parents=True, exist_ok=True)

                hist_metrics, hist_profile = historical_log_baseline(
                    bundle,
                    day,
                    topology,
                    gpu_power_watts=float(config.get("gpu_power_watts", 600.0)),
                    power_mode=str(config.get("power_mode", "paper")),
                )
                ef_metrics = rollout(env_factories[day](), Heuristic("earliest_finish"))
                ci_metrics = rollout(env_factories[day](), Heuristic("cleanest_idle"))
                lc_metrics = rollout(env_factories[day](), Heuristic("lowest_carbon"))
                rr_metrics = rollout(env_factories[day](), Heuristic("round_robin"))

                pareto_res = scheduler.evaluate_pareto(
                    env_factories[day],
                    resolution=float(config.get("ensemble_resolution", 0.1)),
                )
                qos_sched = scheduler.schedule_day(
                    env_factories[day](),
                    weights=tuple(pareto_res["qos_focused"]["ensemble_weights"]),
                )
                carbon_sched = scheduler.schedule_day(
                    env_factories[day](),
                    weights=tuple(pareto_res["carbon_focused"]["ensemble_weights"]),
                )
                export_schedule_csv(qos_sched["schedule"], day_dir / "schedule_qos_focused.csv")
                export_schedule_csv(carbon_sched["schedule"], day_dir / "schedule_carbon_focused.csv")

                frontiers = dict(result["pareto_snapshots"]) if day == eval_days[0] else {}
                final_key = f"Iters {config['iterations']}"
                if final_key not in frontiers:
                    frontiers[f"Final ({config['iterations']} iters)"] = pareto_res["pareto_front"]
                plot_pareto_evolution(
                    frontiers,
                    day_dir / "pareto_front.png",
                    baselines={
                        "Historical Log": (hist_metrics["cohort_carbon_kg"], hist_metrics["mean_qos"]),
                        "Earliest-Finish": (ef_metrics["cohort_carbon_kg"], ef_metrics["mean_qos"]),
                        "Cleanest-Idle": (ci_metrics["cohort_carbon_kg"], ci_metrics["mean_qos"]),
                        "Lowest-Carbon": (lc_metrics["cohort_carbon_kg"], lc_metrics["mean_qos"]),
                    },
                    title=f"Pareto Front ({day})",
                )
                plot_schedule_comparison(
                    hist_profile,
                    qos_sched["profile"],
                    carbon_sched["profile"],
                    day_dir / "schedule_comparison.png",
                    day_label=day,
                )

                eval_reports[day] = dict(
                    baselines=dict(
                        historical_log=hist_metrics,
                        earliest_finish=ef_metrics,
                        cleanest_idle=ci_metrics,
                        lowest_carbon=lc_metrics,
                        round_robin=rr_metrics,
                    ),
                    qos_focused=pareto_res["qos_focused"],
                    carbon_focused=pareto_res["carbon_focused"],
                    pareto_front=pareto_res["pareto_front"],
                )

            write_json(run_dir / "evaluation_report.json", eval_reports)
            print(f"\nTraining & post-training scheduling complete. Outputs in: {run_dir}")
            print(f"Trained model saved to: {result['final_model']}")
            return eval_reports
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None, help="Output folder name under results/")
    parser.add_argument("--day", default=None, help="Study day (UTC YYYY-MM-DD) for case-study training")
    parser.add_argument("--iterations", type=int, default=None, help="Number of training iterations (episodes)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--update-every", type=int, default=None, help="Gradient update interval T")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size per learner")
    parser.add_argument("--loss", default=None, choices=["huber", "mse"], help="TD loss function (default from config.json: huber; paper preset uses mse)")
    parser.add_argument(
        "--state-mode",
        default=None,
        choices=[
            "paper",
            "paper_ci",
            "paper_ci_forecast",
            "paper_ci_window_forecast",
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ],
        help="State mode: paper (11-dim), paper_ci (12-dim), paper_ci_forecast (12+H), paper_ci_window_forecast (12+H), paper_ci_window_forecast_occ (12+3H), paper_ci_window_effective (12+H), or paper_ci_window_effective_wait (12+H with signed per-VC wait)",
    )
    parser.add_argument(
        "--reward-mode",
        default=None,
        choices=["paper", "additive_relative", "additive_energy_weighted"],
        help="Reward mode: paper (Eq. 7/9/14 multiplicative), additive_relative (linear rel_saving + QoS), or additive_energy_weighted (rel_saving * ln(1 + GPU-h) + QoS)",
    )
    parser.add_argument("--defer-horizons", default=None, help="Comma-separated single-step DEFER horizons in seconds, e.g. '3600,10800,21600,43200,86400' (empty disables DEFER)")
    parser.add_argument("--max-total-defer", type=float, default=None, help="Maximum legal DEFER horizon in seconds (default 21600 = 6h)")
    parser.add_argument("--min-defer-runtime", type=float, default=None, help="Minimum job runtime (s) eligible for DEFER actions (default 3600 = 1h)")
    parser.add_argument("--min-defer-gpu-hours", type=float, default=None, help="Minimum job GPU-hours eligible for DEFER actions (default 0 = disabled)")
    parser.add_argument("--learning-rate", type=float, default=None, help="Initial Adam learning rate (default from config.json: 1e-4)")
    parser.add_argument("--lr-schedule", default=None, choices=["constant", "cosine"], help="Learning-rate schedule across training episodes (constant or cosine)")
    parser.add_argument("--lr-min", type=float, default=None, help="Minimum learning rate for cosine schedule (default: 0.1 * learning_rate)")
    parser.add_argument("--epsilon-start", type=float, default=None, help="Initial exploration rate epsilon (default: 0.4)")
    parser.add_argument("--epsilon-min", type=float, default=None, help="Minimum exploration rate floor (default from config.json: 0.1)")
    parser.add_argument("--epsilon-decay", type=float, default=None, help="Per-episode exponential epsilon decay multiplier (default: 0.995)")
    parser.add_argument("--preset", default="m3pro", choices=["m3pro", "paper"], help="Hyperparameter preset: m3pro (stabilized 256-wide, B=512, Huber+LayerNorm) or paper (128-wide, B=128, MSE)")
    parser.add_argument("--split-preset", default=None, choices=["may_only", "option_b", "may15_jun10"], help="Multi-day split preset: may_only (30d May), option_b (40d May2-Jun10), or may15_jun10 (27d May15-Jun10, 8d stratified Jun16-30 val)")
    parser.add_argument("--device", default=None, choices=["auto", "mps", "cpu", "cuda"], help="Compute device (default: auto benchmarks MPS vs CPU)")
    parser.add_argument("--carbon-file", default=None, help="Path to grid carbon intensity CSV (default: data/external/carbon_emissions_data_15m.csv)")
    parser.add_argument("--vc-backfill", action="store_true", help="Enable synchronized per-VC EASY-Backfill gap-packing inside each VC")
    parser.add_argument("--arch", default=None, choices=["flat", "action_conditioned"], help="Network architecture: flat (19->15 MLP) or action_conditioned (shared per-action scorer)")
    parser.add_argument("--hidden", default=None, help="Comma-separated hidden layer widths, e.g. '64,64'")
    parser.add_argument("--heads", default=None, help="Comma-separated value/advantage head widths, e.g. '64,32'")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run (20 iterations)")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.pt")
    parser.add_argument("--eval-test", action="store_true", help="After May training & June freezing, run one-shot evaluation on untouched July test_days")
    parser.add_argument("--record-trace", action="store_true", help="Record per-action SQLite trace for dashboard")
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
