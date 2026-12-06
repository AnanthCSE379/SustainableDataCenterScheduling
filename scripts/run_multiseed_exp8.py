"""Train and evaluate Model 12 + W(s) across multiple random seeds.

Invokes train.py sequentially for each requested seed using the exact Model 12
settings (exp8_effective_wait_48h, fixed topology_seed=0), freezes each seed's
own operating points strictly on the 8 June validation days, evaluates static
and W(s) policies across all 28 unseen July days, and prints a mean +/- std
reproducibility table including the original seed 0 run.

Usage:
    python3 scripts/run_multiseed_exp8.py --dry-run
    python3 scripts/run_multiseed_exp8.py --seeds 1,2,3,4
    python3 scripts/run_multiseed_exp8.py --seeds 1,2,3,4 --eval-only
    python3 scripts/run_multiseed_exp8.py --summary-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import (
    EDRLScheduler,
    _pool_day_metrics,
    pareto_front,
    plot_pareto_evolution,
    select_operating_points,
)
from src.train import OPTION_B_VAL_DAYS, make_env_factory, write_json

REF_VAL_JSON = ROOT / "results/exp6_effective_energy_may15_1500/frozen_validation.json"
REF_MODEL_PT = ROOT / "results/exp6_effective_energy_may15_1500/best_model.pt"
BENCH_JSON = ROOT / "results/full_july_28day_benchmark.json"
SUMMARY_JSON = ROOT / "results/exp8_multiseed_summary.json"
TMP_DIR = Path("/tmp/_exp8_multiseed_workers")

# Fixed Model 12 training settings (only --seed and --run-id vary across seeds)
BASE_TRAIN_ARGS = [
    "--split-preset", "may15_jun10",
    "--state-mode", "paper_ci_window_effective_wait",
    "--reward-mode", "additive_energy_weighted",
    "--defer-horizons", "3600,10800,21600,43200,86400,129600,172800",
    "--max-total-defer", "172800",
    "--min-defer-runtime", "300",
    "--epsilon-start", "0.4",
    "--epsilon-min", "0.02",
    "--epsilon-decay", "0.9955",
    "--learning-rate", "1e-4",
    "--lr-schedule", "cosine",
    "--lr-min", "1e-5",
]

WS_THRESHOLD_GH = 16.0


def run_id_for_seed(seed: int) -> str:
    return "exp8_effective_wait_48h" if seed == 0 else f"exp8_effective_wait_48h_seed{seed}"


def bench_prefix_for_seed(seed: int) -> str:
    return "e8_wait_final" if seed == 0 else f"e8_s{seed}"


def build_train_cmd(seed: int, iterations: int, device: str, resume: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-B",
        str(ROOT / "train.py"),
        "--run-id", run_id_for_seed(seed),
        "--seed", str(seed),
        *BASE_TRAIN_ARGS,
        "--iterations", str(iterations),
        "--device", device,
    ]
    if resume:
        cmd.append("--resume")
    return cmd


def is_training_complete(run_dir: Path, iterations: int) -> bool:
    """Return True when final_model.pt and training_history.json reached `iterations`."""
    final_pt = run_dir / "final_model.pt"
    hist_path = run_dir / "training_history.json"
    if not final_pt.exists() or not hist_path.exists():
        return False
    try:
        hist = json.loads(hist_path.read_text())
        return bool(hist) and int(hist[-1]["iteration"]) >= iterations
    except Exception:
        return False


def train_seed(seed: int, iterations: int, device: str) -> None:
    run_dir = ROOT / "results" / run_id_for_seed(seed)
    if is_training_complete(run_dir, iterations):
        print(f"[Seed {seed}] Training already complete ({run_dir / 'final_model.pt'}), skipping.", flush=True)
        return

    resume = (run_dir / "checkpoint.pt").exists()
    cmd = build_train_cmd(seed, iterations, device, resume=resume)
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")

    mode_str = "Resuming" if resume else "Starting"
    print(f"\n[Seed {seed}] {mode_str} training: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    elapsed_m = (time.perf_counter() - t0) / 60.0

    # Continue with subprocess eval if post-training mp.Pool fails after all iterations finish
    if proc.returncode != 0:
        if is_training_complete(run_dir, iterations):
            print(
                f"[Seed {seed}] Training finished all {iterations} iterations in {elapsed_m:.1f}m "
                f"(post-eval exited with code {proc.returncode}; continuing with subprocess eval).",
                flush=True,
            )
            return
        raise RuntimeError(f"Training failed for seed {seed} with exit code {proc.returncode}")
    print(f"[Seed {seed}] Training finished cleanly in {elapsed_m:.1f}m.", flush=True)


def _worker_june_day(model_path: str, day: str, out_json: str) -> None:
    torch.set_num_threads(1)
    sched = EDRLScheduler.load(Path(model_path), device="cpu")
    cfg = sched.metadata.get("config", {})
    top = sched.topology
    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )
    fac = make_env_factory(bundle, day, top, cfg)
    res = sched.evaluate_pareto(fac, resolution=0.1)
    Path(out_json).write_text(json.dumps(res) + "\n")


def freeze_june_validation(seed: int, workers: int) -> dict:
    """Sweep the 66-weight simplex on June validation days for seed's final_model.pt."""
    run_dir = ROOT / "results" / run_id_for_seed(seed)
    val_path = run_dir / "frozen_validation_final.json"
    if val_path.exists():
        print(f"[Seed {seed}] Loaded existing {val_path.name}", flush=True)
        return json.loads(val_path.read_text())

    model_pt = run_dir / "final_model.pt"
    ref_top = torch.load(REF_MODEL_PT, map_location="cpu", weights_only=False)["topology"]
    cur_top = torch.load(model_pt, map_location="cpu", weights_only=False)["topology"]
    if ref_top != cur_top:
        raise ValueError(f"Topology mismatch for seed {seed}")
    ref_val = json.loads(REF_VAL_JSON.read_text())

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    val_days = list(OPTION_B_VAL_DAYS)
    t0 = time.perf_counter()
    print(f"\n[Seed {seed}] Running June 8-day validation sweep for final_model.pt...", flush=True)

    out_files: dict[str, Path] = {}
    queue = list(val_days)
    active: list[tuple[str, subprocess.Popen]] = []
    max_procs = max(1, min(workers, len(val_days)))

    while queue or active:
        while queue and len(active) < max_procs:
            day = queue.pop(0)
            out_f = TMP_DIR / f"seed{seed}_june_{day}.json"
            if out_f.exists():
                out_f.unlink()
            out_files[day] = out_f
            p = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-june", str(model_pt), day, str(out_f)],
                cwd=str(ROOT),
            )
            active.append((day, p))
        day, p = active.pop(0)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"June worker failed for seed {seed} day {day} (code {rc})")
        print(f"  [Seed {seed}] June day {day} done [{time.perf_counter() - t0:.1f}s]", flush=True)

    per_day_pareto = {d: json.loads(out_files[d].read_text()) for d in val_days}
    sched = EDRLScheduler.load(model_pt, device="cpu")
    n_sol = len(per_day_pareto[val_days[0]]["all_solutions"])
    pooled_all = []
    for idx in range(n_sol):
        sample = per_day_pareto[val_days[0]]["all_solutions"][idx]
        pooled = _pool_day_metrics([per_day_pareto[d]["all_solutions"][idx] for d in val_days])
        pooled_all.append(
            dict(
                policy=sample["policy"],
                ensemble_weights=list(sample["ensemble_weights"]),
                **pooled,
            )
        )
    pooled_front = pareto_front(pooled_all)
    selection = select_operating_points(pooled_front)
    selected_weights = {name: list(row["ensemble_weights"]) for name, row in selection.items()}
    selected_weights["edrl_equal"] = [1.0 / len(sched.agents)] * len(sched.agents)

    val_report = dict(
        mode="validation_selection",
        days=val_days,
        pooled_baselines=ref_val["pooled_baselines"],
        pooled_pareto_front=pooled_front,
        selected_weights=selected_weights,
        selected_summary=selection,
        per_day_baselines=ref_val["per_day_baselines"],
    )
    write_json(val_path, val_report)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    plot_pareto_evolution(
        {f"Seed {seed} Final Model": pooled_front},
        run_dir / "pareto_front_val_final.png",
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
        title=f"June Validation Pareto Front (Model 12 Seed {seed})",
    )

    # Mark status.json complete after validation finishes
    hist = json.loads((run_dir / "training_history.json").read_text())
    val_hist = json.loads((run_dir / "validation_history.json").read_text())
    best_vs = max(r["val_score"] for r in val_hist)
    last = hist[-1]
    write_json(
        run_dir / "status.json",
        dict(
            protocol="edrl-paper-v1",
            status="complete",
            device="cpu",
            iteration=int(last["iteration"]),
            max_iterations=int(last["iteration"]),
            total_steps=int(last["total_steps"]),
            epsilon=float(last["epsilon"]),
            learning_rate=float(last["learning_rate"]),
            last_carbon_kg=float(last["cohort_carbon_kg"]),
            last_qos=float(last["mean_qos"]),
            best_val_score=float(best_vs),
            pid=os.getpid(),
        ),
    )

    ef_val = val_report["pooled_baselines"]["earliest_finish"]["cohort_carbon_kg"]
    print(f"  [Seed {seed}] Frozen June weights:", flush=True)
    for k in ("edrl_qos_focused", "edrl_balanced", "edrl_carbon_focused"):
        r = selection[k]
        print(
            f"    {k:22s} w={[round(x, 2) for x in r['ensemble_weights']]} | "
            f"{r['cohort_carbon_kg']:.1f}kg ({(r['cohort_carbon_kg']/ef_val - 1)*100:+.2f}%) | QoS={r['mean_qos']:.4f}",
            flush=True,
        )
    return val_report


def _batched_eval_seed_policies(
    sched: EDRLScheduler,
    base_env: SchedulingEnv,
    policy_specs: list[tuple[str, str, list[float], list[float], float]],
):
    """Evaluate static and W(s) policies in lockstep on one day."""
    k_pol = len(policy_specs)
    envs = [base_env.clone_empty(record_assignments=True) for _ in range(k_pol)]
    jobs = envs[0].jobs
    n_jobs = len(jobs)
    state_dim = envs[0].state_dim
    n_agents = len(sched.agents)

    use_running = [a.q_stats.count >= 2 and a.q_stats.std > 1e-8 for a in sched.agents]
    q_means = np.array([a.q_stats.mean for a in sched.agents], dtype=np.float64)
    q_stds = np.array([max(a.q_stats.std, 1e-6) for a in sched.agents], dtype=np.float64)
    obs_buf = np.empty((k_pol, state_dim), dtype=np.float32)
    w_mat = np.empty((k_pol, n_agents), dtype=np.float64)

    parsed = []
    for name, mode, wlo_l, whi_l, thr in policy_specs:
        wlo = np.array(wlo_l, dtype=np.float64)
        wlo = wlo / wlo.sum()
        whi = np.array(whi_l, dtype=np.float64)
        whi = whi / whi.sum()
        parsed.append((name, mode, wlo, whi, thr))

    with torch.no_grad():
        for j_idx in range(n_jobs):
            job = jobs[j_idx]
            gh = float(job.gpus) * (float(job.runtime) / 3600.0)
            mask = envs[0].mask()
            for k, (env, (_, mode, wlo, whi, thr)) in enumerate(zip(envs, parsed)):
                obs_buf[k] = env.observation()
                if mode == "static":
                    w_mat[k] = whi
                elif mode == "step_gh":
                    w_mat[k] = whi if gh >= thr else wlo
                else:
                    raise ValueError(f"Unknown policy mode: {mode}")

            x = torch.from_numpy(obs_buf).to(sched.device)
            x_exp = x.unsqueeze(0).expand(n_agents, k_pol, state_dim)
            raw_q = sched._batched_net(x_exp).cpu().numpy().astype(np.float64)

            z_q = np.empty_like(raw_q)
            for n in range(n_agents):
                if use_running[n]:
                    z_q[n] = (raw_q[n] - q_means[n]) / q_stds[n]
                else:
                    norms = np.linalg.norm(raw_q[n][:, mask], axis=1, keepdims=True)
                    z_q[n] = np.where(norms > 1e-8, raw_q[n] / np.maximum(norms, 1e-8), 0.0)

            scores = np.einsum("kn,nkj->kj", w_mat, z_q)
            scores[:, ~mask] = -np.inf
            actions = scores.argmax(axis=1)
            for k, env in enumerate(envs):
                env.step(int(actions[k]))

    return {spec[0]: env for spec, env in zip(policy_specs, envs)}


def _worker_july_chunk(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(1)
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    sched = EDRLScheduler.load(Path(sp["model_path"]), device="cpu")
    cfg = sched.metadata.get("config", {})
    top = sched.topology
    horizons = tuple(float(h) for h in cfg["defer_horizons"])
    factors = top["carbon_multipliers"]
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])
    prefix = sp["prefix"]
    policies = [tuple(p) for p in sp["policies"]]

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )

    per_day_out: dict[str, dict] = {d: {} for d in days}
    waits_arrays: dict[str, np.ndarray] = {}
    short_def: dict[str, int] = {}
    long_def: dict[str, int] = {}

    for day in days:
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
        base_env = SchedulingEnv(
            jobs=jobs,
            carbon=bundle["carbon"],
            capacity=cap,
            start=start,
            arrivals_end=start + 86400.0,
            topology=top,
            warm_jobs=warm,
            warm_bindings=wb,
            gpu_power_watts=600.0,
            power_mode="paper",
            state_mode=str(cfg["state_mode"]),
            reward_mode=str(cfg["reward_mode"]),
            defer_horizons=horizons,
            max_total_defer=float(cfg["max_total_defer"]),
            min_defer_runtime=float(cfg["min_defer_runtime"]),
            record_assignments=True,
        )
        envs = _batched_eval_seed_policies(sched, base_env, policies)
        for pname, env in envs.items():
            key = f"{prefix}:{pname}"
            m = env.metrics(verify=True)
            recs = env.schedule_records()
            waits = np.array([r["wait_seconds"] for r in recs], dtype=np.float64)
            tot_e = sum(r["energy_kwh"] for r in recs)
            avg_cf = sum(r["energy_kwh"] * factors[r["vc_id"]] for r in recs) / max(tot_e, 1e-9)
            avg_ci = (m["cohort_carbon_kg"] * 1000.0 / max(tot_e, 1e-9)) / max(avg_cf, 1e-9)

            ci_clean = ci_dirt = 0
            ci_sum = 0.0
            s_def = l_def = 0
            for r in recs:
                if env.defer_counts.get(r["job_id"], 0) > 0:
                    if r["runtime_seconds"] < 1800.0:
                        s_def += 1
                    else:
                        l_def += 1
                    c0 = float(bundle["carbon"].integrate_hours(r["submit_utc"], r["submit_utc"] + r["runtime_seconds"]))
                    c1 = float(bundle["carbon"].integrate_hours(r["start_min_utc"], r["start_min_utc"] + r["runtime_seconds"]))
                    ci_sum += (c1 - c0) / max(c0, 1e-9)
                    if c1 < c0:
                        ci_clean += 1
                    elif c1 > c0:
                        ci_dirt += 1

            short_def[key] = short_def.get(key, 0) + s_def
            long_def[key] = long_def.get(key, 0) + l_def
            waits_arrays[f"{key}__{day}"] = waits

            per_day_out[day][key] = dict(
                jobs=m["jobs"],
                cohort_carbon_kg=m["cohort_carbon_kg"],
                cohort_energy_kwh=m["cohort_energy_kwh"],
                mean_qos=m["mean_qos"],
                mean_wait_seconds=m["mean_wait_seconds"],
                p95_wait_seconds=float(np.percentile(waits, 95)),
                p99_wait_seconds=float(np.percentile(waits, 99)),
                max_wait_seconds=float(waits.max()),
                avg_cf=float(avg_cf),
                avg_ci=float(avg_ci),
                total_defers=int(m.get("total_defer_actions", 0)),
                short_defers=int(s_def),
                long_defers=int(l_def),
                defer_cleaner=ci_clean,
                defer_dirtier=ci_dirt,
                defer_dci_sum=float(ci_sum),
                horizon_counts=[int(x) for x in env.action_counts[num_vcs:]],
            )

    Path(out_json).write_text(
        json.dumps(dict(per_day=per_day_out, short_def=short_def, long_def=long_def)) + "\n"
    )
    np.savez_compressed(out_npz, **waits_arrays)


def eval_july_seed(seed: int, val_report: dict, bench: dict, workers: int) -> None:
    """Run verified 28-day unseen July evaluation for one seed and merge into `bench`."""
    prefix = bench_prefix_for_seed(seed)
    ws_key = f"{prefix}:ws_qos_step_gh16_ce"
    if ws_key in bench["pooled"] and f"{prefix}:edrl_balanced" in bench["pooled"]:
        print(f"[Seed {seed}] Already evaluated on 28-day July in benchmark JSON, skipping.", flush=True)
        return

    sel_w = val_report["selected_weights"]
    w_qos = sel_w["edrl_qos_focused"]
    w_bal = sel_w["edrl_balanced"]
    w_ce = sel_w["edrl_carbon_focused"]
    policies = [
        ("edrl_qos_focused", "static", w_qos, w_qos, 0.0),
        ("edrl_balanced", "static", w_bal, w_bal, 0.0),
        ("edrl_carbon_focused", "static", w_ce, w_ce, 0.0),
        ("ws_qos_step_gh16_ce", "step_gh", w_qos, w_ce, WS_THRESHOLD_GH),
    ]

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = ROOT / "results" / run_id_for_seed(seed)
    spec_file = TMP_DIR / f"seed{seed}_july_spec.json"
    spec_file.write_text(
        json.dumps(
            dict(
                model_path=str(run_dir / "final_model.pt"),
                prefix=prefix,
                policies=[list(p) for p in policies],
            ),
            indent=2,
        )
        + "\n"
    )

    days = list(bench["days"])
    n_workers = max(1, min(workers, len(days)))
    chunks = [days[i::n_workers] for i in range(n_workers)]
    t0 = time.perf_counter()
    print(f"\n[Seed {seed}] Evaluating 4 frozen policies across {len(days)} unseen July days ({n_workers} workers)...", flush=True)

    procs = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"seed{seed}_july_{idx}.json"
        oz = TMP_DIR / f"seed{seed}_july_{idx}.npz"
        for f in (oj, oz):
            if f.exists():
                f.unlink()
        p = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-july", str(spec_file), ",".join(ch), str(oj), str(oz)],
            cwd=str(ROOT),
        )
        procs.append((idx, ch, oj, oz, p))

    all_keys = [f"{prefix}:{p[0]}" for p in policies]
    pooled_waits: dict[str, list[np.ndarray]] = {k: [] for k in all_keys}
    tot_short = {k: 0 for k in all_keys}
    tot_long = {k: 0 for k in all_keys}

    for idx, ch, oj, oz, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"July worker {idx} failed for seed {seed} (code {rc})")
        data = json.loads(oj.read_text())
        z = np.load(oz)
        for day, day_map in data["per_day"].items():
            for k, row in day_map.items():
                bench["per_day"][day][k] = row
                pooled_waits[k].append(z[f"{k}__{day}"])
        for k in all_keys:
            tot_short[k] += int(data["short_def"].get(k, 0))
            tot_long[k] += int(data["long_def"].get(k, 0))
        print(f"  [Seed {seed}] July chunk {idx + 1}/{n_workers} verified [{time.perf_counter() - t0:.1f}s]", flush=True)

    meta_by_name = {
        "edrl_qos_focused": dict(weights=w_qos),
        "edrl_balanced": dict(weights=w_bal),
        "edrl_carbon_focused": dict(weights=w_ce),
        "ws_qos_step_gh16_ce": dict(
            ws_rule=dict(
                model="final_model.pt",
                mode="step_gh",
                w_lo=w_qos,
                w_hi=w_ce,
                threshold=WS_THRESHOLD_GH,
            )
        ),
    }

    for pname, _, _, _, _ in policies:
        k = f"{prefix}:{pname}"
        rows = [bench["per_day"][d][k] for d in days]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        qos_day_avg = float(np.mean([r["mean_qos"] for r in rows]))
        w_all = np.concatenate(pooled_waits[k])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = sum(r["avg_ci"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        t_def = sum(r["total_defers"] for r in rows)
        d_cl = sum(r["defer_cleaner"] for r in rows)
        d_di = sum(r["defer_dirtier"] for r in rows)
        d_sum = sum(r["defer_dci_sum"] for r in rows)
        h_sum = np.sum([np.array(r["horizon_counts"], dtype=np.int64) for r in rows], axis=0)
        bench["pooled"][k] = dict(
            **meta_by_name[pname],
            jobs=n_tot,
            cohort_carbon_kg=co2_tot,
            cohort_energy_kwh=e_tot,
            mean_qos_pooled=qos_pooled,
            mean_qos_day_avg=qos_day_avg,
            mean_wait_seconds=float(w_all.mean()),
            p95_wait_seconds=float(np.percentile(w_all, 95)),
            p99_wait_seconds=float(np.percentile(w_all, 99)),
            max_wait_seconds=float(w_all.max()),
            avg_cf=float(avg_cf),
            avg_ci=float(avg_ci),
            total_defers=int(t_def),
            short_defers=int(tot_short[k]),
            long_defers=int(tot_long[k]),
            defer_cleaner=int(d_cl),
            defer_dirtier=int(d_di),
            defer_precision_pct=100.0 * d_cl / max(d_cl + d_di, 1),
            defer_mean_dci_pct=100.0 * d_sum / max(t_def, 1),
            horizon_counts=[int(x) for x in h_sum.tolist()],
        )

    BENCH_JSON.write_text(json.dumps(bench, indent=2) + "\n")
    print(f"[Seed {seed}] Merged July results into {BENCH_JSON}.", flush=True)


def print_and_save_summary(all_seeds: list[int], bench: dict) -> None:
    pooled = bench["pooled"]
    ef = pooled["earliest_finish"]
    ef_kg, ef_cf, ef_ci = ef["cohort_carbon_kg"], ef["avg_cf"], ef["avg_ci"]
    eb_kg = pooled["easy_backfill"]["cohort_carbon_kg"]
    sjf_kg = pooled["sjf"]["cohort_carbon_kg"]

    summary: dict[str, dict] = {}
    for policy_tag, title in [
        ("ws_qos_step_gh16_ce", "Model 12 + W(s) (gh16: qos -> ce)"),
        ("edrl_balanced", "Model 12 static balanced"),
        ("edrl_carbon_focused", "Model 12 static carbon"),
        ("edrl_qos_focused", "Model 12 static qos"),
    ]:
        rows = []
        print(f"\nMulti-Seed Summary: {title}")
        hdr = (
            f"{'Seed':10s} | {'CO2 (kg)':>9s} | {'vs FIFO':>7s} | {'vs EASY':>7s} | {'vs SJF':>7s} | "
            f"{'spCF%':>6s} | {'tmCI%':>6s} | {'QoS':>6s} | {'MeanW':>7s} | {'P95':>5s} | {'P99':>5s} | {'Defers(<30m)':>12s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for s in all_seeds:
            k = f"{bench_prefix_for_seed(s)}:{policy_tag}"
            if k not in pooled:
                print(f"{'seed ' + str(s):10s} | (not evaluated yet)")
                continue
            r = pooled[k]
            co2 = float(r["cohort_carbon_kg"])
            d_ef = (co2 / ef_kg - 1.0) * 100.0
            d_eb = (co2 / eb_kg - 1.0) * 100.0
            d_sjf = (co2 / sjf_kg - 1.0) * 100.0
            sp = (r["avg_cf"] / ef_cf - 1.0) * 100.0
            tm = (r["avg_ci"] / ef_ci - 1.0) * 100.0
            qos = float(r["mean_qos_pooled"])
            mw = float(r["mean_wait_seconds"])
            p95 = float(r["p95_wait_seconds"]) / 3600.0
            p99 = float(r["p99_wait_seconds"]) / 3600.0
            df = f"{r.get('total_defers', 0)}({r.get('short_defers', 0)})"
            print(
                f"{'seed ' + str(s):10s} | {co2:9.1f} | {d_ef:+6.2f}% | {d_eb:+6.2f}% | {d_sjf:+6.2f}% | "
                f"{sp:+5.2f}% | {tm:+5.2f}% | {qos:6.4f} | {mw:6.0f}s | {p95:4.1f}h | {p99:4.1f}h | {df:>12s}"
            )
            rows.append(
                dict(
                    seed=s,
                    co2_kg=co2,
                    vs_fifo_pct=d_ef,
                    vs_easy_pct=d_eb,
                    vs_sjf_pct=d_sjf,
                    sp_cf_pct=sp,
                    tm_ci_pct=tm,
                    qos=qos,
                    mean_wait_s=mw,
                    p95_h=p95,
                    p99_h=p99,
                    total_defers=int(r.get("total_defers", 0)),
                    short_defers=int(r.get("short_defers", 0)),
                )
            )
        if len(rows) >= 2:
            def _ms(field: str) -> tuple[float, float]:
                arr = np.array([x[field] for x in rows], dtype=np.float64)
                return float(arr.mean()), float(arr.std(ddof=1))

            m_co2, s_co2 = _ms("co2_kg")
            m_ef, s_ef = _ms("vs_fifo_pct")
            m_eb, s_eb = _ms("vs_easy_pct")
            m_sjf, s_sjf = _ms("vs_sjf_pct")
            m_sp, s_sp = _ms("sp_cf_pct")
            m_tm, s_tm = _ms("tm_ci_pct")
            m_q, s_q = _ms("qos")
            m_mw, s_mw = _ms("mean_wait_s")
            m_p95, s_p95 = _ms("p95_h")
            m_p99, s_p99 = _ms("p99_h")
            print("-" * len(hdr))
            print(
                f"{'MEAN':10s} | {m_co2:9.1f} | {m_ef:+6.2f}% | {m_eb:+6.2f}% | {m_sjf:+6.2f}% | "
                f"{m_sp:+5.2f}% | {m_tm:+5.2f}% | {m_q:6.4f} | {m_mw:6.0f}s | {m_p95:4.1f}h | {m_p99:4.1f}h |"
            )
            print(
                f"{'STD':10s} | {s_co2:9.1f} | {s_ef:6.2f}% | {s_eb:6.2f}% | {s_sjf:6.2f}% | "
                f"{s_sp:5.2f}% | {s_tm:5.2f}% | {s_q:6.4f} | {s_mw:6.0f}s | {s_p95:4.1f}h | {s_p99:4.1f}h |"
            )
            summary[policy_tag] = dict(
                n_seeds=len(rows),
                per_seed=rows,
                mean=dict(
                    co2_kg=m_co2,
                    vs_fifo_pct=m_ef,
                    vs_easy_pct=m_eb,
                    vs_sjf_pct=m_sjf,
                    sp_cf_pct=m_sp,
                    tm_ci_pct=m_tm,
                    qos=m_q,
                    mean_wait_s=m_mw,
                    p95_h=m_p95,
                    p99_h=m_p99,
                ),
                std=dict(
                    co2_kg=s_co2,
                    vs_fifo_pct=s_ef,
                    vs_easy_pct=s_eb,
                    vs_sjf_pct=s_sjf,
                    sp_cf_pct=s_sp,
                    tm_ci_pct=s_tm,
                    qos=s_q,
                    mean_wait_s=s_mw,
                    p95_h=s_p95,
                    p99_h=s_p99,
                ),
            )
        else:
            summary[policy_tag] = dict(n_seeds=len(rows), per_seed=rows)

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved multi-seed summary to {SUMMARY_JSON}")


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker-june":
        _worker_june_day(sys.argv[2], sys.argv[3], sys.argv[4])
        return
    if len(sys.argv) == 6 and sys.argv[1] == "--worker-july":
        _worker_july_chunk(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="1,2,3,4", help="Comma-separated extra seeds to run (default: 1,2,3,4)")
    parser.add_argument("--iterations", type=int, default=700, help="Training iterations per seed (default: 700)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "mps", "cuda"], help="Training device (default: cpu)")
    parser.add_argument("--workers", type=int, default=7, help="Parallel workers for June validation and July eval (default: 7)")
    parser.add_argument("--train-only", action="store_true", help="Only train models without running June/July evaluation")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only run June freeze + 28-day July eval")
    parser.add_argument("--summary-only", action="store_true", help="Only print the multi-seed summary from saved benchmark JSON")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact commands for each seed and exit")
    args = parser.parse_args()

    extra_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    all_seeds = sorted({0, *extra_seeds})

    if args.dry_run:
        print(f"Planned Model 12 + W(s) multi-seed run (extra seeds={extra_seeds}, summary seeds={all_seeds}):")
        for s in extra_seeds:
            run_dir = ROOT / "results" / run_id_for_seed(s)
            done = is_training_complete(run_dir, args.iterations)
            resume = (run_dir / "checkpoint.pt").exists() and not done
            cmd = build_train_cmd(s, args.iterations, args.device, resume=resume)
            status = "complete (skip)" if done else ("resume" if resume else "fresh")
            print(f"  [Seed {s} | {status}] {' '.join(cmd)}")
        return

    bench = json.loads(BENCH_JSON.read_text())
    if args.summary_only:
        print_and_save_summary(all_seeds, bench)
        return

    t_all = time.perf_counter()
    for s in extra_seeds:
        if not args.eval_only:
            train_seed(s, args.iterations, args.device)
        if not args.train_only:
            val_report = freeze_june_validation(s, workers=args.workers)
            eval_july_seed(s, val_report, bench, workers=args.workers)

    if not args.train_only:
        print_and_save_summary(all_seeds, bench)
    print(f"\nMulti-seed pipeline finished in {(time.perf_counter() - t_all) / 60.0:.1f} minutes.")


if __name__ == "__main__":
    main()
