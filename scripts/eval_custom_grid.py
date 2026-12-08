"""Freeze June weights and evaluate a custom-grid Model 12 run on 28 unseen July days.

Reads the carbon CSV path stored inside `results/<run-id>/final_model.pt`,
freezes static endpoints on the 8 June validation days, evaluates baselines plus
static and W(s) policies across all 28 unseen July days (`2021-07-02`..`2021-07-29`),
and saves the full report to `results/<run-id>/july_28day_eval.json`.

Usage:
    python3 scripts/eval_custom_grid.py --run-id exp8_effective_wait_48h_DE
    python3 scripts/eval_custom_grid.py --run-id exp8_effective_wait_48h_GB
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
    Heuristic,
    _pool_day_metrics,
    pareto_front,
    plot_pareto_evolution,
    rollout,
    run_queue_baseline,
    select_operating_points,
)
from src.train import OPTION_B_VAL_DAYS, make_env_factory, write_json

JULY_28_DAYS = [f"2021-07-{d:02d}" for d in range(2, 30)]
BASELINES = ["earliest_finish", "easy_backfill", "sjf", "cleanest_idle", "lowest_carbon", "round_robin"]
WS_THRESHOLD_GH = 16.0
TMP_DIR = Path("/tmp/_custom_grid_eval_workers")


def _batched_eval_policies(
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


def _worker_june_day(model_path: str, day: str, out_json: str, carbon_file: str) -> None:
    torch.set_num_threads(1)
    sched = EDRLScheduler.load(Path(model_path), device="cpu")
    cfg = sched.metadata.get("config", {})
    top = sched.topology
    cf = carbon_file or cfg.get("carbon_file")
    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=cf,
    )
    fac = make_env_factory(bundle, day, top, cfg)
    res = sched.evaluate_pareto(fac, resolution=0.1)
    Path(out_json).write_text(json.dumps(res) + "\n")


def _summarize_env(
    env: SchedulingEnv,
    factors: list[float],
    carbon,
    num_vcs: int,
    verify: bool = True,
) -> tuple[dict, np.ndarray, int, int]:
    m = env.metrics(verify=verify)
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
            c0 = float(carbon.integrate_hours(r["submit_utc"], r["submit_utc"] + r["runtime_seconds"]))
            c1 = float(carbon.integrate_hours(r["start_min_utc"], r["start_min_utc"] + r["runtime_seconds"]))
            ci_sum += (c1 - c0) / max(c0, 1e-9)
            if c1 < c0:
                ci_clean += 1
            elif c1 > c0:
                ci_dirt += 1

    row = dict(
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
        horizon_counts=[int(x) for x in env.action_counts[num_vcs:]] if len(env.action_counts) > num_vcs else [],
    )
    return row, waits, s_def, l_def


def _worker_july_chunk(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(1)
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    sched = EDRLScheduler.load(Path(sp["model_path"]), device="cpu")
    cfg = sched.metadata.get("config", {})
    top = sched.topology
    horizons = tuple(float(h) for h in cfg["defer_horizons"])
    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])
    policies = [tuple(p) for p in sp["policies"]]
    cf = sp.get("carbon_file") or cfg.get("carbon_file")

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=cf,
    )

    per_day_out: dict[str, dict] = {d: {} for d in days}
    waits_arrays: dict[str, np.ndarray] = {}

    for day in days:
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}

        # Baselines use standard paper state (no deferrals)
        base_h_env = SchedulingEnv(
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
            state_mode="paper",
            reward_mode="paper",
            defer_horizons=(),
            max_total_defer=0.0,
            record_assignments=True,
        )
        for bname in BASELINES:
            env_b = base_h_env.clone_empty(record_assignments=True)
            if bname in ("sjf", "easy_backfill"):
                run_queue_baseline(env_b, bname)
            else:
                rollout(env_b, Heuristic(bname))
            row, waits, _, _ = _summarize_env(
                env_b,
                factors,
                bundle["carbon"],
                num_vcs,
                verify=(bname not in ("sjf", "easy_backfill")),
            )
            per_day_out[day][bname] = row
            waits_arrays[f"{bname}__{day}"] = waits

        # Model policies (static + W(s))
        base_m_env = SchedulingEnv(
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
            min_defer_gpu_hours=float(cfg.get("min_defer_gpu_hours", 0.0)),
            vc_backfill=bool(cfg.get("vc_backfill", False)),
            record_assignments=True,
        )
        envs = _batched_eval_policies(sched, base_m_env, policies)
        for pname, env_p in envs.items():
            row, waits, _, _ = _summarize_env(env_p, factors, bundle["carbon"], num_vcs, verify=True)
            per_day_out[day][pname] = row
            waits_arrays[f"{pname}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day_out)) + "\n")
    np.savez_compressed(out_npz, **waits_arrays)


def freeze_june_validation(run_dir: Path, carbon_file: str | None, workers: int) -> dict:
    val_path = run_dir / "frozen_validation_final.json"
    if val_path.exists():
        print(f"Loaded existing {val_path.name}", flush=True)
        return json.loads(val_path.read_text())

    model_pt = run_dir / "final_model.pt"
    best_val_path = run_dir / "frozen_validation.json"
    best_val = json.loads(best_val_path.read_text()) if best_val_path.exists() else {}

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    val_days = list(OPTION_B_VAL_DAYS)
    t0 = time.perf_counter()
    print(f"Running June 8-day validation sweep for {model_pt.name}...", flush=True)

    out_files: dict[str, Path] = {}
    queue = list(val_days)
    active: list[tuple[str, subprocess.Popen]] = []
    max_procs = max(1, min(workers, len(val_days)))

    while queue or active:
        while queue and len(active) < max_procs:
            day = queue.pop(0)
            out_f = TMP_DIR / f"{run_dir.name}_june_{day}.json"
            if out_f.exists():
                out_f.unlink()
            out_files[day] = out_f
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker-june",
                    str(model_pt),
                    day,
                    str(out_f),
                    carbon_file or "",
                ],
                cwd=str(ROOT),
            )
            active.append((day, p))
        done_idx = None
        while done_idx is None:
            for i, (day, p) in enumerate(active):
                if p.poll() is not None:
                    done_idx = i
                    break
            if done_idx is None:
                time.sleep(0.5)
        day, p = active.pop(done_idx)
        rc = p.returncode
        if rc != 0:
            raise RuntimeError(f"June worker failed for day {day} (code {rc})")
        print(f"  June day {day} done [{time.perf_counter() - t0:.1f}s]", flush=True)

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
        carbon_file=carbon_file,
        days=val_days,
        pooled_baselines=best_val.get("pooled_baselines", {}),
        pooled_pareto_front=pooled_front,
        selected_weights=selected_weights,
        selected_summary=selection,
        per_day_baselines=best_val.get("per_day_baselines", {}),
    )
    write_json(val_path, val_report)
    if val_report["pooled_baselines"]:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
        plot_pareto_evolution(
            {f"{run_dir.name} Final Model": pooled_front},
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
            title=f"June Validation Pareto Front ({run_dir.name})",
        )
    return val_report


def evaluate_july(run_dir: Path, val_report: dict, carbon_file: str | None, workers: int) -> dict:
    out_path = run_dir / "july_28day_eval.json"
    model_pt = run_dir / "final_model.pt"
    sw = val_report["selected_weights"]
    w_qos = sw["edrl_qos_focused"]
    w_bal = sw["edrl_balanced"]
    w_ce = sw["edrl_carbon_focused"]

    policy_specs = [
        ("edrl_qos_focused", "static", w_qos, w_qos, 0.0),
        ("edrl_balanced", "static", w_bal, w_bal, 0.0),
        ("edrl_carbon_focused", "static", w_ce, w_ce, 0.0),
        ("ws_qos_step_gh16_ce", "step_gh", w_qos, w_ce, WS_THRESHOLD_GH),
    ]
    all_keys = BASELINES + [p[0] for p in policy_specs]

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = TMP_DIR / f"{run_dir.name}_july_spec.json"
    spec_path.write_text(
        json.dumps(
            dict(
                model_path=str(model_pt),
                carbon_file=carbon_file,
                policies=policy_specs,
            )
        )
    )

    n_chunks = max(1, min(workers, len(JULY_28_DAYS)))
    chunks = [JULY_28_DAYS[i::n_chunks] for i in range(n_chunks)]
    print(f"Evaluating {len(all_keys)} policies across 28 unseen July days ({n_chunks} workers)...", flush=True)
    t0 = time.perf_counter()

    procs = []
    chunk_files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"{run_dir.name}_july_c{idx}.json"
        on = TMP_DIR / f"{run_dir.name}_july_c{idx}.npz"
        for p in (oj, on):
            if p.exists():
                p.unlink()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker-july",
                str(spec_path),
                ",".join(ch),
                str(oj),
                str(on),
            ],
            cwd=str(ROOT),
        )
        procs.append((idx, proc))
        chunk_files.append((oj, on))

    for idx, proc in procs:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"July worker chunk {idx} failed with code {rc}")
    print(f"All 28 July days finished in {time.perf_counter() - t0:.1f}s.", flush=True)

    per_day: dict[str, dict] = {d: {} for d in JULY_28_DAYS}
    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in all_keys}
    for oj, on in chunk_files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, entries in data["per_day"].items():
            for key, row in entries.items():
                per_day[day][key] = row
                waits_by_key[key].append(npz[f"{key}__{day}"])

    pooled: dict[str, dict] = {}
    for key in all_keys:
        rows = [per_day[d][key] for d in JULY_28_DAYS]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        qos_day_avg = float(np.mean([r["mean_qos"] for r in rows]))
        w_all = np.concatenate(waits_by_key[key])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = sum(r["avg_ci"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        tot_def = sum(r["total_defers"] for r in rows)
        s_def = sum(r["short_defers"] for r in rows)
        l_def = sum(r["long_defers"] for r in rows)
        clean_tot = sum(r["defer_cleaner"] for r in rows)
        dirt_tot = sum(r["defer_dirtier"] for r in rows)
        dci_sum = sum(r["defer_dci_sum"] for r in rows)
        pooled[key] = dict(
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
            total_defers=int(tot_def),
            short_defers=int(s_def),
            long_defers=int(l_def),
            defer_cleaner=int(clean_tot),
            defer_dirtier=int(dirt_tot),
            defer_precision=float(clean_tot / max(clean_tot + dirt_tot, 1)),
            defer_mean_dci_pct=float(100.0 * dci_sum / max(tot_def, 1)),
        )

    result = dict(
        run_id=run_dir.name,
        carbon_file=carbon_file,
        selected_weights=sw,
        days=JULY_28_DAYS,
        pooled=pooled,
        per_day=per_day,
    )
    write_json(out_path, result)
    print(f"Saved 28-day unseen July evaluation to {out_path}", flush=True)
    return result


def print_summary(result: dict) -> None:
    pooled = result["pooled"]
    ef = pooled["earliest_finish"]
    easy = pooled["easy_backfill"]
    sjf = pooled["sjf"]

    print(f"\n28-Day Unseen July Results: {result['run_id']} ({result['carbon_file']})")
    hdr = (
        f"{'Policy':22s} | {'CO2 (kg)':>10s} | {'vs FIFO':>7s} | {'vs EASY':>7s} | {'vs SJF':>7s} | "
        f"{'spCF%':>6s} | {'tmCI%':>6s} | {'QoS':>6s} | {'MeanW':>7s} | {'P95':>6s} | {'P99':>6s} | {'Defers(<30m)':>12s}"
    )
    print(hdr)
    print("-" * len(hdr))
    order = BASELINES + ["edrl_qos_focused", "edrl_balanced", "edrl_carbon_focused", "ws_qos_step_gh16_ce"]
    for key in order:
        r = pooled[key]
        vs_f = 100.0 * (r["cohort_carbon_kg"] - ef["cohort_carbon_kg"]) / ef["cohort_carbon_kg"]
        vs_e = 100.0 * (r["cohort_carbon_kg"] - easy["cohort_carbon_kg"]) / easy["cohort_carbon_kg"]
        vs_s = 100.0 * (r["cohort_carbon_kg"] - sjf["cohort_carbon_kg"]) / sjf["cohort_carbon_kg"]
        sp = 100.0 * (r["avg_cf"] - ef["avg_cf"]) / ef["avg_cf"]
        tm = 100.0 * (r["avg_ci"] - ef["avg_ci"]) / ef["avg_ci"]
        dstr = f"{r['total_defers']}({r['short_defers']})" if r["total_defers"] > 0 else "-"
        print(
            f"{key:22s} | {r['cohort_carbon_kg']:10.1f} | {vs_f:+6.2f}% | {vs_e:+6.2f}% | {vs_s:+6.2f}% | "
            f"{sp:+5.2f}% | {tm:+5.2f}% | {r['mean_qos_pooled']:6.4f} | {r['mean_wait_seconds']:6.0f}s | "
            f"{r['p95_wait_seconds']/3600:5.1f}h | {r['p99_wait_seconds']/3600:5.1f}h | {dstr:>12s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Run folder name under results/")
    parser.add_argument("--carbon-file", default=None, help="Optional override for carbon CSV path")
    parser.add_argument("--workers", type=int, default=6, help="Parallel subprocess workers (default: 6)")
    parser.add_argument("--worker-june", nargs=4, metavar=("MODEL", "DAY", "OUT_JSON", "CARBON"))
    parser.add_argument("--worker-july", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()

    if args.worker_june:
        _worker_june_day(*args.worker_june)
        return
    if args.worker_july:
        _worker_july_chunk(*args.worker_july)
        return
    if not args.run_id:
        raise SystemExit("--run-id is required")

    run_dir = ROOT / "results" / args.run_id
    model_pt = run_dir / "final_model.pt"
    if not model_pt.exists():
        raise SystemExit(f"Model not found: {model_pt}")

    ckpt = torch.load(model_pt, map_location="cpu", weights_only=False)
    carbon_file = (
        args.carbon_file
        or ckpt.get("config", {}).get("carbon_file")
        or ckpt.get("metadata", {}).get("config", {}).get("carbon_file")
    )
    val_report = freeze_june_validation(run_dir, carbon_file, workers=args.workers)
    result = evaluate_july(run_dir, val_report, carbon_file, workers=args.workers)
    print_summary(result)


if __name__ == "__main__":
    main()
