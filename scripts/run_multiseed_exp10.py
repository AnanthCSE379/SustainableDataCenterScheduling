"""Train and evaluate Exp10 (Action-Conditioned D3QN + W(s)) across grids and seeds.

Supports IT-NO, DE, and GB grids with exact Exp10 hyperparameters
(arch=action_conditioned, hidden=64,64, heads=64,32, batch_size=256), automatic
checkpoint resume, optional parallel seed training, June 8-day Pareto freeze, and
verified 28-day unseen July evaluation with mean +/- std summaries.

Usage:
    # Preview exact training plan without running
    python3 scripts/run_multiseed_exp10.py --plan IT-NO:1,2,3,4 DE:0 GB:0 --dry-run

    # Lean paper-grade plan (6 new models: IT-NO 5 seeds + DE/GB seed 0)
    python3 scripts/run_multiseed_exp10.py --plan IT-NO:1,2,3,4 DE:0 GB:0 --parallel 2

    # Balanced multi-seed everywhere (8 new models: 3 seeds per grid)
    python3 scripts/run_multiseed_exp10.py --plan IT-NO:1,2 DE:0,1,2 GB:0,1,2 --parallel 2

    # Full 14-model sweep (5 seeds x 3 grids)
    python3 scripts/run_multiseed_exp10.py --plan IT-NO:1,2,3,4 DE:0,1,2,3,4 GB:0,1,2,3,4 --parallel 2

    # Evaluate already-trained runs and regenerate summary table
    python3 scripts/run_multiseed_exp10.py --plan IT-NO:0,1,2,3,4 DE:0 GB:0 --eval-only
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

from scripts.eval_custom_grid import JULY_28_DAYS, _batched_eval_policies, _summarize_env
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import (
    EDRLScheduler,
    _pool_day_metrics,
    pareto_front,
    select_operating_points,
)
from src.train import OPTION_B_VAL_DAYS, make_env_factory, write_json

GRID_CARBON_FILES: dict[str, str | None] = {
    "IT-NO": None,
    "DE": "data/external/carbon_emissions_DE_5m.csv",
    "GB": "data/external/carbon_emissions_GB_5m.csv",
}

def _load_ef_ref(grid: str) -> dict:
    if grid == "IT-NO":
        return json.loads((ROOT / "results/full_july_28day_benchmark.json").read_text())["pooled"]["earliest_finish"]
    zs = json.loads((ROOT / "results/zero_shot_transfer_july_28day.json").read_text())
    return zs["targets"][grid]["pooled"]["earliest_finish"]

SUMMARY_JSON = ROOT / "results/exp10_multiseed_summary.json"
TMP_DIR = Path("/tmp/_exp10_multiseed_workers")
WS_THRESHOLD_GH = 16.0

# Exact Exp10 training settings (matches results/exp10_action_conditioned_48h/best_model.pt)
BASE_TRAIN_ARGS = [
    "--arch", "action_conditioned",
    "--hidden", "64,64",
    "--heads", "64,32",
    "--batch-size", "256",
    "--split-preset", "may15_jun10",
    "--state-mode", "paper_ci_window_effective_wait",
    "--reward-mode", "additive_energy_weighted",
    "--defer-horizons", "3600,10800,21600,43200,86400,129600,172800",
    "--max-total-defer", "172800",
    "--min-defer-runtime", "3600",
    "--epsilon-start", "0.4",
    "--epsilon-min", "0.1",
    "--epsilon-decay", "0.995",
    "--learning-rate", "1e-4",
]


def run_id_for(grid: str, seed: int) -> str:
    if grid == "IT-NO":
        return "exp10_action_conditioned_48h" if seed == 0 else f"exp10_action_conditioned_48h_seed{seed}"
    return f"exp10_action_conditioned_48h_{grid}" if seed == 0 else f"exp10_action_conditioned_48h_{grid}_seed{seed}"


def parse_plan(plan_tokens: list[str]) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    for tok in plan_tokens:
        if ":" not in tok:
            raise ValueError(f"Invalid plan token {tok!r}; expected GRID:s1,s2 (e.g. IT-NO:1,2,3,4)")
        grid, seeds_csv = tok.split(":", 1)
        grid = grid.strip().upper()
        if grid not in GRID_CARBON_FILES:
            raise ValueError(f"Unknown grid {grid!r}; expected one of {list(GRID_CARBON_FILES)}")
        for s_str in seeds_csv.split(","):
            s_str = s_str.strip()
            if s_str:
                pair = (grid, int(s_str))
                if pair not in pairs:
                    pairs.append(pair)
    return pairs


def is_training_complete(run_dir: Path, iterations: int) -> bool:
    best_pt = run_dir / "best_model.pt"
    final_pt = run_dir / "final_model.pt"
    hist_path = run_dir / "training_history.json"
    if not best_pt.exists() or not final_pt.exists() or not hist_path.exists():
        return False
    try:
        hist = json.loads(hist_path.read_text())
        return bool(hist) and int(hist[-1]["iteration"]) >= iterations
    except Exception:
        return False


def build_train_cmd(
    grid: str,
    seed: int,
    iterations: int,
    device: str,
    cpu_threads: int,
    resume: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "src.train",
        "--run-id", run_id_for(grid, seed),
        "--seed", str(seed),
        *BASE_TRAIN_ARGS,
        "--iterations", str(iterations),
        "--device", device,
    ]
    cf = GRID_CARBON_FILES[grid]
    if cf is not None:
        cmd.extend(["--carbon-file", cf])
    if resume:
        cmd.append("--resume")
    return cmd


def train_plan(
    pairs: list[tuple[str, int]],
    iterations: int,
    device: str,
    cpu_threads: int,
    parallel: int,
    dry_run: bool,
) -> None:
    pending: list[tuple[str, int, list[str], bool]] = []
    for grid, seed in pairs:
        run_dir = ROOT / "results" / run_id_for(grid, seed)
        if is_training_complete(run_dir, iterations):
            print(f"[SKIP] {grid} seed {seed} already complete ({run_dir.name})", flush=True)
            continue
        resume = (run_dir / "checkpoint.pt").exists()
        cmd = build_train_cmd(grid, seed, iterations, device, cpu_threads, resume=resume)
        pending.append((grid, seed, cmd, resume))

    if dry_run:
        print(f"\nDry-run: {len(pending)} model(s) to train (parallel={parallel}, iterations={iterations}):")
        for grid, seed, cmd, resume in pending:
            tag = "RESUME" if resume else "TRAIN "
            print(f"  [{tag}] {grid:5s} seed {seed}: {' '.join(cmd)}")
        return

    if not pending:
        print("All requested models are already trained.", flush=True)
        return

    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    max_procs = max(1, int(parallel))
    active: list[tuple[str, int, subprocess.Popen, float]] = []
    queue = list(pending)

    while queue or active:
        while queue and len(active) < max_procs:
            grid, seed, cmd, resume = queue.pop(0)
            tag = "Resuming" if resume else "Starting"
            print(f"\n[{grid} seed {seed}] {tag}: {' '.join(cmd)}", flush=True)
            p = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
            active.append((grid, seed, p, time.perf_counter()))

        time.sleep(2.0)
        still_active = []
        for grid, seed, p, t0 in active:
            rc = p.poll()
            if rc is None:
                still_active.append((grid, seed, p, t0))
                continue
            elapsed_m = (time.perf_counter() - t0) / 60.0
            run_dir = ROOT / "results" / run_id_for(grid, seed)
            if rc != 0 and not is_training_complete(run_dir, iterations):
                raise RuntimeError(f"Training failed for {grid} seed {seed} (exit code {rc})")
            print(f"[{grid} seed {seed}] Finished in {elapsed_m:.1f}m.", flush=True)
        active = still_active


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
    res = sched.evaluate_pareto(fac, resolution=0.2)
    Path(out_json).write_text(json.dumps(res) + "\n")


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
        base_env = SchedulingEnv(
            jobs=jobs,
            carbon=bundle["carbon"],
            capacity=cap,
            start=start,
            arrivals_end=start + 86400.0,
            topology=top,
            warm_jobs=warm,
            warm_bindings=wb,
            gpu_power_watts=float(cfg.get("gpu_power_watts", 600.0)),
            power_mode=str(cfg.get("power_mode", "paper")),
            state_mode=str(cfg["state_mode"]),
            reward_mode=str(cfg["reward_mode"]),
            defer_horizons=horizons,
            max_total_defer=float(cfg["max_total_defer"]),
            min_defer_runtime=float(cfg.get("min_defer_runtime") if cfg.get("min_defer_runtime") is not None else 3600.0),
            min_defer_gpu_hours=float(cfg.get("min_defer_gpu_hours") or 0.0),
            record_assignments=True,
        )
        envs = _batched_eval_policies(sched, base_env, policies)
        for pname, env in envs.items():
            row, waits, _, _ = _summarize_env(env, factors, bundle["carbon"], num_vcs, verify=True)
            per_day_out[day][pname] = row
            waits_arrays[f"{pname}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day_out)) + "\n")
    np.savez_compressed(out_npz, **waits_arrays)


def freeze_june_and_eval_july(grid: str, seed: int, workers: int) -> dict:
    run_id = run_id_for(grid, seed)
    run_dir = ROOT / "results" / run_id
    eval_path = run_dir / "july_28day_eval.json"
    if eval_path.exists():
        print(f"[{grid} seed {seed}] Loaded existing {eval_path.name}", flush=True)
        return json.loads(eval_path.read_text())

    model_pt = run_dir / "best_model.pt"
    if not model_pt.exists():
        raise FileNotFoundError(f"Missing {model_pt}; train first.")

    cf = GRID_CARBON_FILES[grid] or ""
    val_path = run_dir / "frozen_validation_best.json"
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: June 8-day Pareto freeze
    if val_path.exists():
        val_report = json.loads(val_path.read_text())
    else:
        t0 = time.perf_counter()
        val_days = list(OPTION_B_VAL_DAYS)
        out_files: dict[str, Path] = {}
        procs = []
        for day in val_days:
            out_f = TMP_DIR / f"{run_id}_june_{day}.json"
            if out_f.exists():
                out_f.unlink()
            out_files[day] = out_f
            p = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-june", str(model_pt), day, str(out_f), cf],
                cwd=str(ROOT),
            )
            procs.append((day, p))
        for day, p in procs:
            if p.wait() != 0:
                raise RuntimeError(f"June worker failed for {run_id} day {day}")
        per_day = {d: json.loads(out_files[d].read_text()) for d in val_days}
        n_sol = len(per_day[val_days[0]]["all_solutions"])
        pooled_all = []
        for idx in range(n_sol):
            sample = per_day[val_days[0]]["all_solutions"][idx]
            pooled = _pool_day_metrics([per_day[d]["all_solutions"][idx] for d in val_days])
            pooled_all.append(dict(policy=sample["policy"], ensemble_weights=list(sample["ensemble_weights"]), **pooled))
        front = pareto_front(pooled_all)
        sel = select_operating_points(front)
        selected_weights = {k: list(v["ensemble_weights"]) for k, v in sel.items()}
        val_report = dict(days=val_days, selected_weights=selected_weights, selected_summary=sel)
        write_json(val_path, val_report)
        print(f"  [{grid} seed {seed}] June freeze done in {time.perf_counter() - t0:.1f}s.", flush=True)

    w_q = val_report["selected_weights"]["edrl_qos_focused"]
    w_c = val_report["selected_weights"]["edrl_carbon_focused"]
    policies = [
        ("static_equal", "static", [1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3], 0.0),
        ("ws_pure_gh16", "step_gh", [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], WS_THRESHOLD_GH),
        ("ws_frozen_gh16", "step_gh", w_q, w_c, WS_THRESHOLD_GH),
        ("static_carbon", "static", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0),
    ]

    # Step 2: 28-day unseen July evaluation (verify=True)
    t0 = time.perf_counter()
    spec_path = TMP_DIR / f"{run_id}_july_spec.json"
    spec_path.write_text(json.dumps(dict(model_path=str(model_pt), carbon_file=cf, policies=policies)))
    n_chunks = max(1, min(workers, len(JULY_28_DAYS)))
    chunks = [JULY_28_DAYS[i::n_chunks] for i in range(n_chunks)]
    procs = []
    chunk_files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"{run_id}_july_c{idx}.json"
        on = TMP_DIR / f"{run_id}_july_c{idx}.npz"
        for p in (oj, on):
            if p.exists():
                p.unlink()
        proc = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-july", str(spec_path), ",".join(ch), str(oj), str(on)],
            cwd=str(ROOT),
        )
        procs.append((idx, proc))
        chunk_files.append((oj, on))
    for idx, proc in procs:
        if proc.wait() != 0:
            raise RuntimeError(f"July worker chunk {idx} failed for {run_id}")

    per_day_july: dict[str, dict] = {d: {} for d in JULY_28_DAYS}
    pnames = [p[0] for p in policies]
    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in pnames}
    for oj, on in chunk_files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, entries in data["per_day"].items():
            for key, row in entries.items():
                per_day_july[day][key] = row
                waits_by_key[key].append(npz[f"{key}__{day}"])

    ef_ref = _load_ef_ref(grid)
    pooled_july: dict[str, dict] = {}
    for pname in pnames:
        rows = [per_day_july[d][pname] for d in JULY_28_DAYS]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_p = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[pname])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = (co2_tot * 1000.0 / max(e_tot, 1e-9)) / max(avg_cf, 1e-9)
        vs_f = 100.0 * (co2_tot - ef_ref["cohort_carbon_kg"]) / ef_ref["cohort_carbon_kg"]
        sp_cf = 100.0 * (avg_cf - ef_ref["avg_cf"]) / ef_ref["avg_cf"]
        tm_ci = 100.0 * (avg_ci - ef_ref["avg_ci"]) / ef_ref["avg_ci"]
        pooled_july[pname] = dict(
            jobs=n_tot,
            cohort_carbon_kg=float(co2_tot),
            vs_fifo_pct=float(vs_f),
            sp_cf_pct=float(sp_cf),
            tm_ci_pct=float(tm_ci),
            mean_qos_pooled=float(qos_p),
            mean_wait_seconds=float(w_all.mean()),
            p95_wait_seconds=float(np.percentile(w_all, 95)),
            p99_wait_seconds=float(np.percentile(w_all, 99)),
            total_defers=int(sum(r["total_defers"] for r in rows)),
            short_defers=int(sum(r["short_defers"] for r in rows)),
        )

    out = dict(grid=grid, seed=seed, run_id=run_id, june_frozen_weights=val_report["selected_weights"], pooled=pooled_july)
    write_json(eval_path, out)
    r_ws = pooled_july["ws_pure_gh16"]
    print(
        f"  [{grid} seed {seed}] July 28d verified in {time.perf_counter() - t0:.1f}s | "
        f"ws_pure_gh16: {r_ws['vs_fifo_pct']:+.2f}% (spCF {r_ws['sp_cf_pct']:+.2f}%, tmCI {r_ws['tm_ci_pct']:+.2f}%), "
        f"QoS={r_ws['mean_qos_pooled']:.4f}, P95={r_ws['p95_wait_seconds']/3600:.2f}h",
        flush=True,
    )
    return out


def summarize(all_evals: dict[str, list[dict]]) -> None:
    summary: dict[str, dict] = {}
    for grid, evals in all_evals.items():
        if not evals:
            continue
        print(f"\nEXP10 AC-D3QN + W(s) MULTI-SEED SUMMARY ({grid}, n={len(evals)} seeds)")
        summary[grid] = {}
        for pname in ("static_equal", "ws_pure_gh16", "ws_frozen_gh16", "static_carbon"):
            vs = np.array([e["pooled"][pname]["vs_fifo_pct"] for e in evals])
            sp = np.array([e["pooled"][pname]["sp_cf_pct"] for e in evals])
            tm = np.array([e["pooled"][pname]["tm_ci_pct"] for e in evals])
            qo = np.array([e["pooled"][pname]["mean_qos_pooled"] for e in evals])
            p95 = np.array([e["pooled"][pname]["p95_wait_seconds"] / 3600.0 for e in evals])
            summary[grid][pname] = dict(
                n_seeds=len(evals),
                seeds=[e["seed"] for e in evals],
                vs_fifo_mean=float(vs.mean()),
                vs_fifo_std=float(vs.std(ddof=1)) if len(vs) > 1 else 0.0,
                sp_cf_mean=float(sp.mean()),
                tm_ci_mean=float(tm.mean()),
                qos_mean=float(qo.mean()),
                qos_std=float(qo.std(ddof=1)) if len(qo) > 1 else 0.0,
                p95_h_mean=float(p95.mean()),
            )
            s = summary[grid][pname]
            print(
                f"  {pname:16s} | vs FIFO {s['vs_fifo_mean']:+6.2f}% +/- {s['vs_fifo_std']:.2f}% | "
                f"spCF {s['sp_cf_mean']:+5.2f}% | tmCI {s['tm_ci_mean']:+5.2f}% | "
                f"QoS {s['qos_mean']:.4f} +/- {s['qos_std']:.4f} | P95 {s['p95_h_mean']:.2f}h"
            )
    write_json(SUMMARY_JSON, summary)
    print(f"\nSaved multi-seed summary to {SUMMARY_JSON}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", nargs="+", default=["IT-NO:0,1,2,3,4", "DE:0", "GB:0"])
    parser.add_argument("--iterations", type=int, default=700)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--worker-june", nargs=4, metavar=("MODEL", "DAY", "OUT", "CARBON"))
    parser.add_argument("--worker-july", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()

    if args.worker_june:
        _worker_june_day(*args.worker_june)
        return
    if args.worker_july:
        _worker_july_chunk(*args.worker_july)
        return

    pairs = parse_plan(args.plan)
    if not args.eval_only:
        train_plan(pairs, args.iterations, args.device, args.cpu_threads, args.parallel, args.dry_run)
    if args.dry_run:
        return

    by_grid: dict[str, list[dict]] = {}
    for grid, seed in pairs:
        res = freeze_june_and_eval_july(grid, seed, workers=args.workers)
        by_grid.setdefault(grid, []).append(res)
    summarize(by_grid)


if __name__ == "__main__":
    main()
