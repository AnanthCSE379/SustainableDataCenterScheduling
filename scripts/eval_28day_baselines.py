"""Run 28-day unseen July queue baselines (SJF, EASY-Backfill) and save to benchmark JSON.

Usage:
    python3 scripts/eval_28day_baselines.py
    python3 scripts/eval_28day_baselines.py --all-heuristics
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import Heuristic, historical_log_baseline, rollout, run_queue_baseline

DEFAULT_BENCH = ROOT / "results/full_july_28day_benchmark.json"
DEFAULT_REF_MODEL = ROOT / "results/exp7_effective_energy_48h/best_model.pt"
JULY_28_DAYS = [f"2021-07-{d:02d}" for d in range(2, 30)]


def _summarize_day(env: SchedulingEnv, factors: list[float]) -> tuple[dict, np.ndarray]:
    m = env.metrics(verify=False)
    recs = env.schedule_records()
    waits = np.array([r["wait_seconds"] for r in recs], dtype=np.float64)
    tot_e = sum(r["energy_kwh"] for r in recs)
    avg_cf = sum(r["energy_kwh"] * factors[r["vc_id"]] for r in recs) / max(tot_e, 1e-9)
    avg_ci = (m["cohort_carbon_kg"] * 1000.0 / max(tot_e, 1e-9)) / max(avg_cf, 1e-9)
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
        total_defers=0,
    )
    return row, waits


def _pool_rows(days: list[str], per_day: dict, key: str, waits_list: list[np.ndarray]) -> dict:
    rows = [per_day[d][key] for d in days]
    n_tot = sum(r["jobs"] for r in rows)
    co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
    e_tot = sum(r["cohort_energy_kwh"] for r in rows)
    qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
    qos_day_avg = float(np.mean([r["mean_qos"] for r in rows]))
    w_all = np.concatenate(waits_list)
    avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
    avg_ci = sum(r["avg_ci"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
    return dict(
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
        total_defers=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        default=str(DEFAULT_BENCH),
        help="Path to 28-day benchmark JSON file to update",
    )
    parser.add_argument(
        "--topology-model",
        default=str(DEFAULT_REF_MODEL),
        help="Model checkpoint to read the cluster topology from",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["sjf", "easy_backfill"],
        choices=["sjf", "easy_backfill", "earliest_finish", "cleanest_idle", "lowest_carbon", "round_robin"],
        help="Which baselines to evaluate",
    )
    parser.add_argument(
        "--all-heuristics",
        action="store_true",
        help="Run all standard heuristics in addition to SJF and EASY-Backfill",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    bench_path = Path(args.benchmark)
    if bench_path.exists():
        bench = json.loads(bench_path.read_text())
        days = bench.get("days", JULY_28_DAYS)
    else:
        days = list(JULY_28_DAYS)
        bench = {"days": days, "per_day": {d: {} for d in days}, "pooled": {}}

    ckpt = torch.load(args.topology_model, map_location="cpu", weights_only=False)
    top = ckpt["topology"]
    factors = list(top["carbon_multipliers"])
    cap = sum(top["node_counts"])

    selected = list(args.baselines)
    if args.all_heuristics:
        for k in ("earliest_finish", "cleanest_idle", "lowest_carbon", "round_robin", "sjf", "easy_backfill"):
            if k not in selected:
                selected.append(k)

    print(f"Loading Marconi100 dataset and running {selected} on {len(days)} July days...", flush=True)
    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )

    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in selected}
    for idx, day in enumerate(days, 1):
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
        bench["per_day"].setdefault(day, {})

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
            state_mode="paper",
            reward_mode="paper",
            defer_horizons=(),
            max_total_defer=0.0,
            record_assignments=True,
        )

        for key in selected:
            env = base_env.clone_empty(record_assignments=True)
            if key in ("sjf", "easy_backfill"):
                run_queue_baseline(env, key)
            else:
                rollout(env, Heuristic(key))
            row, waits = _summarize_day(env, factors)
            bench["per_day"][day][key] = row
            waits_by_key[key].append(waits)

        if args.all_heuristics and "historical_log" not in bench["per_day"][day]:
            hm, _ = historical_log_baseline(bundle, day, top, gpu_power_watts=600.0, power_mode="paper")
            bench["per_day"][day]["historical_log"] = hm

        if idx % 7 == 0 or idx == len(days):
            print(f"  Completed {idx:2d}/{len(days)} days ({day}) [{time.perf_counter() - t0:.1f}s]", flush=True)

    for key in selected:
        bench["pooled"][key] = _pool_rows(days, bench["per_day"], key, waits_by_key[key])

    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(bench, indent=2) + "\n")
    print(f"\nSaved updated 28-day baselines to {bench_path} [{time.perf_counter() - t0:.1f}s]")

    ef_kg = bench["pooled"].get("earliest_finish", {}).get("cohort_carbon_kg")
    for key in selected:
        r = bench["pooled"][key]
        vs_ef = f" ({(r['cohort_carbon_kg'] / ef_kg - 1.0) * 100.0:+.2f}% vs FIFO)" if ef_kg else ""
        print(
            f"  {key:16s} | CO2={r['cohort_carbon_kg']:9.1f} kg{vs_ef} | "
            f"QoS={r['mean_qos_pooled']:.4f} | MeanW={r['mean_wait_seconds']:6.0f}s | "
            f"P95={r['p95_wait_seconds']/3600.0:4.1f}h | P99={r['p99_wait_seconds']/3600.0:5.1f}h"
        )


if __name__ == "__main__":
    main()
