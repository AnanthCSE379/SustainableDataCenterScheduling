"""Zero-shot cross-grid transfer evaluation of Italy-trained Model 12 on DE and GB.

Takes the Italy (IT-NO) Seed 0 model and its Italy-frozen June weights with
zero retraining and zero target-grid weight tuning, and evaluates static + W(s)
policies on all 28 unseen July days (2021-07-02..2021-07-29) on Germany (DE)
and UK (GB) grids (plus baselines when not already cached).

Usage:
    python3 scripts/eval_zero_shot_transfer.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_custom_grid import (
    BASELINES,
    JULY_28_DAYS,
    WS_THRESHOLD_GH,
    _batched_eval_policies,
    _summarize_env,
)
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler, Heuristic, rollout, run_queue_baseline
from src.train import write_json

SRC_RUN_DIR = ROOT / "results/exp8_effective_wait_48h"
DE_NATIVE_JSON = ROOT / "results/exp8_effective_wait_48h_DE/july_28day_eval.json"
OUT_JSON = ROOT / "results/zero_shot_transfer_july_28day.json"
TMP_DIR = Path("/tmp/_zero_shot_transfer_workers")


def _worker_chunk(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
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
    run_baselines = bool(sp["run_baselines"])

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=sp["carbon_file"],
    )

    per_day_out: dict[str, dict] = {d: {} for d in days}
    waits_arrays: dict[str, np.ndarray] = {}

    for day in days:
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}

        if run_baselines:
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


def eval_target_grid(
    target_name: str,
    carbon_file: str,
    model_pt: Path,
    policy_specs: list[tuple[str, str, list[float], list[float], float]],
    workers: int,
    cached_baselines: dict | None = None,
) -> dict:
    run_baselines = cached_baselines is None
    keys = (BASELINES if run_baselines else []) + [p[0] for p in policy_specs]

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = TMP_DIR / f"transfer_{target_name}_spec.json"
    spec_path.write_text(
        json.dumps(
            dict(
                model_path=str(model_pt),
                carbon_file=carbon_file,
                policies=policy_specs,
                run_baselines=run_baselines,
            )
        )
    )

    n_chunks = max(1, min(workers, len(JULY_28_DAYS)))
    chunks = [JULY_28_DAYS[i::n_chunks] for i in range(n_chunks)]
    print(f"\nZero-shot transfer IT-NO -> {target_name} ({len(keys)} policies, 28 July days, {n_chunks} workers)...", flush=True)
    t0 = time.perf_counter()

    procs = []
    chunk_files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"transfer_{target_name}_c{idx}.json"
        on = TMP_DIR / f"transfer_{target_name}_c{idx}.npz"
        for p in (oj, on):
            if p.exists():
                p.unlink()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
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
            raise RuntimeError(f"Worker chunk {idx} failed for {target_name} (code {rc})")
    print(f"  {target_name} finished in {time.perf_counter() - t0:.1f}s.", flush=True)

    per_day: dict[str, dict] = {d: {} for d in JULY_28_DAYS}
    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for oj, on in chunk_files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, entries in data["per_day"].items():
            for key, row in entries.items():
                per_day[day][key] = row
                waits_by_key[key].append(npz[f"{key}__{day}"])

    pooled: dict[str, dict] = {}
    if cached_baselines is not None:
        for bname in BASELINES:
            pooled[bname] = cached_baselines["pooled"][bname]
            for d in JULY_28_DAYS:
                per_day[d][bname] = cached_baselines["per_day"][d][bname]

    for key in keys:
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

    return dict(carbon_file=carbon_file, pooled=pooled, per_day=per_day)


def print_grid_table(label: str, pooled: dict, extra_rows: list[tuple[str, dict]] | None = None) -> None:
    ef = pooled["earliest_finish"]
    easy = pooled["easy_backfill"]
    sjf = pooled["sjf"]
    print(f"\nZero-Shot Transfer: {label} (28 Unseen July Days)")
    hdr = (
        f"{'Policy':26s} | {'CO2 (kg)':>10s} | {'vs FIFO':>7s} | {'vs EASY':>7s} | {'vs SJF':>7s} | "
        f"{'spCF%':>6s} | {'tmCI%':>6s} | {'QoS':>6s} | {'MeanW':>7s} | {'P95':>6s} | {'Prec%':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    rows = [(k, pooled[k]) for k in BASELINES + ["zs_qos", "zs_balanced", "zs_carbon", "zs_ws_gh16"]]
    if extra_rows:
        rows.extend(extra_rows)
    for name, r in rows:
        vs_f = 100.0 * (r["cohort_carbon_kg"] - ef["cohort_carbon_kg"]) / ef["cohort_carbon_kg"]
        vs_e = 100.0 * (r["cohort_carbon_kg"] - easy["cohort_carbon_kg"]) / easy["cohort_carbon_kg"]
        vs_s = 100.0 * (r["cohort_carbon_kg"] - sjf["cohort_carbon_kg"]) / sjf["cohort_carbon_kg"]
        sp = 100.0 * (r["avg_cf"] - ef["avg_cf"]) / ef["avg_cf"]
        tm = 100.0 * (r["avg_ci"] - ef["avg_ci"]) / ef["avg_ci"]
        prec = f"{r['defer_precision']*100:4.1f}%" if r.get("total_defers", 0) > 0 else "   -"
        print(
            f"{name:26s} | {r['cohort_carbon_kg']:10.1f} | {vs_f:+6.2f}% | {vs_e:+6.2f}% | {vs_s:+6.2f}% | "
            f"{sp:+5.2f}% | {tm:+5.2f}% | {r['mean_qos_pooled']:6.4f} | {r['mean_wait_seconds']:6.0f}s | "
            f"{r['p95_wait_seconds']/3600:5.1f}h | {prec:>5s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worker", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()

    if args.worker:
        _worker_chunk(*args.worker)
        return

    model_pt = SRC_RUN_DIR / "final_model.pt"
    src_val = json.loads((SRC_RUN_DIR / "frozen_validation_final.json").read_text())
    sw = src_val["selected_weights"]
    w_qos = sw["edrl_qos_focused"]
    w_bal = sw["edrl_balanced"]
    w_ce = sw["edrl_carbon_focused"]

    policy_specs = [
        ("zs_qos", "static", w_qos, w_qos, 0.0),
        ("zs_balanced", "static", w_bal, w_bal, 0.0),
        ("zs_carbon", "static", w_ce, w_ce, 0.0),
        ("zs_ws_gh16", "step_gh", w_qos, w_ce, WS_THRESHOLD_GH),
    ]

    de_native = json.loads(DE_NATIVE_JSON.read_text()) if DE_NATIVE_JSON.exists() else None
    de_res = eval_target_grid(
        "DE",
        "data/external/carbon_emissions_DE_5m.csv",
        model_pt,
        policy_specs,
        workers=args.workers,
        cached_baselines=de_native,
    )
    gb_res = eval_target_grid(
        "GB",
        "data/external/carbon_emissions_GB_5m.csv",
        model_pt,
        policy_specs,
        workers=args.workers,
        cached_baselines=None,
    )

    out = dict(
        source_model=str(model_pt),
        source_weights=dict(qos=w_qos, balanced=w_bal, carbon=w_ce),
        days=JULY_28_DAYS,
        targets=dict(DE=de_res, GB=gb_res),
    )
    write_json(OUT_JSON, out)

    extra_de = []
    if de_native:
        extra_de.append(("DE_native_ws_gh16", de_native["pooled"]["ws_qos_step_gh16_ce"]))
    print_grid_table("IT-NO -> Germany (DE)", de_res["pooled"], extra_rows=extra_de)
    print_grid_table("IT-NO -> UK (GB)", gb_res["pooled"])
    print(f"\nSaved zero-shot transfer results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
