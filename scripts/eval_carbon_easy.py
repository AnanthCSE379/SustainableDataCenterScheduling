"""Sweep Carbon-Aware EASY-Backfill (threshold_gh, cap_hours) on June val and test on July 28 days.

Evaluates EASY-Backfill ordering where jobs with GPU-hours >= threshold_gh are held
until the cleanest discrete window h <= cap_hours using the exact same lookahead
horizons as RL (1h, 3h, 6h, 12h, 24h, 36h, 48h), preferring the cleanest idle VC first.

Selects operating points strictly on the 8 June validation days (OPTION_B_VAL_DAYS),
then evaluates the frozen winners across all 28 unseen July days on IT-NO (and
optionally DE and GB) for direct comparison with Model 12 + W(s).

Usage:
    python3 scripts/eval_carbon_easy.py --workers 6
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

from scripts.eval_custom_grid import JULY_28_DAYS, _summarize_env
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import run_queue_baseline
from src.train import OPTION_B_VAL_DAYS, write_json

REF_MODEL = ROOT / "results/exp8_effective_wait_48h/final_model.pt"
IT_BENCH_JSON = ROOT / "results/full_july_28day_benchmark.json"
DE_BENCH_JSON = ROOT / "results/exp8_effective_wait_48h_DE/july_28day_eval.json"
GB_BENCH_JSON = ROOT / "results/exp8_effective_wait_48h_GB/july_28day_eval.json"
OUT_JSON = ROOT / "results/carbon_easy_baseline_eval.json"
TMP_DIR = Path("/tmp/_carbon_easy_workers")

RL_HORIZONS = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0, 129600.0, 172800.0)
THRESHOLDS_GH = [0.0, 4.0, 8.0, 16.0, 32.0, 64.0]
CAPS_HOURS = [6.0, 12.0, 24.0, 36.0, 48.0]


def _build_sweep_specs() -> list[dict]:
    specs = [
        dict(name="easy_clean_vc_cap0", threshold_gh=1e9, cap_hours=0.0, cleanest_vc_first=True),
        dict(name="easy_idx_vc_t16_c48", threshold_gh=16.0, cap_hours=48.0, cleanest_vc_first=False),
    ]
    for thr in THRESHOLDS_GH:
        for cap in CAPS_HOURS:
            specs.append(
                dict(
                    name=f"ceasy_t{int(thr)}_c{int(cap)}",
                    threshold_gh=thr,
                    cap_hours=cap,
                    cleanest_vc_first=True,
                )
            )
    return specs


def _worker_eval(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    top = sp["topology"]
    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])
    configs = sp["configs"]

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=sp.get("carbon_file"),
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
            gpu_power_watts=600.0,
            power_mode="paper",
            state_mode="paper",
            reward_mode="paper",
            defer_horizons=(),
            max_total_defer=0.0,
            record_assignments=True,
        )

        for cfg in configs:
            name = cfg["name"]
            env = base_env.clone_empty(record_assignments=True)
            run_queue_baseline(
                env,
                "carbon_easy",
                hold_threshold_gh=float(cfg["threshold_gh"]),
                hold_cap_hours=float(cfg["cap_hours"]),
                lookahead_horizons=RL_HORIZONS,
                min_hold_runtime=300.0,
                cleanest_vc_first=bool(cfg["cleanest_vc_first"]),
            )
            row, waits, _, _ = _summarize_env(
                env,
                factors,
                bundle["carbon"],
                num_vcs,
                verify=False,
            )
            per_day_out[day][name] = row
            waits_arrays[f"{name}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day_out)) + "\n")
    np.savez_compressed(out_npz, **waits_arrays)


def _run_parallel_eval(
    tag: str,
    days: list[str],
    configs: list[dict],
    topology: dict,
    carbon_file: str | None,
    workers: int,
) -> tuple[dict, dict]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = TMP_DIR / f"{tag}_spec.json"
    spec_path.write_text(
        json.dumps(
            dict(
                topology=topology,
                carbon_file=carbon_file,
                configs=configs,
            )
        )
    )

    n_chunks = max(1, min(workers, len(days)))
    chunks = [days[i::n_chunks] for i in range(n_chunks)]
    t0 = time.perf_counter()

    procs = []
    chunk_files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"{tag}_c{idx}.json"
        on = TMP_DIR / f"{tag}_c{idx}.npz"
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
            raise RuntimeError(f"Worker chunk {idx} failed for {tag} (code {rc})")

    per_day: dict[str, dict] = {d: {} for d in days}
    names = [c["name"] for c in configs]
    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in names}
    for oj, on in chunk_files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, entries in data["per_day"].items():
            for key, row in entries.items():
                per_day[day][key] = row
                waits_by_key[key].append(npz[f"{key}__{day}"])

    pooled: dict[str, dict] = {}
    for cfg in configs:
        key = cfg["name"]
        rows = [per_day[d][key] for d in days]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[key])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = sum(r["avg_ci"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        tot_def = sum(r["total_defers"] for r in rows)
        s_def = sum(r["short_defers"] for r in rows)
        clean_tot = sum(r["defer_cleaner"] for r in rows)
        dirt_tot = sum(r["defer_dirtier"] for r in rows)
        pooled[key] = dict(
            threshold_gh=cfg["threshold_gh"],
            cap_hours=cfg["cap_hours"],
            cleanest_vc_first=cfg["cleanest_vc_first"],
            jobs=n_tot,
            cohort_carbon_kg=co2_tot,
            cohort_energy_kwh=e_tot,
            mean_qos_pooled=qos_pooled,
            mean_wait_seconds=float(w_all.mean()),
            p95_wait_seconds=float(np.percentile(w_all, 95)),
            p99_wait_seconds=float(np.percentile(w_all, 99)),
            max_wait_seconds=float(w_all.max()),
            avg_cf=float(avg_cf),
            avg_ci=float(avg_ci),
            total_defers=int(tot_def),
            short_defers=int(s_def),
            defer_precision=float(clean_tot / max(clean_tot + dirt_tot, 1)),
        )

    print(f"  [{tag}] {len(configs)} configs x {len(days)} days finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return pooled, per_day


def _print_table(title: str, pooled: dict, ef_ref: dict, easy_ref: dict | None, order: list[str]) -> None:
    print(f"\n{title}")
    hdr = (
        f"{'Config':22s} | {'CO2 (kg)':>9s} | {'vs FIFO':>7s} | {'vs EASY':>7s} | "
        f"{'spCF%':>6s} | {'tmCI%':>6s} | {'QoS':>6s} | {'ValSc':>6s} | {'MeanW':>7s} | {'P95':>5s} | {'P99':>5s} | {'Defers':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for k in order:
        r = pooled[k]
        vs_f = 100.0 * (r["cohort_carbon_kg"] - ef_ref["cohort_carbon_kg"]) / ef_ref["cohort_carbon_kg"]
        vs_e = (
            100.0 * (r["cohort_carbon_kg"] - easy_ref["cohort_carbon_kg"]) / easy_ref["cohort_carbon_kg"]
            if easy_ref
            else 0.0
        )
        sp = 100.0 * (r["avg_cf"] - ef_ref["avg_cf"]) / ef_ref["avg_cf"] if "avg_cf" in ef_ref else 0.0
        tm = 100.0 * (r["avg_ci"] - ef_ref["avg_ci"]) / ef_ref["avg_ci"] if "avg_ci" in ef_ref else 0.0
        val_sc = (-vs_f / 100.0) - (1.0 - r["mean_qos_pooled"])
        print(
            f"{k:22s} | {r['cohort_carbon_kg']:9.1f} | {vs_f:+6.2f}% | {vs_e:+6.2f}% | "
            f"{sp:+5.2f}% | {tm:+5.2f}% | {r['mean_qos_pooled']:6.4f} | {val_sc:+6.4f} | "
            f"{r['mean_wait_seconds']:6.0f}s | {r['p95_wait_seconds']/3600:4.1f}h | {r['p99_wait_seconds']/3600:4.1f}h | {r['total_defers']:7d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worker", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()

    if args.worker:
        _worker_eval(*args.worker)
        return

    ckpt = torch.load(REF_MODEL, map_location="cpu", weights_only=False)
    topology = ckpt["topology"]
    sweep_specs = _build_sweep_specs()

    # Load IT-NO June validation FIFO reference
    it_june_val = json.loads((ROOT / "results/exp8_effective_wait_48h/frozen_validation_final.json").read_text())
    ef_june = it_june_val["pooled_baselines"]["earliest_finish"]

    # Step 1: June 8-day validation sweep on IT-NO
    print(f"Step 1: Sweeping {len(sweep_specs)} Carbon-Aware EASY settings on 8 June validation days (IT-NO)...", flush=True)
    june_pooled, _ = _run_parallel_eval(
        "it_june",
        list(OPTION_B_VAL_DAYS),
        sweep_specs,
        topology,
        carbon_file=None,
        workers=args.workers,
    )

    # Sort June sweep by val_score = CO2_reduction - (1 - QoS)
    ef_c_june = ef_june["cohort_carbon_kg"]
    for k, r in june_pooled.items():
        r["vs_fifo_pct"] = 100.0 * (r["cohort_carbon_kg"] - ef_c_june) / ef_c_june
        r["val_score"] = (-r["vs_fifo_pct"] / 100.0) - (1.0 - r["mean_qos_pooled"])

    # Select winners strictly on June validation
    ceasy_keys = [c["name"] for c in sweep_specs if c["name"].startswith("ceasy_")]
    best_bal_key = max(ceasy_keys, key=lambda k: june_pooled[k]["val_score"])
    qos94_keys = [k for k in ceasy_keys if june_pooled[k]["mean_qos_pooled"] >= 0.94]
    best_qos94_key = min(qos94_keys, key=lambda k: june_pooled[k]["cohort_carbon_kg"]) if qos94_keys else best_bal_key
    best_co2_key = min(ceasy_keys, key=lambda k: june_pooled[k]["cohort_carbon_kg"])

    print(
        f"\nJune-frozen selections (IT-NO):\n"
        f"  Best Balanced (max val_score)  : {best_bal_key} (vs FIFO {june_pooled[best_bal_key]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_bal_key]['mean_qos_pooled']:.4f})\n"
        f"  Best QoS>=0.94 (lowest CO2)    : {best_qos94_key} (vs FIFO {june_pooled[best_qos94_key]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_qos94_key]['mean_qos_pooled']:.4f})\n"
        f"  Best Raw Carbon (lowest CO2)   : {best_co2_key} (vs FIFO {june_pooled[best_co2_key]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_co2_key]['mean_qos_pooled']:.4f})",
        flush=True,
    )

    _print_table(
        "JUNE 8-DAY VALIDATION SWEEP (IT-NO)",
        june_pooled,
        ef_june,
        None,
        [c["name"] for c in sweep_specs],
    )

    # Step 2: Evaluate selected settings (plus reference t16_c48 and spatial-only) on 28 unseen July days
    selected_names = []
    for k in [
        "easy_clean_vc_cap0",
        "easy_idx_vc_t16_c48",
        "ceasy_t16_c48",
        best_bal_key,
        best_qos94_key,
        best_co2_key,
    ]:
        if k not in selected_names:
            selected_names.append(k)
    # Also include full cap sweep at threshold=16 and full threshold sweep at cap=48 for sensitivity
    for k in ["ceasy_t16_c6", "ceasy_t16_c12", "ceasy_t16_c24", "ceasy_t16_c36", "ceasy_t4_c48", "ceasy_t8_c48", "ceasy_t32_c48", "ceasy_t64_c48"]:
        if k not in selected_names:
            selected_names.append(k)
    spec_by_name = {c["name"]: c for c in sweep_specs}
    july_specs = [spec_by_name[k] for k in selected_names]

    print(f"\nStep 2: Evaluating {len(july_specs)} settings on 28 unseen July days across IT-NO, DE, and GB...", flush=True)
    it_july, _ = _run_parallel_eval("it_july", JULY_28_DAYS, july_specs, topology, None, args.workers)
    de_july, _ = _run_parallel_eval(
        "de_july", JULY_28_DAYS, july_specs, topology, "data/external/carbon_emissions_DE_5m.csv", args.workers
    )
    gb_july, _ = _run_parallel_eval(
        "gb_july", JULY_28_DAYS, july_specs, topology, "data/external/carbon_emissions_GB_5m.csv", args.workers
    )

    it_bench = json.loads(IT_BENCH_JSON.read_text())["pooled"]
    de_bench = json.loads(DE_BENCH_JSON.read_text())["pooled"]
    gb_bench = json.loads(GB_BENCH_JSON.read_text())["pooled"]

    _print_table("28-DAY UNSEEN JULY TEST: IT-NO", it_july, it_bench["earliest_finish"], it_bench["easy_backfill"], selected_names)
    _print_table("28-DAY UNSEEN JULY TEST: GERMANY (DE)", de_july, de_bench["earliest_finish"], de_bench["easy_backfill"], selected_names)
    _print_table("28-DAY UNSEEN JULY TEST: UK (GB)", gb_july, gb_bench["earliest_finish"], gb_bench["easy_backfill"], selected_names)

    out = dict(
        june_val_days=list(OPTION_B_VAL_DAYS),
        july_test_days=list(JULY_28_DAYS),
        june_selections=dict(
            best_balanced=best_bal_key,
            best_qos94=best_qos94_key,
            best_carbon=best_co2_key,
        ),
        june_val_it_no=june_pooled,
        july_test=dict(IT_NO=it_july, DE=de_july, GB=gb_july),
    )
    write_json(OUT_JSON, out)
    print(f"\nSaved full Carbon-Aware EASY results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
