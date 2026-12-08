"""Sweep SEF and TPDS '25 EASY+PC / Knapsack on June val and test on 28 unseen July days.

Evaluates:
  1. Shortest Energy First (src/shortest_energy_first.py):
     - Pure SEF, EASY-SEF (SAF), and Carbon-Aware EASY-SEF (vanilla & cleanest VC)
  2. Carastan-Santos et al. (IEEE TPDS 2025, src/power_cap_schedulers.py):
     - EASY+PC (FCFS & SAF), Greedy Knapsack (Wait & Stretch), and Knapsack Backfill
     - Carbon-triggered power capping during high-CI windows (g_99 Gaussian verification)

Selects operating points strictly on the 8 June validation days (OPTION_B_VAL_DAYS),
then evaluates frozen configs on all 28 unseen July days (N=259,091) with exact
non-overlap verification (verify_schedule(check_fifo=False)).

Usage:
    python3 scripts/eval_sef_and_power_cap.py --workers 6
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from src.power_cap_schedulers import PowerCapConfig, run_power_cap_scheduler
from src.shortest_energy_first import SEFConfig, run_sef_scheduler
from src.train import OPTION_B_VAL_DAYS, write_json

REF_MODEL = ROOT / "results/exp10_action_conditioned_48h/best_model.pt"
IT_JUNE_VAL_JSON = ROOT / "results/exp8_effective_wait_48h/frozen_validation_final.json"
IT_BENCH_JSON = ROOT / "results/full_july_28day_benchmark.json"
OUT_JSON = ROOT / "results/sef_and_power_cap_eval.json"
TMP_DIR = Path("/tmp/_sef_powercap_workers")


def _build_june_specs() -> list[dict]:
    specs: list[dict] = []

    # Group 1: Shortest Energy First (SEF) family
    sef_cfgs = [
        SEFConfig("sef_idx", mode="sef", cleanest_vc_first=False),
        SEFConfig("sef_clean", mode="sef", cleanest_vc_first=True),
        SEFConfig("easy_sef_idx", mode="easy_sef", cleanest_vc_first=False),
        SEFConfig("easy_sef_clean", mode="easy_sef", cleanest_vc_first=True),
        SEFConfig("easy_sef_age_clean", mode="easy_sef", cleanest_vc_first=True, aging_weight=0.25),
        SEFConfig("csef_t16_c24", mode="carbon_easy_sef", cleanest_vc_first=True, hold_threshold_gh=16.0, hold_cap_hours=24.0),
        SEFConfig("csef_t16_c48", mode="carbon_easy_sef", cleanest_vc_first=True, hold_threshold_gh=16.0, hold_cap_hours=48.0),
        SEFConfig("csef_t32_c48", mode="carbon_easy_sef", cleanest_vc_first=True, hold_threshold_gh=32.0, hold_cap_hours=48.0),
    ]
    for c in sef_cfgs:
        specs.append(dict(family="sef", name=c.name, cfg=asdict(c)))

    # Group 2: TPDS '25 EASY+PC (FCFS/SAF) & Greedy Knapsack (Wait/Stretch/Backfill)
    pc_cfgs: list[PowerCapConfig] = []
    for clean, vtag in ((False, "idx"), (True, "cln")):
        for pol, ptag, kbf in (
            ("easy_fcfs", "epc_fcfs", False),
            ("easy_saf", "epc_saf", False),
            ("knapsack_wait", "knap_w", False),
            ("knapsack_stretch", "knap_s", False),
            ("knapsack_stretch", "knap_sbf", True),
        ):
            pc_cfgs.append(
                PowerCapConfig(
                    name=f"{ptag}_p50_q60_{vtag}",
                    policy=pol,
                    verify_mode="g_99",
                    cap_fraction=0.50,
                    cap_trigger="ci_quantile",
                    ci_quantile=0.60,
                    cleanest_vc_first=clean,
                    knapsack_backfill=kbf,
                )
            )
        # Stricter 35% cap sensitivity check for Knapsack Stretch + Backfill
        pc_cfgs.append(
            PowerCapConfig(
                name=f"knap_sbf_p35_q60_{vtag}",
                policy="knapsack_stretch",
                verify_mode="g_99",
                cap_fraction=0.35,
                cap_trigger="ci_quantile",
                ci_quantile=0.60,
                cleanest_vc_first=clean,
                knapsack_backfill=True,
            )
        )
    for c in pc_cfgs:
        specs.append(dict(family="power_cap", name=c.name, cfg=asdict(c)))

    return specs


def _worker_eval(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    top = sp["topology"]
    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])
    specs = sp["specs"]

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

        for item in specs:
            name = item["name"]
            fam = item["family"]
            env = base_env.clone_empty(record_assignments=True)
            extra = {}
            if fam == "sef":
                cdict = dict(item["cfg"])
                cdict["lookahead_horizons"] = tuple(cdict["lookahead_horizons"])
                run_sef_scheduler(env, SEFConfig(**cdict), verify=True)
            else:
                cdict = dict(item["cfg"])
                cdict["fixed_window_hours"] = tuple(cdict["fixed_window_hours"])
                m = run_power_cap_scheduler(env, PowerCapConfig(**cdict), verify=True)
                extra = dict(
                    capped_starts=m["capped_starts"],
                    uncapped_starts=m["uncapped_starts"],
                    cap_violations=m["cap_violations"],
                )
            row, waits, _, _ = _summarize_env(
                env, factors, bundle["carbon"], num_vcs, verify=False
            )
            row.update(extra)
            per_day_out[day][name] = row
            waits_arrays[f"{name}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day_out)) + "\n")
    np.savez_compressed(out_npz, **waits_arrays)


def _run_parallel_eval(
    tag: str,
    days: list[str],
    specs: list[dict],
    topology: dict,
    workers: int,
) -> tuple[dict, dict]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = TMP_DIR / f"{tag}_spec.json"
    spec_path.write_text(json.dumps(dict(topology=topology, carbon_file=None, specs=specs)))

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
    names = [s["name"] for s in specs]
    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in names}
    for oj, on in chunk_files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, entries in data["per_day"].items():
            for key, row in entries.items():
                per_day[day][key] = row
                waits_by_key[key].append(npz[f"{key}__{day}"])

    pooled: dict[str, dict] = {}
    for item in specs:
        key = item["name"]
        rows = [per_day[d][key] for d in days]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[key])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = (co2_tot * 1000.0 / max(e_tot, 1e-9)) / max(avg_cf, 1e-9)
        pooled[key] = dict(
            family=item["family"],
            cfg=item["cfg"],
            jobs=n_tot,
            cohort_carbon_kg=float(co2_tot),
            cohort_energy_kwh=float(e_tot),
            mean_qos_pooled=float(qos_pooled),
            mean_wait_seconds=float(w_all.mean()),
            p95_wait_seconds=float(np.percentile(w_all, 95)),
            p99_wait_seconds=float(np.percentile(w_all, 99)),
            max_wait_seconds=float(w_all.max()),
            avg_cf=float(avg_cf),
            avg_ci=float(avg_ci),
            total_defers=int(sum(r["total_defers"] for r in rows)),
            short_defers=int(sum(r["short_defers"] for r in rows)),
            capped_starts=int(sum(r.get("capped_starts", 0) for r in rows)),
            cap_violations=int(sum(r.get("cap_violations", 0) for r in rows)),
        )

    print(
        f"  [{tag}] {len(specs)} configs x {len(days)} days finished in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return pooled, per_day


def _print_table(title: str, pooled: dict, ef_ref: dict, order: list[str]) -> None:
    print(f"\n{title}")
    hdr = (
        f"{'Config':24s} | {'CO2 (kg)':>9s} | {'vs FIFO':>7s} | {'spCF%':>6s} | "
        f"{'tmCI%':>6s} | {'QoS':>6s} | {'ValSc':>6s} | {'MeanW':>7s} | "
        f"{'P95':>5s} | {'P99':>5s} | {'MaxW':>6s} | {'CapV':>4s}"
    )
    print(hdr)
    print("-" * len(hdr))
    ef_c = ef_ref["cohort_carbon_kg"]
    ef_cf = ef_ref.get("avg_cf")
    ef_ci = ef_ref.get("avg_ci")
    for k in order:
        r = pooled[k]
        vs_f = 100.0 * (r["cohort_carbon_kg"] - ef_c) / ef_c
        sp = 100.0 * (r["avg_cf"] - ef_cf) / ef_cf if ef_cf else 0.0
        tm = 100.0 * (r["avg_ci"] - ef_ci) / ef_ci if ef_ci else 0.0
        val_sc = (-vs_f / 100.0) - (1.0 - r["mean_qos_pooled"])
        print(
            f"{k:24s} | {r['cohort_carbon_kg']:9.1f} | {vs_f:+6.2f}% | {sp:+5.2f}% | "
            f"{tm:+5.2f}% | {r['mean_qos_pooled']:6.4f} | {val_sc:+6.4f} | "
            f"{r['mean_wait_seconds']:6.0f}s | {r['p95_wait_seconds']/3600:4.1f}h | "
            f"{r['p99_wait_seconds']/3600:4.1f}h | {r['max_wait_seconds']/3600:5.1f}h | "
            f"{r['cap_violations']:4d}"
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
    june_specs = _build_june_specs()
    spec_by_name = {s["name"]: s for s in june_specs}

    it_june_val = json.loads(IT_JUNE_VAL_JSON.read_text())
    ef_june = it_june_val["pooled_baselines"]["earliest_finish"]

    # Step 1: June 8-day validation sweep
    print(
        f"Step 1: Sweeping {len(june_specs)} SEF + TPDS '25 EASY+PC / Knapsack configs on 8 June days (IT-NO)...",
        flush=True,
    )
    june_pooled, _ = _run_parallel_eval(
        "sef_pc_june", list(OPTION_B_VAL_DAYS), june_specs, topology, workers=args.workers
    )

    ef_c_june = ef_june["cohort_carbon_kg"]
    for k, r in june_pooled.items():
        r["vs_fifo_pct"] = 100.0 * (r["cohort_carbon_kg"] - ef_c_june) / ef_c_june
        r["val_score"] = (-r["vs_fifo_pct"] / 100.0) - (1.0 - r["mean_qos_pooled"])

    # Freeze best per family strictly on June validation
    sef_keys = [s["name"] for s in june_specs if s["family"] == "sef"]
    pc_idx_keys = [s["name"] for s in june_specs if s["family"] == "power_cap" and s["name"].endswith("_idx")]
    pc_cln_keys = [s["name"] for s in june_specs if s["family"] == "power_cap" and s["name"].endswith("_cln")]

    best_sef = max(sef_keys, key=lambda k: june_pooled[k]["val_score"])
    best_pc_idx = max(pc_idx_keys, key=lambda k: june_pooled[k]["val_score"])
    best_pc_cln = max(pc_cln_keys, key=lambda k: june_pooled[k]["val_score"])
    best_pc_cln_co2 = min(pc_cln_keys, key=lambda k: june_pooled[k]["cohort_carbon_kg"])

    print(
        f"\nJune-frozen selections (IT-NO):\n"
        f"  Best SEF family         : {best_sef} ({june_pooled[best_sef]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_sef]['mean_qos_pooled']:.4f})\n"
        f"  Best TPDS25 vanilla idx : {best_pc_idx} ({june_pooled[best_pc_idx]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_pc_idx]['mean_qos_pooled']:.4f})\n"
        f"  Best TPDS25 spatial cln : {best_pc_cln} ({june_pooled[best_pc_cln]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_pc_cln]['mean_qos_pooled']:.4f})\n"
        f"  Lowest CO2 TPDS25 cln   : {best_pc_cln_co2} ({june_pooled[best_pc_cln_co2]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_pc_cln_co2]['mean_qos_pooled']:.4f})",
        flush=True,
    )

    _print_table(
        "JUNE 8-DAY VALIDATION SWEEP: SEF & TPDS '25 EASY+PC / KNAPSACK (IT-NO)",
        june_pooled,
        ef_june,
        [s["name"] for s in june_specs],
    )

    # Step 2: Evaluate all 20 frozen & reference configs on all 28 unseen July days
    july_names: list[str] = [s["name"] for s in june_specs]

    july_specs = [spec_by_name[k] for k in july_names]
    print(
        f"\nStep 2: Evaluating {len(july_specs)} frozen SEF & TPDS '25 configs on 28 unseen July days (IT-NO)...",
        flush=True,
    )
    it_july, it_july_per_day = _run_parallel_eval(
        "sef_pc_july", JULY_28_DAYS, july_specs, topology, workers=args.workers
    )

    it_bench = json.loads(IT_BENCH_JSON.read_text())["pooled"]
    ef_july = it_bench["earliest_finish"]
    for k, r in it_july.items():
        r["vs_fifo_pct"] = 100.0 * (r["cohort_carbon_kg"] - ef_july["cohort_carbon_kg"]) / ef_july["cohort_carbon_kg"]
        r["sp_cf_pct"] = 100.0 * (r["avg_cf"] - ef_july["avg_cf"]) / ef_july["avg_cf"]
        r["tm_ci_pct"] = 100.0 * (r["avg_ci"] - ef_july["avg_ci"]) / ef_july["avg_ci"]
        r["val_score"] = (-r["vs_fifo_pct"] / 100.0) - (1.0 - r["mean_qos_pooled"])

    _print_table(
        "28-DAY UNSEEN JULY TEST: SEF & TPDS '25 EASY+PC / KNAPSACK (IT-NO, N=259,091, EF=250,891.3 kg)",
        it_july,
        ef_july,
        july_names,
    )

    out = dict(
        june_val_days=list(OPTION_B_VAL_DAYS),
        july_test_days=list(JULY_28_DAYS),
        june_selections=dict(
            best_sef=best_sef,
            best_tpds25_vanilla=best_pc_idx,
            best_tpds25_spatial=best_pc_cln,
            lowest_co2_tpds25_spatial=best_pc_cln_co2,
        ),
        june_val_it_no=june_pooled,
        july_test_it_no=it_july,
        july_per_day_it_no=it_july_per_day,
    )
    write_json(OUT_JSON, out)
    print(f"\nSaved full SEF & TPDS '25 evaluation to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
