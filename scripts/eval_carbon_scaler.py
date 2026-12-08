"""Sweep CarbonScaler (Hanafy et al., POMACS '23) on June val and test on 28 unseen July days.

Evaluates:
  1. Vanilla single-cluster CarbonScaler (EF VC, grid-CI only)
  2. Spatially-augmented multi-VC CarbonScaler (cleanest VC, finite capacity):
     - Non-elastic suspend-resume (M=m, zero energy overhead)
     - Zero-slack elastic (T=t+l, paper default, Amdahl 0.85/0.70 and Linear)
     - Elastic + slack (proportional slack and 48h cap matching RL horizon)
  3. Cross-VC migration and uncapped infinite-capacity theoretical bounds (§6)

Freezes winners strictly on the 8 June validation days (OPTION_B_VAL_DAYS), then
evaluates on all 28 unseen July days (2021-07-02..2021-07-29) and saves to
results/carbon_scaler_eval.json.

Usage:
    python3 scripts/eval_carbon_scaler.py --workers 6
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

from scripts.eval_custom_grid import JULY_28_DAYS
from src.carbon_scaler import CarbonScalerConfig, run_carbon_scaler_cluster
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.train import OPTION_B_VAL_DAYS, write_json

REF_MODEL = ROOT / "results/exp10_action_conditioned_48h/best_model.pt"
IT_JUNE_VAL_JSON = ROOT / "results/exp8_effective_wait_48h/frozen_validation_final.json"
IT_BENCH_JSON = ROOT / "results/full_july_28day_benchmark.json"
OUT_JSON = ROOT / "results/carbon_scaler_eval.json"
TMP_DIR = Path("/tmp/_carbon_scaler_workers")


def _build_june_configs() -> list[CarbonScalerConfig]:
    cfgs: list[CarbonScalerConfig] = [
        # Sanity calibration against SchedulingEnv Earliest-Finish
        CarbonScalerConfig(
            name="cs_ef_check",
            max_scale=1,
            scaling_profile="none",
            deadline_mode="zero_slack",
            threshold_gh=1e9,
            spatial_vc="earliest_finish",
        ),
        # Vanilla single-cluster CarbonScaler (no VC spatial routing)
        CarbonScalerConfig(
            name="van_m1_c48_t16",
            max_scale=1,
            scaling_profile="none",
            deadline_mode="cap_hours",
            cap_hours=48.0,
            threshold_gh=16.0,
            spatial_vc="earliest_finish",
        ),
        CarbonScalerConfig(
            name="van_m2_a85_s0",
            max_scale=2,
            scaling_profile="amdahl_85",
            deadline_mode="zero_slack",
            threshold_gh=0.0,
            spatial_vc="earliest_finish",
        ),
        CarbonScalerConfig(
            name="van_m4_a85_s0",
            max_scale=4,
            scaling_profile="amdahl_85",
            deadline_mode="zero_slack",
            threshold_gh=0.0,
            spatial_vc="earliest_finish",
        ),
        CarbonScalerConfig(
            name="van_m2_lin_s0",
            max_scale=2,
            scaling_profile="linear",
            deadline_mode="zero_slack",
            threshold_gh=0.0,
            spatial_vc="earliest_finish",
        ),
        CarbonScalerConfig(
            name="van_m2_a85_sr05",
            max_scale=2,
            scaling_profile="amdahl_85",
            deadline_mode="slack_ratio",
            slack_ratio=0.5,
            threshold_gh=0.0,
            spatial_vc="earliest_finish",
        ),
        CarbonScalerConfig(
            name="van_m4_lin_c48_t16",
            max_scale=4,
            scaling_profile="linear",
            deadline_mode="cap_hours",
            cap_hours=48.0,
            threshold_gh=16.0,
            spatial_vc="earliest_finish",
        ),
    ]

    # Group A: Spatially-augmented non-elastic suspend-resume (M=m, cleanest VC)
    for thr in (0.0, 8.0, 16.0, 32.0):
        for cap in (6.0, 12.0, 24.0, 48.0):
            cfgs.append(
                CarbonScalerConfig(
                    name=f"ne_t{int(thr)}_c{int(cap)}",
                    max_scale=1,
                    scaling_profile="none",
                    deadline_mode="cap_hours",
                    cap_hours=cap,
                    threshold_gh=thr,
                    spatial_vc="cleanest_vc",
                )
            )
    for sr_tag, sr in (("sr05", 0.5), ("sr10", 1.0)):
        cfgs.append(
            CarbonScalerConfig(
                name=f"ne_t0_{sr_tag}",
                max_scale=1,
                scaling_profile="none",
                deadline_mode="slack_ratio",
                slack_ratio=sr,
                threshold_gh=0.0,
                spatial_vc="cleanest_vc",
            )
        )

    # Group B: Zero-slack elastic CarbonScaler (T = t + l, paper default, cleanest VC)
    for ms, prof, ptag in (
        (2, "amdahl_85", "a85"),
        (4, "amdahl_85", "a85"),
        (2, "amdahl_70", "a70"),
        (2, "linear", "lin"),
        (4, "linear", "lin"),
    ):
        cfgs.append(
            CarbonScalerConfig(
                name=f"el_m{ms}_{ptag}_s0",
                max_scale=ms,
                scaling_profile=prof,
                deadline_mode="zero_slack",
                threshold_gh=0.0,
                spatial_vc="cleanest_vc",
            )
        )

    # Group C: Elastic + Slack CarbonScaler (cleanest VC)
    for ms, prof, ptag in (
        (2, "amdahl_85", "a85"),
        (4, "amdahl_85", "a85"),
        (2, "linear", "lin"),
        (4, "linear", "lin"),
    ):
        cfgs.append(
            CarbonScalerConfig(
                name=f"el_m{ms}_{ptag}_sr05",
                max_scale=ms,
                scaling_profile=prof,
                deadline_mode="slack_ratio",
                slack_ratio=0.5,
                threshold_gh=0.0,
                spatial_vc="cleanest_vc",
            )
        )
        cfgs.append(
            CarbonScalerConfig(
                name=f"el_m{ms}_{ptag}_sr10",
                max_scale=ms,
                scaling_profile=prof,
                deadline_mode="slack_ratio",
                slack_ratio=1.0,
                threshold_gh=0.0,
                spatial_vc="cleanest_vc",
            )
        )
        cfgs.append(
            CarbonScalerConfig(
                name=f"el_m{ms}_{ptag}_c48_t16",
                max_scale=ms,
                scaling_profile=prof,
                deadline_mode="cap_hours",
                cap_hours=48.0,
                threshold_gh=16.0,
                spatial_vc="cleanest_vc",
            )
        )

    # Group D: Cross-VC migration & uncapped infinite-capacity bounds (§6)
    cfgs.extend(
        [
            CarbonScalerConfig(
                name="mig_m1_c48_t16",
                max_scale=1,
                scaling_profile="none",
                deadline_mode="cap_hours",
                cap_hours=48.0,
                threshold_gh=16.0,
                spatial_vc="joint_migrate",
            ),
            CarbonScalerConfig(
                name="uncap_m1_c48_t16",
                max_scale=1,
                scaling_profile="none",
                deadline_mode="cap_hours",
                cap_hours=48.0,
                threshold_gh=16.0,
                spatial_vc="cleanest_vc",
                finite_capacity=False,
            ),
            CarbonScalerConfig(
                name="uncap_m4_lin_c48_t16",
                max_scale=4,
                scaling_profile="linear",
                deadline_mode="cap_hours",
                cap_hours=48.0,
                threshold_gh=16.0,
                spatial_vc="cleanest_vc",
                finite_capacity=False,
            ),
        ]
    )
    return cfgs


def _worker_eval(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    top = sp["topology"]
    cap = sum(top["node_counts"])
    configs = [CarbonScalerConfig(**c) for c in sp["configs"]]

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
            record_assignments=False,
        )

        for cfg in configs:
            row, waits = run_carbon_scaler_cluster(base_env, cfg, verify=True)
            per_day_out[day][cfg.name] = row
            waits_arrays[f"{cfg.name}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day_out)) + "\n")
    np.savez_compressed(out_npz, **waits_arrays)


def _run_parallel_eval(
    tag: str,
    days: list[str],
    configs: list[CarbonScalerConfig],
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
                configs=[asdict(c) for c in configs],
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
    names = [c.name for c in configs]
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
        key = cfg.name
        rows = [per_day[d][key] for d in days]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        e_base = sum(r["baseline_energy_kwh"] for r in rows)
        qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[key])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = (co2_tot * 1000.0 / max(e_tot, 1e-9)) / max(avg_cf, 1e-9)
        pooled[key] = dict(
            config=asdict(cfg),
            jobs=n_tot,
            cohort_carbon_kg=float(co2_tot),
            cohort_energy_kwh=float(e_tot),
            baseline_energy_kwh=float(e_base),
            energy_overhead_pct=float(100.0 * (e_tot - e_base) / max(e_base, 1e-9)),
            mean_qos_pooled=float(qos_pooled),
            mean_wait_seconds=float(w_all.mean()),
            p95_wait_seconds=float(np.percentile(w_all, 95)),
            p99_wait_seconds=float(np.percentile(w_all, 99)),
            max_wait_seconds=float(w_all.max()),
            avg_cf=float(avg_cf),
            avg_ci=float(avg_ci),
            total_defers=int(sum(r["total_defers"] for r in rows)),
            short_defers=int(sum(r["short_defers"] for r in rows)),
            scaled_up_jobs=int(sum(r["scaled_up_jobs"] for r in rows)),
            speedup_jobs=int(sum(r["speedup_jobs"] for r in rows)),
            spilled_jobs=int(sum(r["spilled_jobs"] for r in rows)),
        )

    print(
        f"  [{tag}] {len(configs)} configs x {len(days)} days finished in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return pooled, per_day


def _print_table(title: str, pooled: dict, ef_ref: dict, order: list[str]) -> None:
    print(f"\n{title}")
    hdr = (
        f"{'Config':22s} | {'CO2 (kg)':>9s} | {'vs FIFO':>7s} | {'spCF%':>6s} | "
        f"{'tmCI%':>6s} | {'enOH%':>6s} | {'QoS':>6s} | {'ValSc':>6s} | "
        f"{'MeanW':>7s} | {'P95':>5s} | {'Scale':>6s} | {'Spill':>5s}"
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
            f"{k:22s} | {r['cohort_carbon_kg']:9.1f} | {vs_f:+6.2f}% | {sp:+5.2f}% | "
            f"{tm:+5.2f}% | {r['energy_overhead_pct']:+5.2f}% | {r['mean_qos_pooled']:6.4f} | "
            f"{val_sc:+6.4f} | {r['mean_wait_seconds']:6.0f}s | {r['p95_wait_seconds']/3600:4.1f}h | "
            f"{r['scaled_up_jobs']:6d} | {r['spilled_jobs']:5d}"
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
    june_cfgs = _build_june_configs()
    cfg_by_name = {c.name: c for c in june_cfgs}

    it_june_val = json.loads(IT_JUNE_VAL_JSON.read_text())
    ef_june = it_june_val["pooled_baselines"]["earliest_finish"]

    # Step 1: 8-day June validation sweep on IT-NO
    print(
        f"Step 1: Sweeping {len(june_cfgs)} CarbonScaler configs on 8 June validation days (IT-NO)...",
        flush=True,
    )
    june_pooled, _ = _run_parallel_eval(
        "cs_june",
        list(OPTION_B_VAL_DAYS),
        june_cfgs,
        topology,
        carbon_file=None,
        workers=args.workers,
    )

    ef_c_june = ef_june["cohort_carbon_kg"]
    for k, r in june_pooled.items():
        r["vs_fifo_pct"] = 100.0 * (r["cohort_carbon_kg"] - ef_c_june) / ef_c_june
        r["val_score"] = (-r["vs_fifo_pct"] / 100.0) - (1.0 - r["mean_qos_pooled"])

    # Freeze best configs strictly on June validation
    ne_keys = [c.name for c in june_cfgs if c.name.startswith("ne_")]
    el_a85_keys = [c.name for c in june_cfgs if c.name.startswith("el_") and "_a85_" in c.name]
    el_lin_keys = [c.name for c in june_cfgs if c.name.startswith("el_") and "_lin_" in c.name]

    best_ne_bal = max(ne_keys, key=lambda k: june_pooled[k]["val_score"])
    ne_q94 = [k for k in ne_keys if june_pooled[k]["mean_qos_pooled"] >= 0.94]
    best_ne_q94 = min(ne_q94, key=lambda k: june_pooled[k]["cohort_carbon_kg"]) if ne_q94 else best_ne_bal
    best_ne_co2 = min(ne_keys, key=lambda k: june_pooled[k]["cohort_carbon_kg"])

    best_a85_bal = max(el_a85_keys, key=lambda k: june_pooled[k]["val_score"])
    best_lin_bal = max(el_lin_keys, key=lambda k: june_pooled[k]["val_score"])

    print(
        f"\nJune-frozen CarbonScaler selections (IT-NO):\n"
        f"  Non-elastic best val_score : {best_ne_bal} ({june_pooled[best_ne_bal]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_ne_bal]['mean_qos_pooled']:.4f})\n"
        f"  Non-elastic QoS>=0.94      : {best_ne_q94} ({june_pooled[best_ne_q94]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_ne_q94]['mean_qos_pooled']:.4f})\n"
        f"  Non-elastic lowest CO2     : {best_ne_co2} ({june_pooled[best_ne_co2]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_ne_co2]['mean_qos_pooled']:.4f})\n"
        f"  Elastic Amdahl85 best val  : {best_a85_bal} ({june_pooled[best_a85_bal]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_a85_bal]['mean_qos_pooled']:.4f})\n"
        f"  Elastic Linear best val    : {best_lin_bal} ({june_pooled[best_lin_bal]['vs_fifo_pct']:+.2f}%, QoS {june_pooled[best_lin_bal]['mean_qos_pooled']:.4f})",
        flush=True,
    )

    _print_table(
        "JUNE 8-DAY VALIDATION SWEEP: CARBONSCALER (IT-NO)",
        june_pooled,
        ef_june,
        [c.name for c in june_cfgs],
    )

    # Step 2: Evaluate frozen winners + key reference configurations on all 28 unseen July days
    july_names: list[str] = []
    for k in [
        "cs_ef_check",
        # Vanilla single-cluster CarbonScaler
        "van_m2_a85_s0",
        "van_m2_lin_s0",
        "van_m2_a85_sr05",
        "van_m1_c48_t16",
        "van_m4_lin_c48_t16",
        # Non-elastic spatially-augmented (apples-to-apples fixed GPUs, still suspend-resume)
        "ne_t16_c24",
        "ne_t16_c48",
        "ne_t32_c48",
        best_ne_bal,
        best_ne_q94,
        best_ne_co2,
        # Zero-slack elastic (paper default T=t+l)
        "el_m2_a85_s0",
        "el_m4_a85_s0",
        "el_m2_a70_s0",
        "el_m2_lin_s0",
        "el_m4_lin_s0",
        # Elastic + slack
        "el_m2_a85_sr05",
        "el_m4_a85_c48_t16",
        "el_m4_lin_c48_t16",
        best_a85_bal,
        best_lin_bal,
        # Cross-VC migration & uncapped bounds
        "mig_m1_c48_t16",
        "uncap_m1_c48_t16",
        "uncap_m4_lin_c48_t16",
    ]:
        if k in cfg_by_name and k not in july_names:
            july_names.append(k)

    july_cfgs = [cfg_by_name[k] for k in july_names]
    print(
        f"\nStep 2: Evaluating {len(july_cfgs)} frozen CarbonScaler configs on 28 unseen July days (IT-NO)...",
        flush=True,
    )
    it_july, it_july_per_day = _run_parallel_eval(
        "cs_july",
        JULY_28_DAYS,
        july_cfgs,
        topology,
        carbon_file=None,
        workers=args.workers,
    )

    it_bench = json.loads(IT_BENCH_JSON.read_text())["pooled"]
    ef_july = it_bench["earliest_finish"]
    for k, r in it_july.items():
        r["vs_fifo_pct"] = 100.0 * (r["cohort_carbon_kg"] - ef_july["cohort_carbon_kg"]) / ef_july["cohort_carbon_kg"]
        r["sp_cf_pct"] = 100.0 * (r["avg_cf"] - ef_july["avg_cf"]) / ef_july["avg_cf"]
        r["tm_ci_pct"] = 100.0 * (r["avg_ci"] - ef_july["avg_ci"]) / ef_july["avg_ci"]
        r["val_score"] = (-r["vs_fifo_pct"] / 100.0) - (1.0 - r["mean_qos_pooled"])

    _print_table(
        "28-DAY UNSEEN JULY TEST: CARBONSCALER (IT-NO, N=259,091, EF=250,891.3 kg)",
        it_july,
        ef_july,
        july_names,
    )

    out = dict(
        june_val_days=list(OPTION_B_VAL_DAYS),
        july_test_days=list(JULY_28_DAYS),
        june_selections=dict(
            best_ne_balanced=best_ne_bal,
            best_ne_qos94=best_ne_q94,
            best_ne_carbon=best_ne_co2,
            best_el_a85_balanced=best_a85_bal,
            best_el_lin_balanced=best_lin_bal,
        ),
        june_val_it_no=june_pooled,
        july_test_it_no=it_july,
        july_per_day_it_no=it_july_per_day,
    )
    write_json(OUT_JSON, out)
    print(f"\nSaved full CarbonScaler evaluation to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
