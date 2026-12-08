"""Evaluate Model 12 (Seed 0) with per-VC EASY-Backfill enabled on 28 unseen July days.

Compares existing Model 12 static + W(s) policies under vc_backfill=True against
vc_backfill=False and Carbon-Aware EASY on IT-NO (and optionally DE / GB), with
zero retraining.

Usage:
    python3 scripts/eval_vc_backfill.py --workers 6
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
    JULY_28_DAYS,
    WS_THRESHOLD_GH,
    _batched_eval_policies,
    _summarize_env,
)
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler
from src.train import write_json

TMP_DIR = Path("/tmp/_vc_backfill_workers")
OUT_JSON = ROOT / "results/vc_backfill_july_28day.json"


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
            state_mode=str(cfg["state_mode"]),
            reward_mode=str(cfg["reward_mode"]),
            defer_horizons=horizons,
            max_total_defer=float(cfg["max_total_defer"]),
            min_defer_runtime=float(cfg["min_defer_runtime"]),
            min_defer_gpu_hours=float(cfg.get("min_defer_gpu_hours", 0.0)),
            record_assignments=True,
            vc_backfill=True,
        )
        envs = _batched_eval_policies(sched, base_env, policies)
        for pname, env_p in envs.items():
            row, waits, _, _ = _summarize_env(env_p, factors, bundle["carbon"], num_vcs, verify=True)
            per_day_out[day][pname] = row
            waits_arrays[f"{pname}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day_out)) + "\n")
    np.savez_compressed(out_npz, **waits_arrays)


def eval_grid(tag: str, run_dir: Path, carbon_file: str | None, workers: int) -> dict:
    model_pt = run_dir / "final_model.pt"
    val = json.loads((run_dir / "frozen_validation_final.json").read_text())
    sw = val["selected_weights"]
    w_qos = sw["edrl_qos_focused"]
    w_bal = sw["edrl_balanced"]
    w_ce = sw["edrl_carbon_focused"]
    policies = [
        ("edrl_qos_focused", "static", w_qos, w_qos, 0.0),
        ("edrl_balanced", "static", w_bal, w_bal, 0.0),
        ("edrl_carbon_focused", "static", w_ce, w_ce, 0.0),
        ("ws_qos_step_gh16_ce", "step_gh", w_qos, w_ce, WS_THRESHOLD_GH),
    ]
    names = [p[0] for p in policies]

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = TMP_DIR / f"{tag}_spec.json"
    spec_path.write_text(
        json.dumps(dict(model_path=str(model_pt), carbon_file=carbon_file, policies=policies))
    )

    n_chunks = max(1, min(workers, len(JULY_28_DAYS)))
    chunks = [JULY_28_DAYS[i::n_chunks] for i in range(n_chunks)]
    t0 = time.perf_counter()
    procs = []
    files = []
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
        files.append((oj, on))
    for idx, proc in procs:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Worker chunk {idx} failed for {tag} (code {rc})")

    per_day: dict[str, dict] = {d: {} for d in JULY_28_DAYS}
    waits_by_key: dict[str, list[np.ndarray]] = {k: [] for k in names}
    for oj, on in files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, entries in data["per_day"].items():
            for key, row in entries.items():
                per_day[day][key] = row
                waits_by_key[key].append(npz[f"{key}__{day}"])

    pooled: dict[str, dict] = {}
    for key in names:
        rows = [per_day[d][key] for d in JULY_28_DAYS]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_pooled = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[key])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = sum(r["avg_ci"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        tot_def = sum(r["total_defers"] for r in rows)
        pooled[key] = dict(
            jobs=n_tot,
            cohort_carbon_kg=co2_tot,
            cohort_energy_kwh=e_tot,
            mean_qos_pooled=qos_pooled,
            mean_wait_seconds=float(w_all.mean()),
            p95_wait_seconds=float(np.percentile(w_all, 95)),
            p99_wait_seconds=float(np.percentile(w_all, 99)),
            avg_cf=float(avg_cf),
            avg_ci=float(avg_ci),
            total_defers=int(tot_def),
        )
    print(f"  [{tag}] finished 28 July days in {time.perf_counter() - t0:.1f}s.", flush=True)
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--worker", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()
    if args.worker:
        _worker_chunk(*args.worker)
        return

    it_res = eval_grid("it_vc_bf", ROOT / "results/exp8_effective_wait_48h", None, args.workers)
    de_res = eval_grid(
        "de_vc_bf",
        ROOT / "results/exp8_effective_wait_48h_DE",
        "data/external/carbon_emissions_DE_5m.csv",
        args.workers,
    )
    gb_res = eval_grid(
        "gb_vc_bf",
        ROOT / "results/exp8_effective_wait_48h_GB",
        "data/external/carbon_emissions_GB_5m.csv",
        args.workers,
    )

    it_b = json.loads((ROOT / "results/full_july_28day_benchmark.json").read_text())["pooled"]
    de_b = json.loads((ROOT / "results/exp8_effective_wait_48h_DE/july_28day_eval.json").read_text())["pooled"]
    gb_b = json.loads((ROOT / "results/exp8_effective_wait_48h_GB/july_28day_eval.json").read_text())["pooled"]
    ce_b = json.loads((ROOT / "results/carbon_easy_baseline_eval.json").read_text())["july_test"]

    for label, res, bench, ce_key, m12_prefix in [
        ("IT-NO", it_res, it_b, "IT_NO", "e8_wait_final:"),
        ("DE", de_res, de_b, "DE", ""),
        ("GB", gb_res, gb_b, "GB", ""),
    ]:
        ef = bench["earliest_finish"]
        print(f"\nPer-VC EASY-Backfill Comparison: {label} (28 Unseen July Days)")
        for name, r in [
            ("Model 12 + W(s) (VC FIFO)", bench[f"{m12_prefix}ws_qos_step_gh16_ce"]),
            ("Model 12 + W(s) (VC Backfill)", res["ws_qos_step_gh16_ce"]),
            ("Model 12 Balanced (VC Backfill)", res["edrl_balanced"]),
            ("Model 12 Carbon (VC Backfill)", res["edrl_carbon_focused"]),
            ("Carbon-Aware EASY (t=16, c=48)", ce_b[ce_key]["ceasy_t16_c48"]),
        ]:
            vf = 100.0 * (r["cohort_carbon_kg"] - ef["cohort_carbon_kg"]) / ef["cohort_carbon_kg"]
            sp = 100.0 * (r["avg_cf"] - ef["avg_cf"]) / ef["avg_cf"]
            tm = 100.0 * (r["avg_ci"] - ef["avg_ci"]) / ef["avg_ci"]
            print(
                f"  {name:32s} | CO2={r['cohort_carbon_kg']:8.1f} ({vf:+6.2f}%) | "
                f"sp={sp:+5.2f}% tm={tm:+5.2f}% | QoS={r['mean_qos_pooled']:.4f} | "
                f"MeanW={r['mean_wait_seconds']:5.0f}s | P95={r['p95_wait_seconds']/3600:4.1f}h"
            )

    write_json(OUT_JSON, dict(IT_NO=it_res, DE=de_res, GB=gb_res))
    print(f"\nSaved per-VC backfill results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
