"""Evaluate Exp10 IT-NO seed 0 zero-shot on DE/GB and mask min_defer_runtime=3600 on all 9 models.

Runs verified 28-day unseen July evaluation across 8 parallel workers and saves to
results/exp10_zeroshot_and_mask3600_july28.json.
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

from scripts.eval_custom_grid import JULY_28_DAYS, _batched_eval_policies, _summarize_env
from scripts.run_multiseed_exp10 import GRID_CARBON_FILES, _load_ef_ref, run_id_for
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler
from src.train import write_json

OUT_JSON = ROOT / "results/exp10_zeroshot_and_mask3600_july28.json"
TMP_DIR = Path("/tmp/_exp10_zs_m3600_workers")


def _worker(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(1)
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    cf = sp["carbon_file"] or None
    entries = sp["entries"]  # list of {tag, model_path, policies, min_defer_runtime}

    # Load first model to get topology
    first_sched = EDRLScheduler.load(Path(entries[0]["model_path"]), device="cpu")
    top = first_sched.topology
    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=cf,
    )

    scheds = {e["tag"]: EDRLScheduler.load(Path(e["model_path"]), device="cpu") for e in entries}
    per_day: dict[str, dict] = {d: {} for d in days}
    waits_out: dict[str, np.ndarray] = {}

    for day in days:
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}

        # Reuse one base_env per unique min_defer_runtime
        env_cache: dict[float, SchedulingEnv] = {}
        for e in entries:
            tag = e["tag"]
            mdr = float(e["min_defer_runtime"])
            sched = scheds[tag]
            cfg = sched.metadata.get("config", {})
            if mdr not in env_cache:
                env_cache[mdr] = SchedulingEnv(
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
                    defer_horizons=tuple(float(h) for h in cfg["defer_horizons"]),
                    max_total_defer=float(cfg["max_total_defer"]),
                    min_defer_runtime=mdr,
                    min_defer_gpu_hours=0.0,
                    record_assignments=True,
                )
            policies = [tuple(p) for p in e["policies"]]
            envs = _batched_eval_policies(sched, env_cache[mdr], policies)
            for pname, env in envs.items():
                key = f"{tag}__{pname}"
                row, waits, _, _ = _summarize_env(env, factors, bundle["carbon"], num_vcs, verify=True)
                per_day[day][key] = row
                waits_out[f"{key}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day)) + "\n")
    np.savez_compressed(out_npz, **waits_out)


def _run_grid(grid: str, entries: list[dict], workers: int) -> dict:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    spec_path = TMP_DIR / f"{grid}_spec.json"
    spec_path.write_text(json.dumps(dict(carbon_file=GRID_CARBON_FILES[grid] or "", entries=entries)))

    n_chunks = max(1, min(workers, len(JULY_28_DAYS)))
    chunks = [JULY_28_DAYS[i::n_chunks] for i in range(n_chunks)]
    t0 = time.perf_counter()

    procs = []
    files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"{grid}_c{idx}.json"
        on = TMP_DIR / f"{grid}_c{idx}.npz"
        for p in (oj, on):
            if p.exists():
                p.unlink()
        proc = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(spec_path), ",".join(ch), str(oj), str(on)],
            cwd=str(ROOT),
        )
        procs.append((idx, proc))
        files.append((oj, on))

    for idx, proc in procs:
        if proc.wait() != 0:
            raise RuntimeError(f"Worker {idx} failed on {grid}")

    keys = [f"{e['tag']}__{p[0]}" for e in entries for p in e["policies"]]
    per_day = {d: {} for d in JULY_28_DAYS}
    waits_by_key = {k: [] for k in keys}
    for oj, on in files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, ents in data["per_day"].items():
            for k, row in ents.items():
                per_day[day][k] = row
                waits_by_key[k].append(npz[f"{k}__{day}"])

    ef_ref = _load_ef_ref(grid)
    pooled = {}
    for k in keys:
        rows = [per_day[d][k] for d in JULY_28_DAYS]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_p = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[k])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = (co2_tot * 1000.0 / max(e_tot, 1e-9)) / max(avg_cf, 1e-9)
        pooled[k] = dict(
            cohort_carbon_kg=float(co2_tot),
            vs_fifo_pct=float(100.0 * (co2_tot - ef_ref["cohort_carbon_kg"]) / ef_ref["cohort_carbon_kg"]),
            sp_cf_pct=float(100.0 * (avg_cf - ef_ref["avg_cf"]) / ef_ref["avg_cf"]),
            tm_ci_pct=float(100.0 * (avg_ci - ef_ref["avg_ci"]) / ef_ref["avg_ci"]),
            mean_qos_pooled=float(qos_p),
            p95_wait_h=float(np.percentile(w_all, 95) / 3600.0),
            short_defers=int(sum(r["short_defers"] for r in rows)),
        )
    print(f"  [{grid}] finished in {time.perf_counter() - t0:.1f}s.", flush=True)
    return pooled


def _frozen_policies(run_id: str) -> list[tuple]:
    vp = ROOT / "results" / run_id / "frozen_validation_best.json"
    if vp.exists():
        w = json.loads(vp.read_text())["selected_weights"]
        wq, wc = w["edrl_qos_focused"], w["edrl_carbon_focused"]
    else:
        wq, wc = [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]
    return [
        ("ws_pure_gh16", "step_gh", [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 16.0),
        ("ws_frozen_gh16", "step_gh", wq, wc, 16.0),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--worker", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()
    if args.worker:
        _worker(*args.worker)
        return

    it0_pt = str(ROOT / "results/exp10_action_conditioned_48h/best_model.pt")
    it0_pol = _frozen_policies("exp10_action_conditioned_48h")

    out = {}
    # 1. IT-NO: mask3600 on seeds 1 & 2
    it_entries = [
        dict(tag=f"it_s{s}_m3600", model_path=str(ROOT / "results" / run_id_for("IT-NO", s) / "best_model.pt"), policies=_frozen_policies(run_id_for("IT-NO", s)), min_defer_runtime=3600.0)
        for s in (1, 2)
    ]
    out["IT-NO"] = _run_grid("IT-NO", it_entries, args.workers)

    # 2. DE: zero-shot IT-NO seed 0 + mask3600 on DE seeds 0, 1, 2
    de_entries = [
        dict(tag="zs_it0_to_DE", model_path=it0_pt, policies=it0_pol, min_defer_runtime=3600.0),
        *[
            dict(tag=f"de_s{s}_m3600", model_path=str(ROOT / "results" / run_id_for("DE", s) / "best_model.pt"), policies=_frozen_policies(run_id_for("DE", s)), min_defer_runtime=3600.0)
            for s in (0, 1, 2)
        ],
    ]
    out["DE"] = _run_grid("DE", de_entries, args.workers)

    # 3. GB: zero-shot IT-NO seed 0 + mask3600 on GB seeds 0, 1, 2
    gb_entries = [
        dict(tag="zs_it0_to_GB", model_path=it0_pt, policies=it0_pol, min_defer_runtime=3600.0),
        *[
            dict(tag=f"gb_s{s}_m3600", model_path=str(ROOT / "results" / run_id_for("GB", s) / "best_model.pt"), policies=_frozen_policies(run_id_for("GB", s)), min_defer_runtime=3600.0)
            for s in (0, 1, 2)
        ],
    ]
    out["GB"] = _run_grid("GB", gb_entries, args.workers)

    for g, res in out.items():
        print(f"\n=== {g} (28 unseen July days, min_defer_runtime=3600) ===")
        for k, r in res.items():
            print(
                f"  {k:30s} | {r['vs_fifo_pct']:+6.2f}% (spCF {r['sp_cf_pct']:+5.2f}%, tmCI {r['tm_ci_pct']:+5.2f}%) | "
                f"QoS {r['mean_qos_pooled']:.4f} | P95 {r['p95_wait_h']:5.2f}h | short={r['short_defers']}"
            )
    write_json(OUT_JSON, out)
    print(f"\nSaved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
