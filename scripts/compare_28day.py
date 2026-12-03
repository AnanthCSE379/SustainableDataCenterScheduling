"""Compare 28-day unseen July results across baselines and trained RL models.

Reads cached results from results/full_july_28day_benchmark.json for instant
tables. Optionally evaluates a new trained model (using its frozen June weights)
and saves it into the benchmark file so baselines never need to be re-run.

Usage:
    python3 scripts/compare_28day.py
    python3 scripts/compare_28day.py --per-day
    python3 scripts/compare_28day.py --eval-model results/my_run/best_model.pt --prefix my_run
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
from src.evaluate import EDRLScheduler

DEFAULT_BENCH = ROOT / "results/full_july_28day_benchmark.json"

DEFAULT_SHOW = [
    ("historical_log", "Historical Log"),
    ("earliest_finish", "Earliest-Finish (FIFO)"),
    ("cleanest_idle", "Cleanest-Idle (CI)"),
    ("sjf", "SJF (Shortest Job First)"),
    ("easy_backfill", "EASY-Backfill"),
    ("lowest_carbon", "Lowest-Carbon (greedy VC)"),
    ("v2:edrl_balanced", "Paper Baseline v2 (bal)"),
    ("e2_0:edrl_carbon_focused", "e2_0 (6h, carbon)"),
    ("e6_1500:edrl_balanced", "e6_1500 (24h, bal)"),
    ("e6_1500:edrl_carbon_focused", "e6_1500 (24h, carbon)"),
    ("e7_48h:edrl_balanced", "e7_48h (Iter300, bal)"),
    ("e7_48h:edrl_carbon_focused", "e7_48h (Iter300, carbon)"),
    ("e7_48h_final:edrl_carbon_focused", "e7_48h (Iter600, carbon)"),
    ("e7_48h_final:edrl_min_carbon_any_qos", "e7_48h (Iter600, min_ce)"),
    ("e7_48h:edrl_min_carbon_any_qos", "e7_48h (Iter300, min_ce)"),
]


def _batched_eval(sched: EDRLScheduler, base_env: SchedulingEnv, weight_dict: dict[str, list[float]]):
    labels = list(weight_dict.keys())
    w_mat = np.array([weight_dict[k] for k in labels], dtype=np.float64)
    w_mat = w_mat / w_mat.sum(axis=1, keepdims=True)
    k_pol = len(labels)
    envs = [base_env.clone_empty(record_assignments=True) for _ in range(k_pol)]
    n_jobs = len(envs[0].jobs)
    state_dim = envs[0].state_dim
    n_agents = len(sched.agents)

    use_running = [a.q_stats.count >= 2 and a.q_stats.std > 1e-8 for a in sched.agents]
    q_means = np.array([a.q_stats.mean for a in sched.agents], dtype=np.float64)
    q_stds = np.array([max(a.q_stats.std, 1e-6) for a in sched.agents], dtype=np.float64)
    obs_buf = np.empty((k_pol, state_dim), dtype=np.float32)

    with torch.no_grad():
        for _ in range(n_jobs):
            mask = envs[0].mask()
            for k, env in enumerate(envs):
                obs_buf[k] = env.observation()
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

    return {lbl: env for lbl, env in zip(labels, envs)}


def evaluate_model_28day(model_path: Path, prefix: str, val_json: Path, bench: dict) -> list[tuple[str, str]]:
    """Run one trained model's frozen June weights across all 28 July days and store in `bench`."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    sched = EDRLScheduler.load(model_path, device="cpu")
    cfg = sched.metadata.get("config", {})
    top = sched.topology
    val_report = json.loads(val_json.read_text())
    sel_w = val_report["selected_weights"]

    op_keys = ("edrl_qos_focused", "edrl_balanced", "edrl_carbon_focused", "edrl_min_carbon_any_qos")
    weights = {k: sel_w[k] for k in op_keys if k in sel_w}
    unique_keys: list[str] = []
    seen: dict[tuple[float, ...], str] = {}
    alias: dict[str, str] = {}
    for k, wv in weights.items():
        wt = tuple(round(float(x), 4) for x in wv)
        if wt not in seen:
            seen[wt] = k
            unique_keys.append(k)
        alias[k] = seen[wt]
    run_weights = {k: weights[k] for k in unique_keys}

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )
    days = bench["days"]
    horizons = tuple(float(h) for h in cfg.get("defer_horizons", ()))
    factors = top["carbon_multipliers"]
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])

    pooled_waits = {k: [] for k in unique_keys}
    short_def = {k: 0 for k in unique_keys}
    long_def = {k: 0 for k in unique_keys}
    h_counts = {k: np.zeros(len(horizons), dtype=np.int64) for k in unique_keys}

    print(f"Evaluating {model_path} ({prefix}) across {len(days)} unseen July days...", flush=True)
    for idx, day in enumerate(days, 1):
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
            state_mode=str(cfg.get("state_mode", "paper")),
            reward_mode=str(cfg.get("reward_mode", "paper")),
            defer_horizons=horizons,
            max_total_defer=float(cfg.get("max_total_defer", 21600.0)),
            min_defer_runtime=float(cfg.get("min_defer_runtime", 3600.0)),
        )
        envs = _batched_eval(sched, base_env, run_weights)
        for k, env in envs.items():
            m = env.metrics()
            recs = env.schedule_records()
            waits = np.array([r["wait_seconds"] for r in recs], dtype=np.float64)
            tot_e = sum(r["energy_kwh"] for r in recs)
            avg_cf = sum(r["energy_kwh"] * factors[r["vc_id"]] for r in recs) / max(tot_e, 1e-9)
            avg_ci = (m["cohort_carbon_kg"] * 1000.0 / max(tot_e, 1e-9)) / max(avg_cf, 1e-9)
            if horizons:
                h_counts[k] += env.action_counts[num_vcs:]
            ci_clean = ci_dirt = 0
            ci_sum = 0.0
            for r in recs:
                if env.defer_counts.get(r["job_id"], 0) > 0:
                    if r["runtime_seconds"] < 1800.0:
                        short_def[k] += 1
                    else:
                        long_def[k] += 1
                    c0 = float(bundle["carbon"].integrate_hours(r["submit_utc"], r["submit_utc"] + r["runtime_seconds"]))
                    c1 = float(bundle["carbon"].integrate_hours(r["start_min_utc"], r["start_min_utc"] + r["runtime_seconds"]))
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
                defer_cleaner=ci_clean,
                defer_dirtier=ci_dirt,
                defer_dci_sum=float(ci_sum),
                horizon_counts=[int(x) for x in env.action_counts[num_vcs:]] if horizons else [],
            )
            bench["per_day"][day][f"{prefix}:{k}"] = row
            pooled_waits[k].append(waits)

        for k, canon in alias.items():
            if k != canon:
                bench["per_day"][day][f"{prefix}:{k}"] = bench["per_day"][day][f"{prefix}:{canon}"]

        if idx % 7 == 0 or idx == len(days):
            print(f"  Completed {idx:2d}/{len(days)} days ({day}) [{time.perf_counter() - t0:.1f}s]", flush=True)

    for k in unique_keys:
        p = f"{prefix}:{k}"
        rows = [bench["per_day"][d][p] for d in days]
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
        bench["pooled"][p] = dict(
            weights=weights[k],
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
            short_defers=int(short_def[k]),
            long_defers=int(long_def[k]),
            defer_cleaner=int(d_cl),
            defer_dirtier=int(d_di),
            defer_precision_pct=100.0 * d_cl / max(d_cl + d_di, 1),
            defer_mean_dci_pct=100.0 * d_sum / max(t_def, 1),
            horizon_counts=[int(x) for x in h_counts[k].tolist()],
        )

    for k, canon in alias.items():
        if k != canon:
            bench["pooled"][f"{prefix}:{k}"] = bench["pooled"][f"{prefix}:{canon}"]

    return [(f"{prefix}:{k}", f"{prefix} ({k.replace('edrl_', '')})") for k in weights]


def print_scoreboard(bench: dict, show_items: list[tuple[str, str]]) -> None:
    pooled = bench["pooled"]
    ef = pooled["earliest_finish"]
    ef_kg, ef_cf, ef_ci = ef["cohort_carbon_kg"], ef["avg_cf"], ef["avg_ci"]
    eb_kg = pooled.get("easy_backfill", {}).get("cohort_carbon_kg")
    sjf_kg = pooled.get("sjf", {}).get("cohort_carbon_kg")
    n_jobs = ef["jobs"]

    print(f"\n=== 28-DAY UNSEEN JULY COMPARISON ({bench['days'][0]}..{bench['days'][-1]}, N={n_jobs:,} jobs) ===")
    hdr = (
        f"{'Policy':30s} | {'CO2 (kg)':>9s} | {'vs FIFO':>7s} | {'vs EASY':>7s} | {'vs SJF':>7s} | "
        f"{'spCF%':>6s} | {'tmCI%':>6s} | {'QoS':>6s} | {'MeanW':>7s} | {'P95':>5s} | {'P99':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key, label in show_items:
        if key not in pooled:
            continue
        r = pooled[key]
        co2 = r["cohort_carbon_kg"]
        v_ef = f"{(co2 / ef_kg - 1.0) * 100.0:+6.2f}%"
        v_eb = f"{(co2 / eb_kg - 1.0) * 100.0:+6.2f}%" if eb_kg else "    n/a"
        v_sj = f"{(co2 / sjf_kg - 1.0) * 100.0:+6.2f}%" if sjf_kg else "    n/a"
        sp = f"{(r['avg_cf'] / ef_cf - 1.0) * 100.0:+5.2f}%" if r.get("avg_cf", 0.0) > 0 else "   n/a"
        tm = f"{(r['avg_ci'] / ef_ci - 1.0) * 100.0:+5.2f}%" if r.get("avg_ci", 0.0) > 0 else "   n/a"
        qos = r.get("mean_qos_pooled", r.get("mean_qos", 0.0))
        mw = r["mean_wait_seconds"]
        p95 = r.get("p95_wait_seconds", 0.0) / 3600.0
        p99 = r.get("p99_wait_seconds", 0.0) / 3600.0
        print(
            f"{label[:30]:30s} | {co2:9.1f} | {v_ef:>7s} | {v_eb:>7s} | {v_sj:>7s} | "
            f"{sp:>6s} | {tm:>6s} | {qos:6.4f} | {mw:6.0f}s | {p95:4.1f}h | {p99:5.1f}h"
        )


def print_per_day(bench: dict, focus_key: str) -> None:
    days = bench["days"]
    per_day = bench["per_day"]
    if focus_key not in bench["pooled"]:
        return
    print(f"\n=== PER-DAY CO2 & QOS: {focus_key} vs FIFO, SJF, EASY-Backfill ===")
    hdr = (
        f"{'Day':10s} | {'Jobs':>6s} | {'FIFO kg':>8s} | {'SJF':>7s} | {'EASY':>7s} | "
        f"{focus_key[:14]:>14s} | {'QoS FIFO':>8s} | {'QoS SJF':>7s} | {'QoS EASY':>8s} | {'QoS RL':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    wins_sjf = wins_easy = 0
    for d in days:
        row = per_day[d]
        ef = row["earliest_finish"]
        sj = row.get("sjf")
        eb = row.get("easy_backfill")
        rl = row[focus_key]
        ef_c = ef["cohort_carbon_kg"]
        sj_s = f"{(sj['cohort_carbon_kg']/ef_c - 1)*100:+6.2f}%" if sj else "    n/a"
        eb_s = f"{(eb['cohort_carbon_kg']/ef_c - 1)*100:+6.2f}%" if eb else "    n/a"
        rl_s = f"{(rl['cohort_carbon_kg']/ef_c - 1)*100:+6.2f}%"
        if sj and rl["cohort_carbon_kg"] < sj["cohort_carbon_kg"]:
            wins_sjf += 1
        if eb and rl["cohort_carbon_kg"] < eb["cohort_carbon_kg"]:
            wins_easy += 1
        print(
            f"{d:10s} | {ef['jobs']:6d} | {ef_c:8.1f} | {sj_s:>7s} | {eb_s:>7s} | "
            f"{rl_s:>14s} | {ef['mean_qos']:8.4f} | {sj['mean_qos'] if sj else 0:7.4f} | "
            f"{eb['mean_qos'] if eb else 0:8.4f} | {rl['mean_qos']:6.4f}"
        )
    print(f"\nDaily CO2 win rate for {focus_key}: {wins_sjf}/{len(days)} vs SJF | {wins_easy}/{len(days)} vs EASY-Backfill")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCH), help="28-day benchmark JSON path")
    parser.add_argument("--eval-model", default=None, help="Optional trained .pt model to evaluate and add")
    parser.add_argument("--prefix", default=None, help="Key prefix when adding --eval-model")
    parser.add_argument("--val-json", default=None, help="Path to frozen_validation.json (default: sibling of model)")
    parser.add_argument("--all", action="store_true", help="Print every policy stored in the benchmark JSON")
    parser.add_argument("--per-day", action="store_true", help="Also print day-by-day breakdown")
    parser.add_argument(
        "--focus",
        default="e7_48h_final:edrl_carbon_focused",
        help="RL key highlighted in --per-day breakdown",
    )
    args = parser.parse_args()

    bench_path = Path(args.benchmark)
    bench = json.loads(bench_path.read_text())
    show_items = list(DEFAULT_SHOW)

    if args.eval_model:
        model_path = Path(args.eval_model)
        prefix = args.prefix or model_path.parent.name
        val_json = Path(args.val_json) if args.val_json else model_path.parent / "frozen_validation.json"
        if not val_json.exists():
            raise SystemExit(f"Missing frozen validation file: {val_json}")
        added = evaluate_model_28day(model_path, prefix, val_json, bench)
        bench_path.write_text(json.dumps(bench, indent=2) + "\n")
        for item in added:
            if item[0] not in {k for k, _ in show_items}:
                show_items.append(item)

    if args.all:
        show_items = [(k, k) for k in sorted(bench["pooled"].keys())]

    print_scoreboard(bench, show_items)
    if args.per_day:
        print_per_day(bench, args.focus)


if __name__ == "__main__":
    main()
