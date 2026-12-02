"""Comprehensive 4-day, 10-algorithm broader comparison & visualization suite.

Evaluates all baselines and trained EDRL models on the exact same unified
May topology (`results/strict_may_stabilized_v2/topology.json`) across 4
congestion regimes (zero carbon extrapolation on all 4 days):
  - 2021-06-29: Mild Congestion      (2,223 jobs, 14% util)
  - 2021-07-17: Light Congestion     (2,657 jobs, 12% util)
  - 2021-07-14: Moderate Congestion  (2,128 jobs, 54% util)
  - 2021-07-08: Heavy Congestion     (5,016 jobs, 100% peak)

Algorithms compared (10 total):
  1. Historical Log (real Marconi100 trace)
  2. FIFO (Earliest-Finish)
  3. Round-Robin
  4. Smart Heuristic (Cleanest-Idle)
  5. Single-Day MSE (29-06 trained)     [case_june29_m3pro/final_model.pt]
  6. Generalized MSE (May trained)      [strict_may_overnight/best_model.pt]
  7. EDRL QoS-Focused (Huber+LN)        [strict_may_stabilized_v2/best_model.pt]
  8. EDRL Balanced (Huber+LN)           [strict_may_stabilized_v2/best_model.pt]
  9. EDRL Carbon-Focused (Huber+LN)     [strict_may_stabilized_v2/best_model.pt]
 10. EDRL Equal-Weighted (Huber+LN)     [strict_may_stabilized_v2/best_model.pt]

Outputs written to `results/broader_analysis/`:
  - table1_per_day.csv, table1_pooled.csv, table2_models.csv
  - comparison_report.md (full formatted tables)
  - plots/ (300-DPI PNG figures)

Usage:
    python3 comparison_plots.py
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.dates import DateFormatter
import matplotlib.pyplot as plt
import numpy as np
import torch

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler, Heuristic, historical_log_baseline, rollout


STUDY_DAYS = [
    ("2021-06-29", "Mild Congestion (2021-06-29)"),
    ("2021-07-17", "Light Congestion (2021-07-17)"),
    ("2021-07-14", "Moderate Congestion (2021-07-14)"),
    ("2021-07-08", "Heavy Congestion (2021-07-08)"),
]

# Consistent visual styling: muted dashed baselines, bold solid RL curves
ALGO_STYLES = {
    "Historical Log": dict(color="#4b5563", ls="--", lw=1.4, alpha=0.85, marker="X"),
    "FIFO (Earliest-Finish)": dict(color="#f97316", ls="--", lw=1.5, alpha=0.90, marker="s"),
    "Round-Robin": dict(color="#a855f7", ls=":", lw=1.4, alpha=0.85, marker="^"),
    "Smart Heuristic (Cleanest-Idle)": dict(color="#16a34a", ls="-.", lw=1.6, alpha=0.95, marker="D"),
    "Single-Day MSE (29-06)": dict(color="#e11d48", ls=":", lw=1.5, alpha=0.85, marker="v"),
    "Generalized MSE (May)": dict(color="#0284c7", ls="-.", lw=1.5, alpha=0.90, marker="P"),
    "EDRL QoS-Focused (Huber)": dict(color="#06b6d4", ls="-", lw=1.7, alpha=0.95, marker="o"),
    "EDRL Balanced (Huber)": dict(color="#2563eb", ls="-", lw=2.1, alpha=1.00, marker="o"),
    "EDRL Carbon-Focused (Huber)": dict(color="#7c3aed", ls="-", lw=1.7, alpha=0.95, marker="o"),
    "EDRL Equal-Weighted (Huber)": dict(color="#0f766e", ls="-", lw=2.0, alpha=1.00, marker="*"),
}


# ---------------------------------------------------------------------------
# Exact time-resolved GPU & carbon emission sweep helpers
# ---------------------------------------------------------------------------


def _weighted_interval_profile(
    starts: list[float],
    ends: list[float],
    weights: list[float],
    t0: float,
    hours: float,
    bin_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact time-averaged weighted occupancy per bin over [t0, t0+hours]."""
    step_s = bin_minutes * 60.0
    n_bins = int(round(hours * 3600.0 / step_s))
    edges = t0 + np.arange(n_bins + 1, dtype=np.float64) * step_s
    midpoints = edges[:-1] + 0.5 * step_s
    if not starts:
        return midpoints, np.zeros(n_bins, dtype=np.float64)

    st_arr = np.asarray(starts, dtype=np.float64)
    et_arr = np.asarray(ends, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    times, inv = np.unique(np.r_[st_arr, et_arr], return_inverse=True)
    deltas = np.r_[w_arr, -w_arr]
    changes = np.bincount(inv, weights=deltas)
    occ = np.cumsum(changes)
    integral = np.r_[0.0, np.cumsum(occ[:-1] * np.diff(times))]
    idx = np.searchsorted(times, edges, side="right") - 1
    safe = np.maximum(idx, 0)
    vals = np.where(idx < 0, 0.0, integral[safe] + occ[safe] * (edges - times[safe]))
    avg_vals = np.maximum(0.0, np.diff(vals) / step_s)
    return midpoints, avg_vals


def compute_time_series(
    branch_starts: list[float],
    branch_ends: list[float],
    branch_factors: list[float],
    warm_starts: list[float],
    warm_ends: list[float],
    carbon,
    t0: float,
    hours: float = 36.0,
    bin_minutes: int = 30,
    gpu_power_watts: float = 600.0,
) -> dict[str, np.ndarray]:
    """Return 30-min running GPUs (total), exact cohort carbon rate (kg/h), and cumulative kg."""
    # 1. Total running GPUs (cohort + warm) on 30-min bins
    all_st = warm_starts + branch_starts
    all_et = warm_ends + branch_ends
    mid_30, running_gpus = _weighted_interval_profile(
        all_st, all_et, [1.0] * len(all_st), t0, hours, bin_minutes
    )

    # 2. Exact cohort carbon emissions integrated on 5-min sub-bins (matches IT-NO grid step)
    sub_min = 5
    mid_5, eff_gpus_5 = _weighted_interval_profile(
        branch_starts, branch_ends, branch_factors, t0, hours, sub_min
    )
    ci_5 = np.array([carbon.at(float(t), allow_wrap=True) for t in mid_5], dtype=np.float64)
    # kg CO2 per 5-min bin = eff_gpus * (watts/1000 kW) * (5/60 h) * (g/kWh / 1000)
    kg_5 = eff_gpus_5 * (gpu_power_watts / 1000.0) * (sub_min / 60.0) * (ci_5 / 1000.0)

    group = bin_minutes // sub_min
    kg_30 = kg_5.reshape(-1, group).sum(axis=1)
    rate_kg_per_hr = kg_30 / (bin_minutes / 60.0)
    cum_kg = np.cumsum(kg_30)
    ci_30 = np.array([carbon.at(float(t), allow_wrap=True) for t in mid_30], dtype=np.float64)

    return dict(
        timestamps=mid_30,
        hours=(mid_30 - t0) / 3600.0,
        running_gpus=running_gpus,
        carbon_rate_kg_h=rate_kg_per_hr,
        cumulative_carbon_kg=cum_kg,
        carbon_intensity=ci_30,
    )


def gpu_hour_weighted_qos(jobs, waits_map: dict[int, float]) -> float:
    num = 0.0
    den = 0.0
    for j in jobs:
        w = max(0.0, waits_map[j.job_id])
        qos = j.runtime / (w + j.runtime)
        weight = j.gpus * j.runtime
        num += weight * qos
        den += weight
    return float(num / max(den, 1e-9))


# ---------------------------------------------------------------------------
# Evaluation engine across all 10 algorithms & 4 days
# ---------------------------------------------------------------------------


def evaluate_all_on_day(
    bundle: dict,
    day: str,
    topology: dict,
    sched_sameday: EDRLScheduler,
    sched_mse_gen: EDRLScheduler,
    sched_huber: EDRLScheduler,
    weights_map: dict[str, list[float]],
) -> tuple[list[dict], dict[str, dict], dict[str, np.ndarray]]:
    """Run all 10 algorithms on `day` using unified `topology`."""
    t0 = timestamp(day)
    jobs, warm = case_jobs(bundle, day)
    carbon = bundle["carbon"]
    factors = np.asarray(topology["carbon_multipliers"], dtype=np.float64)
    node_counts = topology["node_counts"]
    boundaries = np.cumsum(node_counts)
    labels = {
        label: idx
        for idx, label in enumerate(topology.get("node_labels", bundle["node_labels"]))
    }

    # Precompute warm GPU intervals once (identical across all algorithms)
    def make_env(state_mode: str = "paper_ci") -> SchedulingEnv:
        return SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=bundle["capacity"],
            start=t0,
            arrivals_end=t0 + 86400.0,
            topology=topology,
            warm_jobs=warm,
            warm_bindings=bundle["allocations"],
            gpu_power_watts=600.0,
            power_mode="paper",
            state_mode=state_mode,
            allow_carbon_wrap=True,
        )

    ref_env = make_env("paper_ci")
    warm_st: list[float] = []
    warm_et: list[float] = []
    for vc in range(ref_env.num_vcs):
        for rel_end in ref_env._initial_releases[vc]:
            if rel_end > t0:
                warm_st.append(t0)
                warm_et.append(float(rel_end))

    rows: list[dict] = []
    series: dict[str, dict] = {}
    vc_energy_pct: dict[str, np.ndarray] = {}

    # 1. Historical Log
    hist_m, _ = historical_log_baseline(bundle, day, topology, gpu_power_watts=600.0, power_mode="paper")
    h_st: list[float] = []
    h_et: list[float] = []
    h_fac: list[float] = []
    h_waits: dict[int, float] = {}
    h_vc_e = np.zeros(len(factors), dtype=np.float64)
    for j in jobs:
        orig_nodes = bundle["allocations"].get(j.job_id, [])
        mapped = [labels[n] for n in orig_nodes if n in labels]
        if mapped:
            vc_ids = np.clip(np.searchsorted(boundaries, mapped, side="right"), 0, len(factors) - 1)
            fac = float(np.mean(factors[vc_ids]))
            e_job = j.gpus * j.runtime * 0.6 / 3600.0
            for v_id in vc_ids:
                h_vc_e[v_id] += e_job / len(vc_ids)
        else:
            fac = float(np.mean(factors))
            h_vc_e += (j.gpus * j.runtime * 0.6 / 3600.0) / len(factors)
        st = j.outcome.original_start
        et = j.outcome.original_end
        h_waits[j.job_id] = max(0.0, st - j.submit)
        for _ in range(j.gpus):
            h_st.append(st)
            h_et.append(et)
            h_fac.append(fac)

    hist_max_end = max([t0 + 86400.0, *(j.outcome.original_end for j in jobs)])
    rows.append(dict(
        day=day,
        algorithm="Historical Log",
        jobs=hist_m["jobs"],
        carbon_kg=hist_m["cohort_carbon_kg"],
        mean_qos=hist_m["mean_qos"],
        gpu_weighted_qos=gpu_hour_weighted_qos(jobs, h_waits),
        mean_wait_s=hist_m["mean_wait_seconds"],
        p95_wait_s=hist_m["p95_wait_seconds"],
        makespan_h=(hist_max_end - t0) / 3600.0,
        extrapolated=False,
    ))
    series["Historical Log"] = compute_time_series(
        h_st, h_et, h_fac, warm_st, warm_et, carbon, t0, hours=36.0, bin_minutes=30
    )
    vc_energy_pct["Historical Log"] = 100.0 * h_vc_e / max(h_vc_e.sum(), 1e-9)

    # 2–10. Simulated schedulers
    algo_specs = [
        ("FIFO (Earliest-Finish)", "paper_ci", Heuristic("earliest_finish")),
        ("Round-Robin", "paper_ci", Heuristic("round_robin")),
        ("Smart Heuristic (Cleanest-Idle)", "paper_ci", Heuristic("cleanest_idle")),
        ("Single-Day MSE (29-06)", "paper", ("sched", sched_sameday, weights_map["sameday_mse"])),
        ("Generalized MSE (May)", "paper_ci", ("sched", sched_mse_gen, weights_map["gen_mse"])),
        ("EDRL QoS-Focused (Huber)", "paper_ci", ("sched", sched_huber, weights_map["huber_qos"])),
        ("EDRL Balanced (Huber)", "paper_ci", ("sched", sched_huber, weights_map["huber_bal"])),
        ("EDRL Carbon-Focused (Huber)", "paper_ci", ("sched", sched_huber, weights_map["huber_ce"])),
        ("EDRL Equal-Weighted (Huber)", "paper_ci", ("sched", sched_huber, weights_map["huber_eq"])),
    ]

    for name, s_mode, spec in algo_specs:
        env = make_env(s_mode)
        if isinstance(spec, tuple) and spec[0] == "sched":
            _, sched, w = spec
            out = sched.schedule_day(env, weights=w, profile_hours=36.0)
            m = out["metrics"]
        else:
            m = rollout(env, spec)

        b_st: list[float] = []
        b_et: list[float] = []
        b_fac: list[float] = []
        vc_e = np.zeros(len(factors), dtype=np.float64)
        for j in jobs:
            vc = env.routes[j.job_id]
            vc_e[vc] += env.job_energy_kwh[j.job_id]
            fac = float(factors[vc])
            for _, _, st, et in env.vc_slot_assignments[j.job_id]:
                b_st.append(st)
                b_et.append(et)
                b_fac.append(fac)

        rows.append(dict(
            day=day,
            algorithm=name,
            jobs=m["jobs"],
            carbon_kg=m["cohort_carbon_kg"],
            mean_qos=m["mean_qos"],
            gpu_weighted_qos=gpu_hour_weighted_qos(jobs, env.waits),
            mean_wait_s=m["mean_wait_seconds"],
            p95_wait_s=m["p95_wait_seconds"],
            makespan_h=m["makespan_hours"],
            extrapolated=bool(m["carbon_extrapolated"]),
            waits_array=np.array([env.waits[j.job_id] for j in jobs], dtype=np.float64),
        ))
        series[name] = compute_time_series(
            b_st, b_et, b_fac, warm_st, warm_et, carbon, t0, hours=36.0, bin_minutes=30
        )
        vc_energy_pct[name] = 100.0 * vc_e / max(vc_e.sum(), 1e-9)

    # Store Historical waits array too (for heavy-day wait CDF)
    rows[0]["waits_array"] = np.array([h_waits[j.job_id] for j in jobs], dtype=np.float64)

    # Add relative comparison columns vs FIFO and Historical Log
    ef_row = next(r for r in rows if r["algorithm"] == "FIFO (Earliest-Finish)")
    h_row = rows[0]
    for r in rows:
        r["carbon_vs_fifo_pct"] = (r["carbon_kg"] / ef_row["carbon_kg"] - 1.0) * 100.0
        r["carbon_vs_hist_pct"] = (r["carbon_kg"] / h_row["carbon_kg"] - 1.0) * 100.0
        r["qos_per_co2_vs_fifo_pct"] = (
            (r["mean_qos"] / r["carbon_kg"]) / (ef_row["mean_qos"] / ef_row["carbon_kg"]) - 1.0
        ) * 100.0

    return rows, series, vc_energy_pct


# ---------------------------------------------------------------------------
# Table 2: Trained model parameter & hyperparameter comparison
# ---------------------------------------------------------------------------


def _count_params(model_path: Path) -> tuple[int, int]:
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    per_agent = sum(v.numel() for v in ck["agents"][0]["online"].values())
    total = sum(sum(v.numel() for v in a["online"].values()) for a in ck["agents"])
    return int(per_agent), int(total)


def build_model_comparison_table(weights_map: dict[str, list[float]]) -> list[dict]:
    specs = [
        (
            "Single-Day MSE (29-06)",
            ROOT / "results/case_june29_m3pro",
            "final_model.pt",
            weights_map["sameday_mse"],
            "1 day (2021-06-29, 2,223 jobs)",
            "Final iter 2,000 (same-day Pareto min carbon with QoS >= 0.90)",
            2000,
        ),
        (
            "Generalized MSE (May)",
            ROOT / "results/strict_may_overnight",
            "best_model.pt",
            weights_map["gen_mse"],
            "30 May days (123,815 jobs)",
            "June val score = QoS - (C / C_EF) = +0.0148 (before Iter 1800 MSE divergence)",
            400,
        ),
        (
            "EDRL QoS-Focused (Huber)",
            ROOT / "results/strict_may_stabilized_v2",
            "best_model.pt",
            weights_map["huber_qos"],
            "30 May days (123,815 jobs)",
            "June val score = +0.0066 (Iter 2500); highest-QoS Pareto point on June",
            2500,
        ),
        (
            "EDRL Balanced (Huber)",
            ROOT / "results/strict_may_stabilized_v2",
            "best_model.pt",
            weights_map["huber_bal"],
            "30 May days (123,815 jobs)",
            "June val score = +0.0066 (Iter 2500); knee Pareto point (QoS >= 0.98 floor)",
            2500,
        ),
        (
            "EDRL Carbon-Focused (Huber)",
            ROOT / "results/strict_may_stabilized_v2",
            "best_model.pt",
            weights_map["huber_ce"],
            "30 May days (123,815 jobs)",
            "June val score = +0.0066 (Iter 2500); lowest-carbon Pareto point (QoS >= 0.90 floor)",
            2500,
        ),
        (
            "EDRL Equal-Weighted (Huber)",
            ROOT / "results/strict_may_stabilized_v2",
            "best_model.pt",
            weights_map["huber_eq"],
            "30 May days (123,815 jobs)",
            "June val score = +0.0066 (Iter 2500); equal voting W=[0.33,0.33,0.33]",
            2500,
        ),
    ]

    table = []
    for name, run_dir, fname, w, train_data, criterion, best_it in specs:
        cfg = json.loads((run_dir / "configuration.json").read_text())
        status_path = run_dir / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        total_iters = max(int(cfg["iterations"]), int(status.get("max_iterations", 0)), int(best_it))
        per_a, tot_p = _count_params(run_dir / fname)
        loss = cfg.get("loss_type", "mse")
        if loss == "huber":
            loss_str = f"Huber (delta={cfg.get('huber_delta', 1.0)})"
        else:
            loss_str = "MSE"
        table.append(dict(
            model=name,
            checkpoint=f"{run_dir.name}/{fname}",
            training_data=train_data,
            loss_function=loss_str,
            layer_norm=bool(cfg.get("layer_norm", False)),
            gamma=cfg["gamma"],
            learning_rate=cfg["learning_rate"],
            tau=cfg["tau"],
            batch_size=cfg["batch_size"],
            replay_capacity=cfg["replay_capacity"],
            state_mode=cfg.get("state_mode", "paper"),
            hidden_heads=f"{cfg['hidden']} / {cfg['heads']}",
            params_per_agent=per_a,
            total_ensemble_params=tot_p,
            base_preferences=str(cfg["preferences"]),
            ensemble_weights=str([round(x, 2) for x in w]),
            total_iterations=total_iters,
            best_iteration=best_it,
            selection_metric=criterion,
        ))
    return table


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _plot_2x2_timeseries(
    all_series: dict[str, dict[str, dict]],
    y_key: str,
    y_label: str,
    suptitle: str,
    out_path: Path,
    overlay_ci: bool = False,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    algos = list(ALGO_STYLES.keys())
    handles, labels = None, None

    for idx, (day, title) in enumerate(STUDY_DAYS):
        ax = axes[idx // 2, idx % 2]
        s_day = all_series[day]
        ts_dt = [datetime.fromtimestamp(t, tz=timezone.utc) for t in s_day["FIFO (Earliest-Finish)"]["timestamps"]]

        for algo in algos:
            st = ALGO_STYLES[algo]
            ax.plot(
                ts_dt,
                s_day[algo][y_key],
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                alpha=st["alpha"],
                label=algo,
            )

        if overlay_ci:
            ax2 = ax.twinx()
            ci = s_day["FIFO (Earliest-Finish)"]["carbon_intensity"]
            ax2.fill_between(ts_dt, ci.min() * 0.95, ci, color="#6b8e23", alpha=0.08)
            ax2.plot(ts_dt, ci, color="#6b8e23", linewidth=1.1, alpha=0.55, linestyle="--")
            if idx % 2 == 1:
                ax2.set_ylabel("Grid CI (gCO2/kWh)", color="#556b2f", fontsize=8.5)
            ax2.tick_params(axis="y", colors="#556b2f", labelsize=8)

        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(y_label)
        ax.set_xlabel("Time (UTC, 36-Hour Window)")
        ax.xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
        plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8)
        ax.grid(True, alpha=0.22)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=8.3,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(suptitle, y=0.985, fontsize=13)
    fig.tight_layout(rect=[0, 0.085, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_per_day_detail(
    day: str,
    title: str,
    s_day: dict[str, dict],
    out_dir: Path,
) -> None:
    """Clean 3-row single-day comparison: Running GPUs, Carbon Rate, Cumulative Carbon."""
    algos = list(ALGO_STYLES.keys())
    ts_dt = [datetime.fromtimestamp(t, tz=timezone.utc) for t in s_day["FIFO (Earliest-Finish)"]["timestamps"]]
    ci = s_day["FIFO (Earliest-Finish)"]["carbon_intensity"]

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.2), sharex=True)
    panels = [
        (0, "running_gpus", "Running GPUs (Total)", False),
        (1, "carbon_rate_kg_h", "Cohort Carbon Rate (kgCO2 / hr)", True),
        (2, "cumulative_carbon_kg", "Cumulative Cohort Carbon (kgCO2)", False),
    ]
    for row_i, key, ylabel, show_ci in panels:
        ax = axes[row_i]
        for algo in algos:
            st = ALGO_STYLES[algo]
            ax.plot(ts_dt, s_day[algo][key], color=st["color"], linestyle=st["ls"], linewidth=st["lw"], alpha=st["alpha"], label=algo)
        if show_ci:
            ax2 = ax.twinx()
            ax2.plot(ts_dt, ci, color="#6b8e23", lw=1.2, ls="--", alpha=0.6)
            ax2.set_ylabel("Grid CI (gCO2/kWh)", color="#556b2f", fontsize=8.5)
            ax2.tick_params(axis="y", colors="#556b2f", labelsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.22)

    axes[2].set_xlabel("Time (UTC, 36-Hour Window)")
    axes[2].xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
    plt.setp(axes[2].get_xticklabels(), rotation=25, ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"Detailed 36-Hour Algorithm Comparison — {title}", y=0.99, fontsize=12)
    fig.tight_layout(rect=[0, 0.075, 1, 0.965])
    fig.savefig(out_dir / f"detail_{day}.png", dpi=300)
    plt.close(fig)


def plot_vc_routing_breakdown(
    all_vc_pct: dict[str, dict[str, np.ndarray]],
    factors: np.ndarray,
    out_path: Path,
) -> None:
    """Stacked horizontal bar chart of energy share by VC (sorted cleanest -> dirtiest)."""
    order = np.argsort(factors)
    vc_colors = plt.cm.RdYlGn_r(np.linspace(0.08, 0.92, len(factors)))
    algos = list(ALGO_STYLES.keys())

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
    for idx, (day, title) in enumerate(STUDY_DAYS):
        ax = axes[idx // 2, idx % 2]
        y_pos = np.arange(len(algos))
        left = np.zeros(len(algos))
        for rank, vc_id in enumerate(order):
            vals = np.array([all_vc_pct[day][a][vc_id] for a in algos])
            ax.barh(
                y_pos,
                vals,
                left=left,
                color=vc_colors[rank],
                edgecolor="white",
                linewidth=0.4,
                label=f"VC {vc_id} ({factors[vc_id]:.3f})" if idx == 0 else None,
            )
            left += vals
        ax.set_yticks(y_pos)
        ax.set_yticklabels(algos, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of Job Energy Routed (%)  [Green = Cleanest VC, Red = Dirtiest VC]")
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, axis="x", alpha=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Spatial Routing Breakdown: Share of Workload Energy Sent to Each Virtual Cluster", y=0.985, fontsize=13)
    fig.tight_layout(rect=[0, 0.075, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_tradeoff_scatter(all_rows: dict[str, list[dict]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    handles, labels = None, None
    for idx, (day, title) in enumerate(STUDY_DAYS):
        ax = axes[idx // 2, idx % 2]
        for r in all_rows[day]:
            algo = r["algorithm"]
            st = ALGO_STYLES[algo]
            ax.scatter(
                [r["carbon_kg"]],
                [r["mean_qos"]],
                color=st["color"],
                marker=st["marker"],
                s=95 if "EDRL" in algo else 80,
                edgecolors="black",
                linewidths=0.5,
                zorder=6 if "EDRL" in algo else 5,
                label=algo,
            )
        ax.invert_xaxis()
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Total Cohort Carbon Emission (kgCO2)  [Lower is better ->]")
        ax.set_ylabel("Average QoS  [Higher is better]")
        ax.grid(True, alpha=0.25)
        if handles is None:
            handles, labels = ax.get_legend_handles_labels()

    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.3, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Carbon vs. QoS Trade-Off Across All 10 Algorithms (4 Congestion Regimes)", y=0.985, fontsize=13)
    fig.tight_layout(rect=[0, 0.085, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_heavy_wait_cdf(heavy_rows: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for r in heavy_rows:
        algo = r["algorithm"]
        st = ALGO_STYLES[algo]
        w = np.sort(r["waits_array"]) / 3600.0
        cdf = np.arange(1, len(w) + 1) / len(w)
        ax1.plot(w, cdf, color=st["color"], ls=st["ls"], lw=st["lw"], label=algo)
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Job Wait Time (hours)")
    ax1.set_ylabel("Fraction of Jobs Started (CDF)")
    ax1.set_title("Wait-Time CDF on Heavy Congestion (2021-07-08)")
    ax1.grid(True, alpha=0.25)

    algos = [r["algorithm"] for r in heavy_rows]
    means = [r["mean_wait_s"] / 3600.0 for r in heavy_rows]
    p95s = [r["p95_wait_s"] / 3600.0 for r in heavy_rows]
    y = np.arange(len(algos))
    ax2.barh(y - 0.18, means, height=0.35, color="#2563eb", label="Mean Wait (hr)")
    ax2.barh(y + 0.18, p95s, height=0.35, color="#f97316", alpha=0.85, label="P95 Wait (hr)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(algos, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Wait Time (hours)")
    ax2.set_title("Mean & P95 Wait Time (2021-07-08)")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, axis="x", alpha=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Queue Latency & Head-of-Line Blocking Analysis — Heavy Congestion Day (2021-07-08)", y=0.99, fontsize=12)
    fig.tight_layout(rect=[0, 0.12, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Export CSVs & Formatted Markdown Report
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})


def build_pooled_rows(all_rows: dict[str, list[dict]]) -> list[dict]:
    algos = list(ALGO_STYLES.keys())
    pooled = []
    for algo in algos:
        ds = [next(r for r in all_rows[day] if r["algorithm"] == algo) for day, _ in STUDY_DAYS]
        tot_jobs = sum(r["jobs"] for r in ds)
        tot_ce = sum(r["carbon_kg"] for r in ds)
        mean_qos = sum(r["mean_qos"] * r["jobs"] for r in ds) / tot_jobs
        gpu_qos = sum(r["gpu_weighted_qos"] * r["jobs"] for r in ds) / tot_jobs
        mean_wait = sum(r["mean_wait_s"] * r["jobs"] for r in ds) / tot_jobs
        max_mk = max(r["makespan_h"] for r in ds)
        any_ext = any(r["extrapolated"] for r in ds)
        pooled.append(dict(
            algorithm=algo,
            jobs=tot_jobs,
            carbon_kg=tot_ce,
            mean_qos=mean_qos,
            gpu_weighted_qos=gpu_qos,
            mean_wait_s=mean_wait,
            max_makespan_h=max_mk,
            extrapolated=any_ext,
        ))
    ef = next(r for r in pooled if r["algorithm"] == "FIFO (Earliest-Finish)")
    hl = pooled[0]
    for r in pooled:
        r["carbon_vs_fifo_pct"] = (r["carbon_kg"] / ef["carbon_kg"] - 1.0) * 100.0
        r["carbon_vs_hist_pct"] = (r["carbon_kg"] / hl["carbon_kg"] - 1.0) * 100.0
        r["qos_per_co2_vs_fifo_pct"] = (
            (r["mean_qos"] / r["carbon_kg"]) / (ef["mean_qos"] / ef["carbon_kg"]) - 1.0
        ) * 100.0
    return pooled


def write_markdown_report(
    out_path: Path,
    all_rows: dict[str, list[dict]],
    pooled_rows: list[dict],
    model_table: list[dict],
) -> None:
    lines = [
        "# Broader 4-Day, 10-Algorithm Comparison Report",
        "",
        "All 10 algorithms were evaluated on the **exact same unified May topology** "
        "(`vc_gpus = [1024, 412, 412, 412, 412, 412, 412, 408]`, `carbon_multipliers = "
        "[1.127, 1.054, 1.008, 1.003, 1.163, 1.183, 1.121, 1.146]`) across 4 congestion regimes "
        "(`12,024` total jobs; **`carbon_extrapolated = False`** on every algorithm & day).",
        "",
        "*(Note: `Single-Day MSE (29-06)` saw `2021-06-29` during training and was originally trained on `[488×8]` VCs; all other days are 100% unseen for every model.)*",
        "",
        "---",
        "",
        "## Table 1A — Pooled 4-Day Summary (12,024 Jobs Total)",
        "",
        "| Algorithm | Carbon (kg CO₂) | vs FIFO | vs Hist | Mean QoS | GPU-Wt QoS | QoS/CO₂ vs FIFO | Mean Wait (s) | Max Makespan (h) | Ext? |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in pooled_rows:
        lines.append(
            f"| {r['algorithm']} | {r['carbon_kg']:,.2f} | {r['carbon_vs_fifo_pct']:+.2f}% | "
            f"{r['carbon_vs_hist_pct']:+.2f}% | {r['mean_qos']:.4f} | {r['gpu_weighted_qos']:.4f} | "
            f"{r['qos_per_co2_vs_fifo_pct']:+.2f}% | {r['mean_wait_s']:,.1f} | {r['max_makespan_h']:.1f} | "
            f"{'Yes' if r['extrapolated'] else 'No'} |"
        )

    lines.extend(["", "---", "", "## Table 1B — Per-Day Breakdown (All 4 Regimes)"])
    for day, title in STUDY_DAYS:
        lines.extend([
            "",
            f"### {title}",
            "",
            "| Algorithm | Carbon (kg CO₂) | vs FIFO | vs Hist | Mean QoS | GPU-Wt QoS | QoS/CO₂ vs FIFO | Mean Wait (s) | P95 Wait (s) | Makespan (h) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in all_rows[day]:
            tag = " *(in-sample)*" if (day == "2021-06-29" and r["algorithm"] == "Single-Day MSE (29-06)") else ""
            lines.append(
                f"| {r['algorithm']}{tag} | {r['carbon_kg']:,.2f} | {r['carbon_vs_fifo_pct']:+.2f}% | "
                f"{r['carbon_vs_hist_pct']:+.2f}% | {r['mean_qos']:.4f} | {r['gpu_weighted_qos']:.4f} | "
                f"{r['qos_per_co2_vs_fifo_pct']:+.2f}% | {r['mean_wait_s']:,.1f} | {r['p95_wait_s']:,.1f} | {r['makespan_h']:.1f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## Table 2 — Trained Model Architecture, Hyperparameters & Selection Criteria",
        "",
        "| Model | Loss | LayerNorm | γ | LR | τ | State Mode | Hidden / Heads | Params (Per Agent / Total) | Base λ Preferences | Eval Weights W | Train Data | Best Iter / Total | Best-Performance Criterion |",
        "|---|---|:---:|---:|---:|---:|---|---|---:|---|---|---|---:|---|",
    ])
    for m in model_table:
        lines.append(
            f"| {m['model']} | {m['loss_function']} | {'Yes' if m['layer_norm'] else 'No'} | "
            f"{m['gamma']} | {m['learning_rate']} | {m['tau']} | `{m['state_mode']}` | "
            f"`{m['hidden_heads']}` | {m['params_per_agent']:,} / {m['total_ensemble_params']:,} | "
            f"`{m['base_preferences']}` | `{m['ensemble_weights']}` | {m['training_data']} | "
            f"{m['best_iteration']} / {m['total_iterations']} | {m['selection_metric']} |"
        )

    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    out_dir = ROOT / "results/broader_analysis"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Unified topology from stabilized v2 model
    topology = json.loads((ROOT / "results/strict_may_stabilized_v2/topology.json").read_text())
    factors = np.asarray(topology["carbon_multipliers"], dtype=np.float64)

    bundle = load_dataset(ROOT, gpus_per_node=4, gpu_filter="requested_only", use_cache=True)

    # Load all 3 distinct trained checkpoints
    sched_sameday = EDRLScheduler.load(ROOT / "results/case_june29_m3pro/final_model.pt", device="cpu")
    sched_mse_gen = EDRLScheduler.load(ROOT / "results/strict_may_overnight/best_model.pt", device="cpu")
    sched_huber = EDRLScheduler.load(ROOT / "results/strict_may_stabilized_v2/best_model.pt", device="cpu")

    # Frozen / best ensemble weights from each model's own evaluation report
    r29 = json.loads((ROOT / "results/case_june29_m3pro/evaluation_report.json").read_text())["2021-06-29"]
    f_mse = json.loads((ROOT / "results/strict_may_overnight/frozen_validation.json").read_text())
    f_hub = json.loads((ROOT / "results/strict_may_stabilized_v2/frozen_validation.json").read_text())

    weights_map = dict(
        sameday_mse=list(r29["carbon_focused"]["ensemble_weights"]),
        gen_mse=list(f_mse["selected_weights"]["edrl_qos_focused"]),
        huber_qos=list(f_hub["selected_weights"]["edrl_qos_focused"]),
        huber_bal=list(f_hub["selected_weights"]["edrl_balanced"]),
        huber_ce=list(f_hub["selected_weights"]["edrl_carbon_focused"]),
        huber_eq=list(f_hub["selected_weights"]["edrl_equal"]),
    )

    all_rows: dict[str, list[dict]] = {}
    all_series: dict[str, dict[str, dict]] = {}
    all_vc_pct: dict[str, dict[str, np.ndarray]] = {}

    for day, title in STUDY_DAYS:
        print(f"Evaluating 10 algorithms on {title}...", flush=True)
        rows, series, vc_pct = evaluate_all_on_day(
            bundle, day, topology, sched_sameday, sched_mse_gen, sched_huber, weights_map
        )
        all_rows[day] = rows
        all_series[day] = series
        all_vc_pct[day] = vc_pct
        _plot_per_day_detail(day, title, series, plots_dir)

    pooled_rows = build_pooled_rows(all_rows)
    model_table = build_model_comparison_table(weights_map)

    # Write CSV tables
    flat_rows = [r for day, _ in STUDY_DAYS for r in all_rows[day]]
    write_csv(
        out_dir / "table1_per_day.csv",
        flat_rows,
        [
            "day", "algorithm", "jobs", "carbon_kg", "carbon_vs_fifo_pct",
            "carbon_vs_hist_pct", "mean_qos", "gpu_weighted_qos",
            "qos_per_co2_vs_fifo_pct", "mean_wait_s", "p95_wait_s",
            "makespan_h", "extrapolated",
        ],
    )
    write_csv(
        out_dir / "table1_pooled.csv",
        pooled_rows,
        [
            "algorithm", "jobs", "carbon_kg", "carbon_vs_fifo_pct",
            "carbon_vs_hist_pct", "mean_qos", "gpu_weighted_qos",
            "qos_per_co2_vs_fifo_pct", "mean_wait_s", "max_makespan_h", "extrapolated",
        ],
    )
    write_csv(out_dir / "table2_models.csv", model_table, list(model_table[0].keys()))
    write_markdown_report(out_dir / "comparison_report.md", all_rows, pooled_rows, model_table)

    # Generate multi-day comparison plots
    _plot_2x2_timeseries(
        all_series,
        "running_gpus",
        "Number of Running GPUs",
        "Running GPUs Over Time — All 10 Algorithms Across 4 Congestion Regimes",
        plots_dir / "running_gpus_all_days.png",
        overlay_ci=False,
    )
    _plot_2x2_timeseries(
        all_series,
        "carbon_rate_kg_h",
        "Cohort Carbon Rate (kgCO2 / hr)",
        "Instantaneous Carbon Emission Rate Over Time — All 10 Algorithms (with Grid CI)",
        plots_dir / "carbon_rate_all_days.png",
        overlay_ci=True,
    )
    _plot_2x2_timeseries(
        all_series,
        "cumulative_carbon_kg",
        "Cumulative Cohort Carbon (kgCO2)",
        "Cumulative Carbon Emissions Over Time — All 10 Algorithms",
        plots_dir / "cumulative_carbon_all_days.png",
        overlay_ci=False,
    )
    plot_vc_routing_breakdown(all_vc_pct, factors, plots_dir / "vc_routing_breakdown.png")
    plot_tradeoff_scatter(all_rows, plots_dir / "tradeoff_scatter_all_days.png")
    plot_heavy_wait_cdf(all_rows["2021-07-08"], plots_dir / "wait_time_cdf_heavy_july08.png")

    print(f"\nDONE! Saved tables & plots to {out_dir}")


if __name__ == "__main__":
    main()
