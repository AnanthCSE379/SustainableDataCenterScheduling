"""Generate publication-grade IEEE-style paper figures STRICTLY from the
full-month May-trained `strict_may_stabilized_v2` model (zero model mixing).

Produces exact x/y axis reproductions of Figs. 3, 4, 5, and 6 (plus explicit
Fig. 4b MSE-vs-Stabilized stability ablation) into `results/paper_figures/`.

Usage:
    python3 generate_paper_figures.py
    python3 generate_paper_figures.py --multiday-run results/strict_may_stabilized_v2
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.dates import DateFormatter
import matplotlib.pyplot as plt
import numpy as np

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler, Heuristic, rollout



def smooth(vals, window: int = 25) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return arr
    k = min(window, len(arr))
    if k % 2 == 0:
        k = max(1, k - 1)
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def make_fig3(carbon, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    hours = np.linspace(0.0, 24.0, 289)
    for day, color, ls, lbl in [
        ("2021-06-29", "#5f8c31", "-", "2021-06-29 (Unseen June Mild, 14% util)"),
        ("2021-07-17", "#16a34a", "-.", "2021-07-17 (Unseen July Light, 12% util)"),
        ("2021-07-14", "#d97706", ":", "2021-07-14 (Unseen July Moderate, 54% util)"),
        ("2021-07-08", "#2b6cb0", "--", "2021-07-08 (Unseen July Heavy, 100% peak)"),
    ]:
        t0 = timestamp(day)
        ci = np.array([carbon.at(t0 + h * 3600.0, allow_wrap=True) for h in hours])
        ax.plot(hours, ci, color=color, linestyle=ls, linewidth=1.6, label=lbl)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("time (hour)")
    ax.set_ylabel("Carbon Intensity (gCO2/kWh)")
    ax.set_title("Fig. 3. Electricity Grid Carbon Intensity Curves (IT-NO)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_carbon_intensity.png", dpi=300)
    plt.close(fig)


def make_fig4(multiday_run: Path, out_dir: Path) -> None:
    """100% May-trained stabilized model: May training (left) + June Val (right)."""
    th = json.loads((multiday_run / "training_history.json").read_text())
    hval = json.loads((multiday_run / "validation_history.json").read_text())
    ev = json.loads((multiday_run / "evaluation_report.json").read_text())["validation"]
    val_jobs = int(ev["pooled_baselines"]["earliest_finish"]["jobs"])
    best_iter = max(hval, key=lambda r: r["val_score"])["iteration"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.2))

    its = np.array([r["iteration"] for r in th])
    cratio = np.array([r["carbon_ratio_vs_ef"] for r in th])
    tqos = np.array([r["mean_qos"] for r in th])

    axes[0, 0].plot(its, cratio, color="#1f77b4", alpha=0.35, linewidth=0.7, label="Raw Data")
    axes[0, 0].plot(its, smooth(cratio, 41), color="#ff7f0e", linewidth=1.8, label="Smoothed Data")
    axes[0, 0].axhline(1.0, color="gray", linestyle=":", linewidth=1.0, label="Earliest-Finish Ref (1.0)")
    axes[0, 0].set_title("May Multi-Day Training — Carbon Ratio vs. EF")
    axes[0, 0].set_xlabel("Iteration number")
    axes[0, 0].set_ylabel("Carbon / EF Carbon [lower is better]")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[0, 0].grid(True, alpha=0.25)

    axes[1, 0].plot(its, tqos, color="#1f77b4", alpha=0.35, linewidth=0.7, label="Raw Data")
    axes[1, 0].plot(its, smooth(tqos, 41), color="#ff7f0e", linewidth=1.8, label="Smoothed Data")
    axes[1, 0].set_title("May Multi-Day Training — Average QoS")
    axes[1, 0].set_xlabel("Iteration number")
    axes[1, 0].set_ylabel("Reward value (Average QoS)")
    axes[1, 0].set_ylim(0.35, 1.03)
    axes[1, 0].legend(loc="lower right", fontsize=8)
    axes[1, 0].grid(True, alpha=0.25)

    vit = np.array([r["iteration"] for r in hval])
    vce = np.array([r["pooled_carbon_kg"] / max(val_jobs, 1) for r in hval])
    vq = np.array([r["pooled_mean_qos"] for r in hval])

    axes[0, 1].plot(vit, vce, color="#1f77b4", alpha=0.55, linewidth=1.0, marker="o", markersize=3, label="June Val Raw")
    axes[0, 1].plot(vit, smooth(vce, 5), color="#ff7f0e", linewidth=1.8, label="Smoothed Data")
    axes[0, 1].axvline(best_iter, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"Selected Best (Iter {best_iter})")
    axes[0, 1].set_title("Unseen June Validation — Carbon Emission per Job")
    axes[0, 1].set_xlabel("Iteration number")
    axes[0, 1].set_ylabel("Reward value (kgCO2 / job)")
    axes[0, 1].legend(loc="upper right", fontsize=8)
    axes[0, 1].grid(True, alpha=0.25)

    axes[1, 1].plot(vit, vq, color="#1f77b4", alpha=0.55, linewidth=1.0, marker="o", markersize=3, label="June Val Raw")
    axes[1, 1].plot(vit, smooth(vq, 5), color="#ff7f0e", linewidth=1.8, label="Smoothed Data")
    axes[1, 1].axvline(best_iter, color="#2ca02c", linestyle="--", linewidth=1.3, label=f"Selected Best (Iter {best_iter})")
    axes[1, 1].set_title("Unseen June Validation — Average QoS")
    axes[1, 1].set_xlabel("Iteration number")
    axes[1, 1].set_ylabel("Reward value (Average QoS)")
    axes[1, 1].set_ylim(0.85, 1.01)
    axes[1, 1].legend(loc="lower left", fontsize=8)
    axes[1, 1].grid(True, alpha=0.25)

    fig.suptitle("Fig. 4. Stabilized EDRL Convergence (May Training & Unseen June Validation)", y=0.995, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_convergence.png", dpi=300)
    plt.close(fig)


def make_fig4b(mse_run: Path, stabilized_run: Path, out_dir: Path) -> None:
    th_stb = json.loads((stabilized_run / "training_history.json").read_text())
    max_it = int(th_stb[-1]["iteration"])
    th_mse = [
        r for r in json.loads((mse_run / "training_history.json").read_text())
        if int(r["iteration"]) <= max_it
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.2), sharex="col")
    for col, th, title in [
        (0, th_mse, "Baseline Paper MSE (γ=0.99, lr=2e-4, No LN)"),
        (1, th_stb, "Stabilized v2 (Huber δ=10, LN, γ=0.95, lr=1e-4)"),
    ]:
        its = np.array([r["iteration"] for r in th])
        qos = np.array([r["mean_qos"] for r in th])
        loss_vals = np.array([
            np.mean([x for x in r["mean_losses"] if x is not None])
            if any(x is not None for x in r["mean_losses"])
            else np.nan
            for r in th
        ])
        axes[0, col].plot(its, qos, color="#1f77b4", alpha=0.35, linewidth=0.7, label="Raw QoS")
        axes[0, col].plot(its, smooth(qos, 41), color="#ff7f0e", linewidth=1.8, label="Smoothed QoS")
        axes[0, col].set_title(title)
        axes[0, col].set_ylim(0.05, 1.03)
        if col == 0:
            axes[0, col].set_ylabel("Training Average QoS")
            axes[0, col].axvline(1800, color="#d62728", linestyle="--", linewidth=1.2, label="Q-Divergence (~Iter 1800)")
        axes[0, col].legend(loc="lower left", fontsize=8)
        axes[0, col].grid(True, alpha=0.25)

        valid = np.isfinite(loss_vals) & (loss_vals > 0)
        axes[1, col].semilogy(
            its[valid],
            loss_vals[valid],
            color="#2ca02c" if col == 1 else "#d62728",
            alpha=0.65,
            linewidth=0.9,
        )
        axes[1, col].set_xlabel("Iteration number (May Multi-Day Training)")
        axes[1, col].set_ylim(1e-2, 1e8)
        if col == 0:
            axes[1, col].set_ylabel("Mean TD Loss (log scale)")
        axes[1, col].grid(True, which="both", alpha=0.22)

    fig.suptitle("Fig. 4b. Multi-Day D3QN Stability Ablation: MSE Q-Divergence vs. Stabilized Package", y=0.995, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4b_stability_ablation.png", dpi=300)
    plt.close(fig)


def make_fig5(
    bundle: dict,
    day: str,
    model_path: Path,
    w_qos: list[float],
    w_ce: list[float],
    regime_label: str,
    out_path: Path,
) -> None:
    sched = EDRLScheduler.load(model_path, device="cpu")
    top = sched.topology
    n_vcs = len(top["node_counts"])
    state_mode = "paper_ci" if sched.agents[0].state_dim == (3 + n_vcs + 1) else "paper"
    t0 = timestamp(day)
    jobs, warm = case_jobs(bundle, day)
    carbon = bundle["carbon"]

    def make_env():
        return SchedulingEnv(
            jobs,
            carbon,
            bundle["capacity"],
            t0,
            arrivals_end=t0 + 86400.0,
            topology=top,
            warm_jobs=warm,
            warm_bindings=bundle["allocations"],
            gpu_power_watts=600.0,
            power_mode="paper",
            state_mode=state_mode,
            allow_carbon_wrap=True,
        )

    env_b = make_env()
    rollout(env_b, Heuristic("earliest_finish"))
    base_prof = env_b.running_gpu_profile(hours=36.0, bin_minutes=30)

    prof_q = sched.schedule_day(make_env(), weights=w_qos, profile_hours=36.0)["profile"]
    prof_c = sched.schedule_day(make_env(), weights=w_ce, profile_hours=36.0)["profile"]

    ts_dt = [datetime.fromtimestamp(t, tz=timezone.utc) for t in base_prof["timestamps"]]
    ci_factor = base_prof["carbon_intensity"] / max(float(np.mean(base_prof["carbon_intensity"])), 1e-6)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), sharex="col")
    specs = [
        (0, prof_q, "QoS as main objective", "(a)", "(c)"),
        (1, prof_c, "Carbon emission as main objective", "(b)", "(d)"),
    ]
    for col, prof, title, tag_top, tag_bot in specs:
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.step(ts_dt, base_prof["running_gpus"], where="post", color="#1f77b4", linewidth=1.3, label="Base (Earliest-Finish)")
        ax_top.step(ts_dt, prof["running_gpus"], where="post", color="#ff7f0e", linewidth=1.3, label="RL method (Stabilized v2)")
        ax_top.set_title(title)
        if col == 0:
            ax_top.set_ylabel("Number of running GPUs")
        ax_top.legend(loc="upper right")
        ax_top.grid(True, alpha=0.22)
        ax_top.text(0.5, -0.10, tag_top, transform=ax_top.transAxes, ha="center", va="top", fontsize=9.5)

        diff_kwh = (prof["running_gpus"] - base_prof["running_gpus"]) * 0.3
        ax_bot.bar(ts_dt, diff_kwh, width=0.018, color="#7ab8b2", alpha=0.85)
        ax_bot.axhline(0.0, color="black", linewidth=0.7)
        if col == 0:
            ax_bot.set_ylabel("Energy consumption difference (kWh)", color="#2f6f6a")
        ax_bot.set_xlabel(f"Time\n{tag_bot}", labelpad=6)
        ax_bot.xaxis.set_major_formatter(DateFormatter("%m-%d %H:%M"))
        plt.setp(ax_bot.get_xticklabels(), rotation=30, ha="right")
        ax_bot.grid(True, alpha=0.2)

        ax_r = ax_bot.twinx()
        ax_r.plot(ts_dt, ci_factor, color="#6b8e23", linewidth=1.5)
        if col == 1:
            ax_r.set_ylabel("Carbon Intensity factor", color="#556b2f")

    fig.suptitle(f"Fig. 5. Data Center Scheduling Results — {day} ({regime_label}, 36-Hour Window)", y=0.99, fontsize=12)
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_fig6(multiday_run: Path, out_dir: Path) -> None:
    """100% May-trained stabilized model: June Val (a), July Test (b), Clean 4-Day July (c)."""
    rval = json.loads((multiday_run / "evaluation_report.json").read_text())["validation"]
    rtst = json.loads((multiday_run / "test_report.json").read_text())
    hval = json.loads((multiday_run / "validation_history.json").read_text())
    best_iter = max(hval, key=lambda r: r["val_score"])["iteration"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))

    # Panel (a): Unseen June Validation (5 days, 24,069 jobs)
    ax = axes[0]
    pts = sorted(rval["pooled_pareto_front"], key=lambda r: r["cohort_carbon_kg"], reverse=True)
    ax.plot([p["cohort_carbon_kg"] for p in pts], [p["mean_qos"] for p in pts], marker="o", markersize=4, linewidth=1.6, color="#1f77b4", label=f"EDRL Stabilized v2 (Iter {best_iter})")
    pb = rval["pooled_baselines"]
    for name, col in [("historical_log", "#d62728"), ("earliest_finish", "#ff7f0e"), ("round_robin", "#9467bd"), ("cleanest_idle", "#2ca02c")]:
        ax.scatter([pb[name]["cohort_carbon_kg"]], [pb[name]["mean_qos"]], marker="X", s=80, color=col, zorder=6, label=name.replace("_", " ").title())
    ax.invert_xaxis()
    ax.set_title("Unseen June Val (5 days, 24k jobs)")
    ax.set_xlabel("Total Carbon Emission (kgCO2)\n(a)", labelpad=6)
    ax.set_ylabel("Average QoS")
    ax.set_ylim(0.76, 1.02)
    ax.legend(loc="lower right", fontsize=7.5)
    ax.grid(True, alpha=0.25)

    # Panel (b): Clean 4-Day Unseen July (zero extrapolation on all policies)
    clean_days = ["2021-07-08", "2021-07-11", "2021-07-14", "2021-07-17"]
    ax = axes[1]
    ed_clean = []
    for k in ["edrl_qos_focused", "edrl_equal", "edrl_balanced", "edrl_carbon_focused"]:
        rows = [rtst["per_day_edrl"][d][k] for d in clean_days]
        jobs = sum(r["jobs"] for r in rows)
        ed_clean.append(dict(
            cohort_carbon_kg=sum(r["cohort_carbon_kg"] for r in rows),
            mean_qos=sum(r["mean_qos"] * r["jobs"] for r in rows) / jobs,
        ))
    ax.scatter([p["cohort_carbon_kg"] for p in ed_clean], [p["mean_qos"] for p in ed_clean], s=55, color="#1f77b4", zorder=6, label="EDRL Frozen Points")
    nd = []
    best_q = -1.0
    for p in sorted(ed_clean, key=lambda r: r["cohort_carbon_kg"]):
        if p["mean_qos"] > best_q:
            nd.append(p)
            best_q = p["mean_qos"]
    ax.plot([p["cohort_carbon_kg"] for p in nd], [p["mean_qos"] for p in nd], linewidth=1.6, color="#1f77b4")
    for name, col in [("historical_log", "#d62728"), ("earliest_finish", "#ff7f0e"), ("round_robin", "#9467bd"), ("cleanest_idle", "#2ca02c")]:
        rows = [rtst["per_day_baselines"][d][name] for d in clean_days]
        jobs = sum(r["jobs"] for r in rows)
        ce = sum(r["cohort_carbon_kg"] for r in rows)
        qos = sum(r["mean_qos"] * r["jobs"] for r in rows) / jobs
        ax.scatter([ce], [qos], marker="X", s=80, color=col, zorder=6, label=name.replace("_", " ").title())
    ax.invert_xaxis()
    ax.set_title("Unseen July Test (4 clean days, ext=False)")
    ax.set_xlabel("Total Carbon Emission (kgCO2)\n(b)", labelpad=6)
    ax.set_ylabel("Average QoS")
    ax.set_ylim(0.36, 0.85)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(True, alpha=0.25)

    # Panel (c): All 5 Untouched July Test Days (22,555 jobs)
    ax = axes[2]
    ed_pts = list(rtst["pooled_edrl"].values())
    ax.scatter([p["cohort_carbon_kg"] for p in ed_pts], [p["mean_qos"] for p in ed_pts], s=55, color="#1f77b4", zorder=6, label="EDRL Frozen Points")
    nd = []
    best_q = -1.0
    for p in sorted(ed_pts, key=lambda r: r["cohort_carbon_kg"]):
        if p["mean_qos"] > best_q:
            nd.append(p)
            best_q = p["mean_qos"]
    ax.plot([p["cohort_carbon_kg"] for p in nd], [p["mean_qos"] for p in nd], linewidth=1.6, color="#1f77b4")
    pb = rtst["pooled_baselines"]
    for name, col in [("historical_log", "#d62728"), ("earliest_finish", "#ff7f0e"), ("round_robin", "#9467bd"), ("cleanest_idle", "#2ca02c")]:
        ax.scatter([pb[name]["cohort_carbon_kg"]], [pb[name]["mean_qos"]], marker="X", s=80, color=col, zorder=6, label=name.replace("_", " ").title())
    ax.invert_xaxis()
    ax.set_title("All 5 Untouched July Days (22.6k jobs)")
    ax.set_xlabel("Total Carbon Emission (kgCO2)\n(c)", labelpad=6)
    ax.set_ylabel("Average QoS")
    ax.set_ylim(0.38, 0.94)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(True, alpha=0.25)

    fig.suptitle("Fig. 6. Data Center Scheduling Pareto Front Results (100% May-Trained Stabilized v2)", y=0.99, fontsize=12)
    fig.tight_layout(rect=[0, 0.01, 1, 0.95])
    fig.savefig(out_dir / "fig6_pareto_front.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mse-run", default="results/strict_may_overnight")
    parser.add_argument("--multiday-run", default="results/strict_may_stabilized_v2")
    parser.add_argument("--output", default="results/paper_figures")
    args = parser.parse_args()

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    mse_run = ROOT / args.mse_run
    multiday_run = ROOT / args.multiday_run
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_dataset(ROOT, gpus_per_node=4, gpu_filter="requested_only", use_cache=True)

    make_fig3(bundle["carbon"], out_dir)
    make_fig4(multiday_run, out_dir)
    make_fig4b(mse_run, multiday_run, out_dir)

    ev = json.loads((multiday_run / "evaluation_report.json").read_text())["validation"]
    w_bal = ev["selected_weights"]["edrl_balanced"]
    w_eq = ev["selected_weights"]["edrl_equal"]

    # ALL 4 Fig. 5 plots strictly use the SAME full-month May-trained model (best_model.pt)!
    model_path = multiday_run / "best_model.pt"
    make_fig5(bundle, "2021-06-29", model_path, w_eq, w_bal, "Unseen June Mild", out_dir / "fig5_schedule_june29_mild.png")
    make_fig5(bundle, "2021-07-17", model_path, w_eq, w_bal, "Unseen July Light", out_dir / "fig5_schedule_july17_light.png")
    make_fig5(bundle, "2021-07-14", model_path, w_eq, w_bal, "Unseen July Moderate", out_dir / "fig5_schedule_july14_moderate.png")
    make_fig5(bundle, "2021-07-08", model_path, w_eq, w_bal, "Unseen July Heavy", out_dir / "fig5_schedule_july08_heavy.png")
    make_fig6(multiday_run, out_dir)

    print(f"Saved all 8 pure single-model figures (100% {multiday_run.name}) to {out_dir}")


if __name__ == "__main__":
    main()
