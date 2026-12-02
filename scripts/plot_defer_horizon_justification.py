"""Single-plot empirical justification of DEFER horizon selection:
    {15 min, 1 hr, 3 hrs, 6 hrs} — showing why 30 min is redundant.

Plots across {15 min, 30 min, 1 hr, 3 hrs, 6 hrs}:
  1. Spatial Clean-VC Opportunity Rate (% of jobs seeing a >=5% cleaner VC free
     up within the horizon along the unmodified Cleanest-Idle trajectory) across
     all 4 study days (Mild, Light, Moderate, Heavy).
  2. Temporal Grid-CI Opportunity Rate (% of IT-NO 5-min windows where grid CI
     drops by >=10% over the horizon).

Key empirical takeaway:
  - Spatial clean-VC openings already saturate by 15 min (30 min adds <=1.5 pp).
  - Temporal >=10% grid-CI drops are negligible at 30 min (1.3%) and emerge at
    1-6 hrs (2.5% -> 13.4% -> 20.0%).

Output:
    results/broader_analysis/plots/defer_horizon_justification.png

Usage:
    python3 plot_defer_horizon_justification.py
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset, case_jobs, timestamp, read_carbon
from src.environment import SchedulingEnv
from src.evaluate import Heuristic

OUT_PNG = ROOT / "results/broader_analysis/plots/defer_horizon_justification.png"

HORIZONS = [
    (900, "15 min"),
    (1800, "30 min"),
    (3600, "1 hr"),
    (10800, "3 hrs"),
    (21600, "6 hrs"),
]
DAYS = [
    ("2021-07-08", "Heavy (07-08) — Clean VC"),
    ("2021-07-14", "Moderate (07-14) — Clean VC"),
    ("2021-07-17", "Light (07-17) — Clean VC"),
    ("2021-06-29", "Mild (06-29) — Clean VC"),
]


def main() -> None:
    # 1. Temporal IT-NO >=10% grid CI drop frequency
    carbon = read_carbon(ROOT)
    vals = carbon.values
    step_s = int(round(carbon.step))
    grid_drop_10pct = []
    for sec, _ in HORIZONS:
        k = sec // step_s
        rel_drop = -(vals[k:] - vals[:-k]) / vals[:-k] * 100.0
        grid_drop_10pct.append(float(100.0 * (rel_drop >= 10.0).mean()))

    # 2. Spatial >=5% cleaner VC availability along baseline Cleanest-Idle trajectory
    topo = json.loads((ROOT / "results/strict_may_stabilized_v2/topology.json").read_text())
    bundle = load_dataset(ROOT, gpus_per_node=4, gpu_filter="requested_only", use_cache=True)

    vc_opp: dict[str, list[float]] = {}
    for day, _ in DAYS:
        t0 = timestamp(day)
        jobs, warm = case_jobs(bundle, day)
        env = SchedulingEnv(
            jobs=jobs,
            carbon=bundle["carbon"],
            capacity=bundle["capacity"],
            start=t0,
            arrivals_end=t0 + 86400.0,
            topology=topo,
            warm_jobs=warm,
            warm_bindings=bundle["allocations"],
            gpu_power_watts=600.0,
            power_mode="paper",
            state_mode="paper_ci",
            allow_carbon_wrap=True,
        )
        env.reset()
        pol = Heuristic("cleanest_idle")
        hits = {sec: 0 for sec, _ in HORIZONS}
        n = len(jobs)
        while True:
            legal = np.flatnonzero(env.mask())
            sub = env.jobs[env.cursor].request.submit
            waits = np.array([float(env.preview(int(v))[1].max() - sub) for v in legal])
            facs = np.array([float(env.factors[int(v)]) for v in legal])
            a = pol.act(env)
            ap = int(np.where(legal == a)[0][0])
            w0, f0 = waits[ap], facs[ap]
            for sec, _ in HORIZONS:
                if np.any((waits <= w0 + sec + 1e-9) & (facs <= f0 * 0.95)):
                    hits[sec] += 1
            _, _, done, _, _ = env.step(a)
            if done:
                break
        vc_opp[day] = [100.0 * hits[sec] / n for sec, _ in HORIZONS]

    # Single clean monochrome Google-Docs-ready figure
    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(10.2, 5.6), facecolor="white")
    x = np.arange(len(HORIZONS))
    x_labels = [lbl for _, lbl in HORIZONS]

    # Subtle shaded vertical band highlighting 30 min as redundant
    ax.axvspan(0.68, 1.32, color="#ececec", alpha=0.95, zorder=0)
    ax.text(
        1.0,
        69.5,
        "30 min (omitted)\n+0.8% VC / 1.3% Grid",
        ha="center",
        va="top",
        fontsize=8.2,
        color="#333333",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#bbbbbb", linewidth=0.7),
    )

    # Plot temporal IT-NO >=10% grid CI drop as clean light-gray bars in the background
    bars = ax.bar(
        x,
        grid_drop_10pct,
        width=0.42,
        color="#d1d5db",
        edgecolor="#444444",
        linewidth=0.8,
        zorder=2,
        label="IT-NO Grid CI Drop >=10% (Temporal)",
    )
    for bar, val in zip(bars, grid_drop_10pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.9,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#222222",
            zorder=5,
        )

    # Plot spatial >=5% cleaner VC curves across all 4 regimes
    styles = {
        "2021-07-08": dict(color="#000000", ls="-", marker="D", lw=2.1),
        "2021-07-14": dict(color="#222222", ls="--", marker="^", lw=1.9),
        "2021-07-17": dict(color="#555555", ls="-.", marker="s", lw=1.6),
        "2021-06-29": dict(color="#888888", ls=":", marker="o", lw=1.6),
    }
    for day, lbl in DAYS:
        ys = vc_opp[day]
        ax.plot(x, ys, markersize=5.8, label=lbl, zorder=4, **styles[day])

    # Crisp value annotations on Heavy & Moderate curves
    for xi, yv in zip(x, vc_opp["2021-07-08"]):
        ax.text(xi, yv + 1.4, f"{yv:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#000000")
    for xi, yv in zip(x, vc_opp["2021-07-14"]):
        ax.text(xi, yv + 1.4, f"{yv:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Deferral Horizon", fontsize=10.2, labelpad=8)
    ax.set_ylabel("Opportunity Rate (% of Jobs or Grid Windows)", fontsize=10.0)
    ax.set_ylim(0, 72)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#aaaaaa")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.925),
        frameon=True,
        facecolor="white",
        edgecolor="#aaaaaa",
        fontsize=8.3,
        ncol=3,
    )
    fig.suptitle(
        "Why 30 min Is Redundant: Clean-VC Availability Saturates by 15 min, While Grid-CI Drops Emerge at 1–6 hrs",
        fontsize=10.8,
        fontweight="bold",
        y=0.985,
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.82])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved plot to {OUT_PNG}")


if __name__ == "__main__":
    main()
