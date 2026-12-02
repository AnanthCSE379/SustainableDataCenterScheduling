"""Generate a Google-Docs-ready 3-panel grouped bar chart comparing
EDRL Balanced (Huber) vs. FIFO (Earliest-Finish) across job runtime buckets
on Heavy Congestion Day (2021-07-08, 5,016 jobs):
    (a) Mean QoS
    (b) Mean Queue Wait Time (hours)
    (c) P99 Queue Wait Time (hours)

Usage:
    python3 plot_bucket_wait_comparison.py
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

from src.data import load_dataset, case_jobs, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler, Heuristic, rollout

OUT_PATH = ROOT / "results/broader_analysis/plots/edrl_vs_fifo_bucket_wait.png"

BUCKETS = [
    (0.0, 10.0, "<=10 s"),
    (10.0, 100.0, "10-100 s"),
    (100.0, 1000.0, "100-1k s"),
    (1000.0, 10000.0, "1k-10k s"),
    (10000.0, 1e9, ">10k s"),
]


def evaluate_buckets(day: str = "2021-07-08") -> tuple[list[int], dict[str, dict[str, np.ndarray]]]:
    topo = json.loads((ROOT / "results/strict_may_stabilized_v2/topology.json").read_text())
    bundle = load_dataset(ROOT, gpus_per_node=4, gpu_filter="requested_only", use_cache=True)
    sched = EDRLScheduler.load(ROOT / "results/strict_may_stabilized_v2/best_model.pt", device="cpu")
    w_bal = json.loads(
        (ROOT / "results/strict_may_stabilized_v2/frozen_validation.json").read_text()
    )["selected_weights"]["edrl_balanced"]

    t0 = timestamp(day)
    jobs, warm = case_jobs(bundle, day)
    rt = np.array([j.runtime for j in jobs], dtype=np.float64)

    def make_env() -> SchedulingEnv:
        return SchedulingEnv(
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

    results: dict[str, dict[str, np.ndarray]] = {}
    counts: list[int] = []

    for name, mode in [("FIFO (Earliest-Finish)", "fifo"), ("EDRL Balanced (Huber)", "rl")]:
        env = make_env()
        if mode == "rl":
            sched.schedule_day(env, weights=w_bal)
        else:
            rollout(env, Heuristic("earliest_finish"))

        w = np.array([env.waits[j.job_id] for j in jobs], dtype=np.float64)
        q = np.array([env.job_qos[j.job_id] for j in jobs], dtype=np.float64)

        mean_q, mean_wh, p95_wh, p99_wh = [], [], [], []
        if not counts:
            for lo, hi, _ in BUCKETS:
                counts.append(int(((rt > lo) & (rt <= hi)).sum()))

        for lo, hi, _ in BUCKETS:
            m = (rt > lo) & (rt <= hi)
            mean_q.append(float(q[m].mean()))
            mean_wh.append(float(w[m].mean() / 3600.0))
            p95_wh.append(float(np.percentile(w[m], 95) / 3600.0))
            p99_wh.append(float(np.percentile(w[m], 99) / 3600.0))

        results[name] = {
            "mean_qos": np.array(mean_q),
            "mean_wait_h": np.array(mean_wh),
            "p95_wait_h": np.array(p95_wh),
            "p99_wait_h": np.array(p99_wh),
        }

    return counts, results


def main() -> None:
    counts, res = evaluate_buckets("2021-07-08")
    x = np.arange(len(BUCKETS))
    width = 0.36
    x_labels = [f"{lbl}\n(n={cnt:,})" for (_, _, lbl), cnt in zip(BUCKETS, counts)]

    plt.rcParams.update({"font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1), facecolor="white")

    fifo_style = dict(color="#d1d5db", edgecolor="#111111", linewidth=0.8, label="FIFO (Earliest-Finish)")
    edrl_style = dict(color="#1f2937", edgecolor="#111111", linewidth=0.8, label="EDRL Balanced (Huber)")

    panels = [
        ("mean_qos", "(a) Mean QoS by Runtime Bucket", "Mean QoS (higher is better)", 1.16, "{:.2f}"),
        ("mean_wait_h", "(b) Mean Queue Wait Time", "Mean Wait (hours, lower is better)", None, "{:.1f}h"),
        ("p99_wait_h", "(c) P99 Queue Wait Time (Tail)", "P99 Wait (hours, lower is better)", None, "{:.1f}h"),
    ]

    for ax, (key, title, ylabel, ymax, fmt) in zip(axes, panels):
        y_fifo = res["FIFO (Earliest-Finish)"][key]
        y_edrl = res["EDRL Balanced (Huber)"][key]

        b1 = ax.bar(x - width / 2, y_fifo, width, **fifo_style)
        b2 = ax.bar(x + width / 2, y_edrl, width, **edrl_style)

        top_val = max(float(y_fifo.max()), float(y_edrl.max()))
        limit = ymax if ymax is not None else top_val * 1.18
        offset = limit * 0.018

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + offset,
                    fmt.format(h),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#111111",
                )

        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10, color="#000000")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#111111")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.5, color="#111111")
        ax.set_ylim(0, limit)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#999999")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#999999",
        fontsize=9.5,
    )
    fig.suptitle(
        "EDRL Balanced (Huber) vs. FIFO — Performance & Tail Wait Breakdown by Job Runtime (Heavy Day: 2021-07-08, N = 5,016)",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
        color="#000000",
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved chart to {OUT_PATH}")


if __name__ == "__main__":
    main()
