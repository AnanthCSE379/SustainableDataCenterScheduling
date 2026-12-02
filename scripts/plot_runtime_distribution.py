"""Plot job runtime distribution across Marconi100 GPU jobs using logarithmic-style
bins: 0-1, 1-5, 5-10, 10-50, 50-100, 100-500, 500-1000, 1000-5000, ... up to the
longest job (in seconds).

Usage:
    python3 plot_runtime_distribution.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset

OUT_PATH = ROOT / "results/broader_analysis/plots/runtime_distribution.png"


def build_edges(max_runtime: float) -> list[float]:
    """Build edges [0, 1, 5, 10, 50, 100, 500, 1000, 5000, ...] covering max_runtime."""
    edges = [0.0]
    exp = 0
    while edges[-1] < max_runtime:
        for mult in (1.0, 5.0):
            val = mult * (10.0**exp)
            edges.append(val)
            if val >= max_runtime:
                break
        exp += 1
    return edges


def fmt_edge(v: float) -> str:
    n = int(round(v))
    if n >= 1_000_000:
        return f"{n // 1_000_000}M"
    if n >= 10_000:
        return f"{n // 1_000}k"
    return str(n)


def main() -> None:
    bundle = load_dataset(ROOT, gpus_per_node=4, gpu_filter="requested_only", use_cache=True)
    runtimes = np.array([j.runtime for j in bundle["jobs"]], dtype=np.float64)
    max_rt = float(runtimes.max())
    min_rt = float(runtimes.min())

    edges = build_edges(max_rt)
    # Left-open, right-closed bins: (0, 1], (1, 5], (5, 10], ...
    # Since all valid jobs satisfy runtime > 0, every job falls in exactly one bin.
    bin_idx = np.searchsorted(edges, runtimes, side="left") - 1
    bin_idx = np.clip(bin_idx, 0, len(edges) - 2)
    counts = np.bincount(bin_idx, minlength=len(edges) - 1)
    assert int(counts.sum()) == len(runtimes), "Bin counts must sum to total jobs"

    labels = [f"{fmt_edge(edges[i])}-{fmt_edge(edges[i + 1])}" for i in range(len(edges) - 1)]

    print(f"Total validated GPU jobs: {len(runtimes):,}")
    print(f"Min runtime: {min_rt:.1f}s | Median: {np.median(runtimes):.1f}s | Mean: {np.mean(runtimes):.1f}s | Max: {max_rt:,.1f}s ({max_rt / 3600:.2f}h)")
    print("-" * 55)
    for lbl, cnt in zip(labels, counts):
        pct = 100.0 * cnt / len(runtimes)
        print(f"  {lbl:>12s} s : {cnt:8,d} jobs ({pct:5.2f}%)")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 5.8), facecolor="white")

    x = np.arange(len(labels))
    bars = ax.bar(x, counts, width=0.72, color="#222222", edgecolor="black", linewidth=0.6)

    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / len(runtimes)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + counts.max() * 0.015,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            family="serif",
            color="black",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9.0, family="serif")
    ax.set_xlabel("Job Runtime Group (seconds, half-open bins (low, high])", fontsize=10.0, family="serif", labelpad=8)
    ax.set_ylabel("Number of Jobs", fontsize=10.0, family="serif")
    ax.set_title(
        f"Marconi100 GPU Job Runtime Distribution (N = {len(runtimes):,} jobs, max = {max_rt:,.0f} s / {max_rt / 3600:.1f} h)",
        fontsize=11.5,
        fontweight="bold",
        family="serif",
        pad=12,
    )
    ax.set_ylim(0, counts.max() * 1.16)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#888888")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_PATH, dpi=250)
    plt.close(fig)
    print(f"\nSaved plot to {OUT_PATH}")


if __name__ == "__main__":
    main()
