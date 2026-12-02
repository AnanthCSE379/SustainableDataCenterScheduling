"""Build a plain, black-and-white technical PDF report combining all tables,
metric definitions, abbreviations, and plots from `results/broader_analysis/`
(plus the multi-day training stability ablation plot).

Reads directly from the generated CSV tables and 300-DPI PNGs so all reported
numbers stay synchronized with `comparison_plots.py`.

Output:
    results/broader_analysis/EDRL_Broader_Comparison_Report.pdf

Usage:
    python3 build_comparison_pdf.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import textwrap

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.lines as mlines
import matplotlib.pyplot as plt

ANALYSIS_DIR = ROOT / "results/broader_analysis"
PLOTS_DIR = ANALYSIS_DIR / "plots"
PAPER_FIGS_DIR = ROOT / "results/paper_figures"
PDF_PATH = ANALYSIS_DIR / "EDRL_Broader_Comparison_Report.pdf"

BLACK = "#000000"
DARK_GRAY = "#222222"
MID_GRAY = "#555555"
RULE_GRAY = "#999999"
LIGHT_RULE = "#cccccc"
FONT_FAMILY = "serif"


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _add_hline(fig: plt.Figure, y: float, x0: float = 0.045, x1: float = 0.955, lw: float = 0.7, color: str = BLACK) -> None:
    line = mlines.Line2D([x0, x1], [y, y], transform=fig.transFigure, color=color, linewidth=lw)
    fig.add_artist(line)


def _page_shell(fig: plt.Figure, section_label: str, page_num: int, total_pages: int) -> None:
    """Minimal black-and-white header and footer."""
    fig.text(0.045, 0.960, section_label, fontsize=8.5, fontweight="bold", color=BLACK, family=FONT_FAMILY)
    fig.text(
        0.955,
        0.960,
        "EDRL Low-Carbon GPU Scheduling — Comparative Evaluation",
        fontsize=8.0,
        color=MID_GRAY,
        ha="right",
        family=FONT_FAMILY,
    )
    _add_hline(fig, 0.948, lw=0.8, color=BLACK)

    _add_hline(fig, 0.045, lw=0.5, color=RULE_GRAY)
    fig.text(
        0.045,
        0.025,
        "Marconi100 (976 active nodes / 3,904 GPUs) and IT-NO 5-min grid CI; unified topology; zero CI extrapolation.",
        fontsize=7.3,
        color=MID_GRAY,
        family=FONT_FAMILY,
    )
    fig.text(
        0.955,
        0.025,
        f"Page {page_num} of {total_pages}",
        fontsize=7.6,
        color=DARK_GRAY,
        ha="right",
        family=FONT_FAMILY,
    )


def _draw_plain_table(
    ax: plt.Axes,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 7.5,
    header_height: float = 0.115,
    row_height: float = 0.080,
    left_align_cols: set[int] | None = None,
) -> None:
    """Plain black-and-white booktabs-style table (no background color or fills)."""
    ax.axis("off")
    left_align_cols = left_align_cols or {0}

    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="upper center",
        cellLoc="right",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)

    n_cols = len(headers)
    n_rows = len(rows)

    for c in range(n_cols):
        cell = tbl[(0, c)]
        cell.set_facecolor("white")
        cell.set_edgecolor(BLACK)
        cell.set_linewidth(0.9)
        cell.visible_edges = "TB"
        cell.set_height(header_height)
        txt = cell.get_text()
        txt.set_color(BLACK)
        txt.set_fontweight("bold")
        txt.set_family(FONT_FAMILY)
        txt.set_ha("left" if c in left_align_cols else "right")
        cell.PAD = 0.035

    for r_idx in range(n_rows):
        is_last = r_idx == n_rows - 1
        for c in range(n_cols):
            cell = tbl[(r_idx + 1, c)]
            cell.set_facecolor("white")
            cell.set_edgecolor(BLACK if is_last else LIGHT_RULE)
            cell.set_linewidth(0.9 if is_last else 0.45)
            cell.visible_edges = "B"
            cell.set_height(row_height)
            txt = cell.get_text()
            txt.set_color(DARK_GRAY)
            txt.set_family(FONT_FAMILY)
            txt.set_ha("left" if c in left_align_cols else "right")
            cell.PAD = 0.035


def _add_image_page(
    pdf: PdfPages,
    section_header: str,
    title: str,
    subtitle: str,
    img_path: Path,
    caption: str,
    page_num: int,
    total_pages: int,
) -> None:
    fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
    _page_shell(fig, section_header, page_num, total_pages)

    fig.text(0.045, 0.916, title, fontsize=11.5, fontweight="bold", color=BLACK, family=FONT_FAMILY)
    fig.text(0.045, 0.891, subtitle, fontsize=8.3, color=MID_GRAY, family=FONT_FAMILY)

    ax = fig.add_axes([0.045, 0.130, 0.91, 0.745])
    ax.axis("off")
    img = mpimg.imread(str(img_path))
    ax.imshow(img)

    wrapped = textwrap.fill(caption, width=136)
    fig.text(0.045, 0.106, wrapped, fontsize=7.9, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.35)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def _format_day_table_rows(rows: list[dict], day: str) -> list[list[str]]:
    out = []
    for r in rows:
        algo = r["algorithm"]
        if day == "2021-06-29" and algo == "Single-Day MSE (29-06)":
            algo = f"{algo} *"
        out.append([
            algo,
            f"{float(r['carbon_kg']):,.2f}",
            f"{float(r['carbon_vs_fifo_pct']):+.2f}%",
            f"{float(r['carbon_vs_hist_pct']):+.2f}%",
            f"{float(r['mean_qos']):.4f}",
            f"{float(r['gpu_weighted_qos']):.4f}",
            f"{float(r['qos_per_co2_vs_fifo_pct']):+.2f}%",
            f"{float(r['mean_wait_s']):,.1f}",
            f"{float(r['p95_wait_s']):,.1f}",
            f"{float(r['makespan_h']):.1f}",
        ])
    return out


def build_pdf() -> None:
    pooled = read_csv_rows(ANALYSIS_DIR / "table1_pooled.csv")
    per_day_all = read_csv_rows(ANALYSIS_DIR / "table1_per_day.csv")
    models = read_csv_rows(ANALYSIS_DIR / "table2_models.csv")
    topology = json.loads((ROOT / "results/strict_may_stabilized_v2/topology.json").read_text())

    by_day: dict[str, list[dict]] = {}
    for r in per_day_all:
        by_day.setdefault(r["day"], []).append(r)

    # Compute unweighted 4-day macro average QoS per algorithm directly from Table 1B
    macro_qos_by_algo: dict[str, float] = {}
    for r in pooled:
        algo = r["algorithm"]
        vals = [float(x["mean_qos"]) for x in per_day_all if x["algorithm"] == algo]
        macro_qos_by_algo[algo] = sum(vals) / len(vals)

    total_pages = 16

    with PdfPages(PDF_PATH) as pdf:
        # ====================================================================
        # PAGE 1: Plain Title, Scope, Abbreviations & Metric Definitions
        # ====================================================================
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")

        fig.text(
            0.045,
            0.935,
            "Multi-Objective Low-Carbon GPU Data Center Scheduling (EDRL)",
            fontsize=15.0,
            fontweight="bold",
            color=BLACK,
            family=FONT_FAMILY,
        )
        fig.text(
            0.045,
            0.903,
            "Comparative Evaluation of 10 Scheduling Algorithms Across 4 Congestion Regimes",
            fontsize=10.5,
            color=DARK_GRAY,
            family=FONT_FAMILY,
        )
        fig.text(
            0.045,
            0.878,
            "Reference method: Wang et al. (IEEE Trans. Smart Grid, Jan. 2026)  |  Workload: Marconi100 (May–Jul 2021)  |  Grid CI: IT-NO 5-min data",
            fontsize=8.0,
            color=MID_GRAY,
            family=FONT_FAMILY,
        )
        _add_hline(fig, 0.865, lw=1.1, color=BLACK)

        # Section 1: Evaluation Setup
        fig.text(0.045, 0.840, "1. Evaluation Setup", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        setup_text = textwrap.fill(
            "All 10 scheduling algorithms are evaluated on the same unified Marconi100 cluster topology consisting of 976 active compute nodes "
            "(3,904 GPUs at 4 GPUs/node, 600 W/GPU) partitioned into 8 Virtual Clusters (VCs) with GPU counts [1024, 412, 412, 412, 412, 412, 412, 408]. "
            "Evaluation covers 4 full 24-hour job submission cohorts (12,024 total jobs): Mild congestion (2021-06-29, 2,223 jobs, 14% average GPU utilization), "
            "Light congestion (2021-07-17, 2,657 jobs, 12% utilization), Moderate congestion (2021-07-14, 2,128 jobs, 54% utilization), and Heavy congestion "
            "(2021-07-08, 5,016 jobs, 100% peak GPU saturation). Every run completes within real IT-NO carbon trace timestamps (zero CI extrapolation).",
            width=142,
        )
        fig.text(0.045, 0.822, setup_text, fontsize=7.9, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.35)

        # Section 2: Abbreviations and Symbols (2 columns)
        fig.text(0.045, 0.715, "2. Abbreviations and Symbols", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        abbr_left = [
            "EDRL — Ensemble Deep Reinforcement Learning",
            "D3QN — Dueling Double Deep Q-Network",
            "MSE — Mean Squared Error (loss function)",
            "Huber — Huber loss (quadratic for |e| <= delta, linear above)",
            "LN — Layer Normalization",
            "FIFO — First-In, First-Out (Earliest-Finish placement)",
            "Hist — Historical Log (recorded Marconi100 schedule)",
            "VC — Virtual Cluster (contiguous group of physical nodes)",
            "GPU — Graphics Processing Unit",
            "CI — Grid Carbon Intensity (gCO2/kWh, IT-NO 5-min data)",
        ]
        abbr_right = [
            "CO2 — Carbon dioxide emissions (kilograms, kg)",
            "QoS — Quality of Service (dimensionless, 0 to 1)",
            "GPU-Wt QoS — GPU-hour weighted Quality of Service",
            "P95 Wait — 95th-percentile job queue waiting time (seconds)",
            "Span — Makespan from 00:00 UTC to last job end (hours)",
            "Ext — Whether grid CI data was extrapolated beyond trace",
            "Iter — Training iteration (1 episode = 1 full day)",
            "gamma, LR, tau — Discount factor, learning rate, target update rate",
            "lambda, W — Base agent reward exponents; ensemble inference weights",
            "epsilon, UTC — Exploration rate; Coordinated Universal Time",
        ]
        fig.text(0.045, 0.695, "\n".join(abbr_left), fontsize=7.6, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.42)
        fig.text(0.515, 0.695, "\n".join(abbr_right), fontsize=7.6, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.42)

        # Section 3: Metric Definitions and Aggregation
        fig.text(0.045, 0.440, "3. Metric Definitions and Aggregation Methods", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        metric_items = [
            "• Individual Job QoS: For each job j with execution duration L_j (s) and queue waiting time W_j (s), QoS_j = L_j / (W_j + L_j) in (0, 1]. A job starting immediately (W_j = 0) receives QoS_j = 1.0. Under heavy saturation, short jobs with non-zero wait experience steep QoS reduction.",
            "• Per-Day Mean QoS (Table 1B): Unweighted arithmetic mean of individual QoS_j over all N_d jobs submitted on day d: (1 / N_d) * sum(QoS_j). Each individual job has equal weight regardless of its GPU count or runtime.",
            "• Pooled Mean QoS (Table 1A): Job-level (micro) arithmetic mean across all N = 12,024 individual jobs combined over all 4 days: (1 / N) * sum(QoS_j). Because the Heavy day (2021-07-08) contains 5,016 jobs (41.7% of all jobs), it carries proportionally more weight than lighter days.",
            "• 4-Day Avg QoS (Table 1A): Unweighted day-level (macro) average of the 4 daily Mean QoS values: (1 / 4) * sum(Mean_QoS_d), giving each of the 4 congestion regimes equal weight (25% each).",
            "• GPU-Weighted QoS (GPU-Wt QoS): On each day, individual QoS_j weighted by job compute volume (GPU-seconds, g_j * L_j): sum(g_j * L_j * QoS_j) / sum(g_j * L_j). In Table 1A, daily GPU-Wt QoS values are aggregated across the 4 days weighted by daily job count.",
            "• Total Carbon Emissions (kg CO2): Sum of per-job carbon emissions over all cohort jobs, computed by integrating 5-minute IT-NO grid CI multiplied by the assigned VC carbon factor and job power (g_j * 0.6 kW). Table 1A reports the 4-day sum.",
            "• Relative Metrics (CO2 vs FIFO, CO2 vs Hist, QoS/CO2 vs FIFO): CO2 vs ref (%) = 100 * (C_alg / C_ref - 1), where negative values indicate lower emissions. QoS/CO2 vs FIFO (%) = 100 * [(Mean_QoS_alg / C_alg) / (Mean_QoS_FIFO / C_FIFO) - 1].",
            "• Wait Time & Span: Mean Wait (s) and P95 Wait (s) are the arithmetic mean and 95th percentile of individual job wait times W_j. Table 1A Mean Wait is the job-level mean over all 12,024 jobs. Span (h) is total elapsed time from 00:00 UTC to final cohort job completion; Max Span (h) is the maximum across the 4 days.",
        ]
        y_cursor = 0.420
        for item in metric_items:
            wrapped = textwrap.fill(item, width=140, subsequent_indent="  ")
            n_lines = wrapped.count("\n") + 1
            fig.text(0.045, y_cursor, wrapped, fontsize=7.5, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.30)
            y_cursor -= 0.0155 * n_lines + 0.011

        _add_hline(fig, 0.045, lw=0.5, color=RULE_GRAY)
        fig.text(0.955, 0.025, f"Page 1 of {total_pages}", fontsize=7.6, color=DARK_GRAY, ha="right", family=FONT_FAMILY)
        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # ====================================================================
        # PAGE 2: Table 1A — Overall 4-Day Summary (12,024 Jobs)
        # ====================================================================
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
        _page_shell(fig, "Table 1A — Overall 4-Day Performance Summary", 2, total_pages)

        fig.text(
            0.045,
            0.912,
            "Table 1A — Overall 4-Day Performance Across 12,024 Jobs (Mild, Light, Moderate, and Heavy Regimes)",
            fontsize=10.8,
            fontweight="bold",
            color=BLACK,
            family=FONT_FAMILY,
        )
        fig.text(
            0.045,
            0.888,
            "Unified topology: VC GPUs = [1024, 412, 412, 412, 412, 412, 412, 408]. All 4 days have Ext = No (100% real IT-NO grid CI data).",
            fontsize=8.0,
            color=MID_GRAY,
            family=FONT_FAMILY,
        )

        ax_t1a = fig.add_axes([0.045, 0.365, 0.91, 0.50])
        h_1a = [
            "Algorithm",
            "Total CO2\n(kg)",
            "CO2 vs\nFIFO",
            "CO2 vs\nHist",
            "Pooled\nMean QoS",
            "4-Day\nAvg QoS",
            "GPU-Wt\nQoS",
            "QoS/CO2\nvs FIFO",
            "Mean\nWait (s)",
            "Max\nSpan (h)",
        ]
        r_1a = [
            [
                r["algorithm"],
                f"{float(r['carbon_kg']):,.2f}",
                f"{float(r['carbon_vs_fifo_pct']):+.2f}%",
                f"{float(r['carbon_vs_hist_pct']):+.2f}%",
                f"{float(r['mean_qos']):.4f}",
                f"{macro_qos_by_algo[r['algorithm']]:.4f}",
                f"{float(r['gpu_weighted_qos']):.4f}",
                f"{float(r['qos_per_co2_vs_fifo_pct']):+.2f}%",
                f"{float(r['mean_wait_s']):,.1f}",
                f"{float(r['max_makespan_h']):.1f}",
            ]
            for r in pooled
        ]
        w_1a = [0.245, 0.088, 0.078, 0.078, 0.085, 0.082, 0.082, 0.088, 0.092, 0.082]
        _draw_plain_table(ax_t1a, h_1a, r_1a, w_1a, font_size=7.8, header_height=0.11, row_height=0.078)

        fig.text(0.045, 0.355, "Summary Observations (Table 1A):", fontsize=9.2, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        obs_1a = [
            "1. Pooled vs. 4-Day Average QoS: On Mild, Light, and Moderate days (7,008 jobs combined), Huber EDRL policies maintain 0.966–1.000 daily Mean QoS (4-day unweighted average 0.869–0.880). Pooled Mean QoS (0.782–0.805) is lower across all algorithms because the saturated Heavy day (2021-07-08) accounts for 5,016 of 12,024 jobs (41.7%), where unavoidable queueing reduces per-job QoS (FIFO drops to 0.3404; EDRL policies achieve 0.4874–0.5447).",
            "2. Unweighted Mean QoS vs. GPU-Weighted QoS: The RL reward optimizes unweighted per-job Mean QoS. Under congestion, FIFO serves large multi-GPU jobs in strict arrival order (higher GPU-Wt QoS of 0.9150, but head-of-line blocking lowers Mean QoS to 0.7231). EDRL schedules smaller short jobs without blocking behind large jobs (Mean QoS 0.7823–0.8052), while occasionally delaying larger jobs (GPU-Wt QoS 0.8604–0.8988 and longer makespan).",
            "3. Carbon and Generalization: Across all 4 days, EDRL Balanced (Huber) emits 38,269.61 kg CO2 (-3.69% vs FIFO, -2.06% vs Smart Heuristic) with Mean Wait 7,122.0 s (comparable to FIFO's 7,006.4 s). EDRL Carbon-Focused (Huber) emits 38,193.41 kg (-3.88% vs FIFO) with Mean Wait 14,961.0 s. Single-Day MSE (29-06) fails to generalize to unseen days (Pooled Mean QoS 0.5217, Mean Wait 30,003.2 s). Generalized MSE (May) achieves 0.7927 Mean QoS at -2.01% carbon vs FIFO but incurs higher wait time (20,658.8 s).",
        ]
        y_c = 0.333
        for item in obs_1a:
            wrapped = textwrap.fill(item, width=138, subsequent_indent="   ")
            n_lines = wrapped.count("\n") + 1
            fig.text(0.045, y_c, wrapped, fontsize=7.8, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.35)
            y_c -= 0.0175 * n_lines + 0.016

        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # ====================================================================
        # PAGE 3: Table 1B (Part 1) — Mild (2021-06-29) & Light (2021-07-17)
        # ====================================================================
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
        _page_shell(fig, "Table 1B — Per-Day Performance Breakdown (Mild and Light Congestion)", 3, total_pages)

        h_day = [
            "Algorithm",
            "Total CO2\n(kg)",
            "CO2 vs\nFIFO",
            "CO2 vs\nHist",
            "Mean\nQoS",
            "GPU-Wt\nQoS",
            "QoS/CO2\nvs FIFO",
            "Mean\nWait (s)",
            "P95\nWait (s)",
            "Span\n(h)",
        ]
        w_day = [0.255, 0.090, 0.078, 0.078, 0.074, 0.074, 0.088, 0.086, 0.092, 0.085]

        # Top: 2021-06-29
        fig.text(0.045, 0.916, "1. Mild Congestion — 2021-06-29 (June Validation Day, 2,223 Jobs, 14% Avg GPU Utilization)", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        ax_m = fig.add_axes([0.045, 0.535, 0.91, 0.365])
        _draw_plain_table(ax_m, h_day, _format_day_table_rows(by_day["2021-06-29"], "2021-06-29"), w_day, font_size=7.6, header_height=0.115, row_height=0.080)
        t_mild = textwrap.fill(
            "* Single-Day MSE (29-06) was trained on 2021-06-29 (in-sample on this day; originally trained on [488x8] VC topology). At 14% average utilization, "
            "FIFO, Round-Robin, Smart Heuristic, Generalized MSE, and all Huber EDRL policies maintain Mean QoS = 1.0000 (0.0–0.1 s mean wait). "
            "Carbon reductions (-4.58% to -5.96% for Huber EDRL; -8.84% for Smart Heuristic) come from spatial routing toward lower-CI VCs.",
            width=138,
        )
        fig.text(0.045, 0.545, t_mild, fontsize=7.5, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.30)

        # Bottom: 2021-07-17
        fig.text(0.045, 0.465, "2. Light Congestion — 2021-07-17 (Unseen July Test Day, 2,657 Jobs, 12% Avg GPU Utilization)", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        ax_l = fig.add_axes([0.045, 0.098, 0.91, 0.352])
        _draw_plain_table(ax_l, h_day, _format_day_table_rows(by_day["2021-07-17"], "2021-07-17"), w_day, font_size=7.6, header_height=0.115, row_height=0.080)
        t_light = textwrap.fill(
            "Note: On unseen July 17, Single-Day MSE (29-06) drops to Mean QoS = 0.5952 (2,549.2 s mean wait). All May-trained models maintain "
            "Mean QoS >= 0.991 with 3.39%–4.89% carbon reduction vs FIFO (4.80%–6.27% vs Historical Log). Smart Heuristic achieves -8.77% carbon vs FIFO "
            "because idle capacity exists in the cleanest VCs throughout the day.",
            width=138,
        )
        fig.text(0.045, 0.108, t_light, fontsize=7.5, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.30)

        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # ====================================================================
        # PAGE 4: Table 1B (Part 2) — Moderate (2021-07-14) & Heavy (2021-07-08)
        # ====================================================================
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
        _page_shell(fig, "Table 1B — Per-Day Performance Breakdown (Moderate and Heavy Congestion)", 4, total_pages)

        # Top: 2021-07-14
        fig.text(0.045, 0.916, "3. Moderate Congestion — 2021-07-14 (Unseen July Test Day, 2,128 Jobs, 54% Avg GPU Utilization)", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        ax_mod = fig.add_axes([0.045, 0.535, 0.91, 0.365])
        _draw_plain_table(ax_mod, h_day, _format_day_table_rows(by_day["2021-07-14"], "2021-07-14"), w_day, font_size=7.6, header_height=0.115, row_height=0.080)
        t_mod = textwrap.fill(
            "Note: Under sustained 54% cluster load, clean VCs fill quickly, so Smart Heuristic reduces carbon by only -0.24% vs FIFO. "
            "EDRL Balanced and Carbon-Focused (Huber) reduce carbon by -3.62% and -4.23% vs FIFO while maintaining Mean QoS of 0.9833 and 0.9875 "
            "(with longer makespan of 97.8–113.6 h due to deferring select large jobs). Single-Day MSE drops to Mean QoS = 0.4390 (48,996.4 s wait).",
            width=138,
        )
        fig.text(0.045, 0.545, t_mod, fontsize=7.5, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.30)

        # Bottom: 2021-07-08
        fig.text(0.045, 0.465, "4. Heavy Congestion — 2021-07-08 (Unseen July Test Day, 5,016 Jobs, 100% Peak GPU Saturation)", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        ax_hv = fig.add_axes([0.045, 0.098, 0.91, 0.352])
        _draw_plain_table(ax_hv, h_day, _format_day_table_rows(by_day["2021-07-08"], "2021-07-08"), w_day, font_size=7.6, header_height=0.115, row_height=0.080)
        t_hv = textwrap.fill(
            "Note: Under 100% saturation, greedy baselines (FIFO, Round-Robin, Smart Heuristic) experience head-of-line blocking and reach Mean QoS of "
            "0.3354–0.3421. Huber EDRL policies achieve Mean QoS of 0.4874–0.5447 while reducing carbon by -0.69% to -3.44% vs FIFO. EDRL QoS-Focused "
            "attains higher Mean QoS (0.5447) than Balanced (0.5249) by starting more short jobs immediately, though a heavier tail gives higher raw mean wait (21,785 s vs 16,666 s).",
            width=138,
        )
        fig.text(0.045, 0.108, t_hv, fontsize=7.5, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.30)

        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # ====================================================================
        # PAGE 5: Table 2 (Model Specifications) & Table 3 (Physical Rack Mapping)
        # ====================================================================
        fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
        _page_shell(fig, "Table 2 & Table 3 — Model Specifications and Physical VC Mapping", 5, total_pages)

        fig.text(0.045, 0.916, "Table 2 — Trained EDRL Model Hyperparameters, Architecture, and Checkpoint Selection Criteria", fontsize=10.0, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        ax_t2 = fig.add_axes([0.045, 0.520, 0.91, 0.378])
        h_2 = [
            "Model Configuration",
            "Loss\nFunction",
            "LN",
            "gamma / LR /\ntau",
            "State\nMode",
            "Network\n(Per-Agent / Total)",
            "Eval\nWeights W",
            "Training Data &\nBest / Total Iter",
            "Checkpoint & Weight\nSelection Criterion",
        ]
        r_2 = []
        for m in models:
            crit = textwrap.fill(m["selection_metric"], width=37)
            tdata = m["training_data"].replace("30 May days (123,815 jobs)", "30 May days (123.8k)").replace("1 day (2021-06-29, 2,223 jobs)", "1 day (29-06, 2,223)")
            train_it = f"{tdata}\nBest Iter {m['best_iteration']} / {m['total_iterations']}"
            net_s = f"[256x3] / [128,64]\n{int(m['params_per_agent']):,} / {int(m['total_ensemble_params']):,}"
            hyp = f"g={m['gamma']}\nlr={m['learning_rate']}\nt={m['tau']}"
            loss_s = m["loss_function"].replace("Huber (delta=10.0)", "Huber\n(d=10.0)")
            r_2.append([
                m["model"],
                loss_s,
                "Yes" if m["layer_norm"] == "True" else "No",
                hyp,
                m["state_mode"],
                net_s,
                m["ensemble_weights"],
                train_it,
                crit,
            ])
        w_2 = [0.165, 0.068, 0.040, 0.078, 0.060, 0.124, 0.095, 0.145, 0.225]
        _draw_plain_table(
            ax_t2,
            h_2,
            r_2,
            w_2,
            font_size=6.8,
            header_height=0.115,
            row_height=0.138,
            left_align_cols={0, 7, 8},
        )
        shared_txt = textwrap.fill(
            "Shared settings across all trained models: 3-agent D3QN ensemble (Algorithm 1, Wang et al. 2026); base reward preference exponents "
            "lambda = [(1.8, 0.2), (1.0, 1.0), (0.2, 1.8)]; batch_size = 512; replay_capacity = 500,000; epsilon = 0.4 to 0.1 (decay 0.995); max_grad_norm = 10.0. "
            "In column 4, g = gamma, lr = learning rate, t = tau; in column 2, d = Huber delta. State mode 'paper' uses 11 features; 'paper_ci' adds current grid CI (12 features).",
            width=138,
        )
        fig.text(0.045, 0.522, shared_txt, fontsize=7.3, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.28)

        # Bottom half: Table 3 Physical Rack Mapping
        fig.text(0.045, 0.440, "Table 3 — Unified Marconi100 Virtual Cluster Partition Mapped to Physical Racks (976 Active Nodes / 3,904 GPUs)", fontsize=9.8, fontweight="bold", color=BLACK, family=FONT_FAMILY)
        ax_t3 = fig.add_axes([0.045, 0.095, 0.91, 0.330])
        labels_n = topology["node_labels"]
        idx_n = 0
        r_3 = []
        for vc_i, cnt in enumerate(topology["node_counts"]):
            chunk = labels_n[idx_n : idx_n + cnt]
            idx_n += cnt
            r0, r1 = chunk[0] // 20, chunk[-1] // 20
            row_desc = "Row Y=2" if r1 <= 17 else ("Row Y=2 to Y=6" if r0 <= 17 else ("Row Y=6" if r1 <= 32 else ("Row Y=6 to Y=10" if r0 <= 32 else "Row Y=10")))
            r_3.append([
                f"VC {vc_i}",
                f"{cnt}",
                f"{cnt * 4:,}",
                f"{chunk[0]} – {chunk[-1]}",
                f"Racks {r0} – {r1}",
                row_desc,
                f"{topology['carbon_multipliers'][vc_i]:.4f}",
            ])
        h_3 = ["Virtual Cluster", "Nodes", "GPUs", "Physical Node IDs", "Physical Racks", "Room Row(s)", "CI Multiplier"]
        w_3 = [0.13, 0.09, 0.10, 0.16, 0.16, 0.20, 0.16]
        _draw_plain_table(ax_t3, h_3, r_3, w_3, font_size=7.7, header_height=0.12, row_height=0.098, left_align_cols={0, 4, 5})
        t3_note = textwrap.fill(
            "Note: Physical nodes 3, 4, 5, and 6 (Rack 0 login/service nodes) do not appear in Marconi100 compute logs, leaving 976 active compute nodes "
            "(20 nodes per rack). VC 2 (1.0082) and VC 3 (1.0033) have the lowest CI multipliers (21.1% of total GPU capacity combined).",
            width=138,
        )
        fig.text(0.045, 0.092, t3_note, fontsize=7.4, color=DARK_GRAY, va="top", family=FONT_FAMILY, linespacing=1.28)

        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # ====================================================================
        # PAGES 6–12: Core Comparative Plots (Figs. 1–7)
        # ====================================================================
        plot_pages = [
            (
                "Figure 1 — Multi-Day D3QN Training Stability Ablation",
                "Figure 1. Training QoS and TD Loss: Baseline MSE vs. Stabilized Huber + LayerNorm (3,000 Iterations)",
                "30-day May training comparison (approx. 12.4M environment steps)",
                PAPER_FIGS_DIR / "fig4b_stability_ablation.png",
                "Left: Baseline MSE configuration (gamma=0.99, LR=2e-4, no LayerNorm) exhibits Q-value divergence near iteration 1,800, with temporal-difference (TD) loss rising to ~2.58e7 and training QoS declining from ~0.90 to ~0.20. Right: Stabilized configuration (Huber delta=10, LayerNorm, gamma=0.95, LR=1e-4, tau=0.005) maintains stable TD loss (~0.08) and training QoS across all 3,000 iterations, reaching peak June validation at iteration 2,500.",
            ),
            (
                "Figure 2 — Running GPUs Over Time",
                "Figure 2. Total Running GPUs Over Time Across 4 Congestion Regimes (All 10 Algorithms)",
                "36-hour window (cohort plus pre-day running jobs), 30-minute bin averages",
                PLOTS_DIR / "running_gpus_all_days.png",
                "Active GPU count over 36 hours for all 10 algorithms on the unified topology. On Mild (2021-06-29) and Light (2021-07-17) days, non-congested algorithms start jobs immediately and therefore show overlapping GPU counts. On Moderate (2021-07-14) and Heavy (2021-07-08) days, FIFO and Smart Heuristic saturate at 3,904 GPUs during peak hours, whereas Huber EDRL policies moderate peak GPU usage while avoiding the long backlog of Historical Log and Single-Day MSE.",
            ),
            (
                "Figure 3 — Instantaneous Carbon Emission Rate Over Time",
                "Figure 3. Cohort Carbon Emission Rate (kg CO2/hr) and IT-NO Grid CI Over Time",
                "5-minute integrated VC-weighted cohort emissions aggregated into 30-minute bins",
                PLOTS_DIR / "carbon_rate_all_days.png",
                "Instantaneous cohort carbon emission rate (left axis) plotted alongside IT-NO grid carbon intensity (right axis, shaded background) over 36 hours. On Moderate (2021-07-14) and Heavy (2021-07-08) days, EDRL Balanced and Carbon-Focused (Huber) lower peak emission rates by ~100–200 kg CO2/hr during high-CI periods compared with FIFO and Smart Heuristic.",
            ),
            (
                "Figure 4 — Cumulative Carbon Emissions Over Time",
                "Figure 4. Cumulative Cohort Carbon Emissions (kg CO2) Over the 36-Hour Window",
                "Running sum of cohort carbon emissions across all 10 algorithms",
                PLOTS_DIR / "cumulative_carbon_all_days.png",
                "Cumulative cohort CO2 emissions over 36 hours. Note that algorithms with makespans exceeding 36 hours (such as Historical Log, Single-Day MSE, and deferred RL jobs) emit additional carbon beyond the 36-hour display window; full cohort totals through final job completion are reported in Tables 1A and 1B.",
            ),
            (
                "Figure 5 — Spatial Virtual Cluster Routing Breakdown",
                "Figure 5. Share of Total Job Energy Routed to Each Virtual Cluster (VC 0 – VC 7)",
                "Virtual clusters ordered from lowest CI multiplier (VC 3: 1.003) to highest (VC 5: 1.183)",
                PLOTS_DIR / "vc_routing_breakdown.png",
                "Percentage of total job energy assigned to each VC per algorithm and day. On Mild and Light days, FIFO routes ~90% of energy to VC 0 (CI multiplier 1.127) because VC 0 is selected first on earliest-finish ties. Huber EDRL policies direct 55%–73% of energy to the three lowest-CI clusters (VC 3, VC 2, VC 1) on light days and 40%–55% on moderate/heavy days.",
            ),
            (
                "Figure 6 — Carbon Emission vs. Mean QoS Trade-Off",
                "Figure 6. Total Cohort Carbon Emission vs. Per-Day Mean QoS (Inverted X-Axis)",
                "Lower carbon emissions appear to the right; higher Mean QoS appears toward the top",
                PLOTS_DIR / "tradeoff_scatter_all_days.png",
                "Comparison of total cohort CO2 (horizontal axis, inverted) and per-day unweighted Mean QoS (vertical axis) across all 10 algorithms. On Mild and Light days, Smart Heuristic achieves the lowest carbon due to abundant idle capacity in clean VCs. On Moderate and Heavy days, Huber EDRL policies achieve lower carbon and/or substantially higher Mean QoS than FIFO, Round-Robin, and Smart Heuristic.",
            ),
            (
                "Figure 7 — Queue Wait-Time Distribution (Heavy Congestion)",
                "Figure 7. Wait-Time CDF and Mean / P95 Queue Wait Time on Heavy Congestion Day (2021-07-08)",
                "Individual job queue waiting times across 5,016 jobs",
                PLOTS_DIR / "wait_time_cdf_heavy_july08.png",
                "Left: Empirical cumulative distribution function (CDF) of job wait times (0–24 hours). EDRL QoS-Focused starts ~50% of jobs with zero wait compared to ~25% for FIFO and Smart Heuristic, explaining its higher Mean QoS (0.5447 vs 0.3404). Right: Mean and P95 wait times in hours. EDRL Balanced records 4.6 h mean wait (16,666 s) and 17.3 h P95 wait, whereas Historical Log reaches 188 h P95 wait.",
            ),
        ]

        for offset, (hdr, ttl, sub, img_p, cap) in enumerate(plot_pages):
            _add_image_page(pdf, hdr, ttl, sub, img_p, cap, 6 + offset, total_pages)

        # ====================================================================
        # PAGES 13–16: Appendices A–D — Single-Day 3-Panel Breakdowns
        # ====================================================================
        appendix_days = [
            ("2021-06-29", "Appendix A — Single-Day 36-Hour Breakdown: Mild Congestion (2021-06-29)", "2,223 jobs, 14% average GPU utilization (June validation day)"),
            ("2021-07-17", "Appendix B — Single-Day 36-Hour Breakdown: Light Congestion (2021-07-17)", "2,657 jobs, 12% average GPU utilization (unseen July test day)"),
            ("2021-07-14", "Appendix C — Single-Day 36-Hour Breakdown: Moderate Congestion (2021-07-14)", "2,128 jobs, 54% average GPU utilization (unseen July test day)"),
            ("2021-07-08", "Appendix D — Single-Day 36-Hour Breakdown: Heavy Congestion (2021-07-08)", "5,016 jobs, 100% peak GPU saturation (unseen July test day)"),
        ]
        for idx, (day, ttl, sub) in enumerate(appendix_days):
            _add_image_page(
                pdf,
                f"Appendix — Single-Day 3-Panel View ({day})",
                ttl,
                sub,
                PLOTS_DIR / f"detail_{day}.png",
                f"Three-panel 36-hour comparison for {day} on the unified topology: (top) total running GPUs, (middle) instantaneous cohort carbon emission rate with IT-NO grid CI overlay, and (bottom) cumulative cohort carbon emissions within the 36-hour window.",
                13 + idx,
                total_pages,
            )

    print(f"SUCCESS: Wrote {total_pages}-page plain B&W PDF report to {PDF_PATH}")


if __name__ == "__main__":
    build_pdf()
