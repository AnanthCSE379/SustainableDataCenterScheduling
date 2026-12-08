"""Generate a plain black-and-white PDF with:
  Page 1: Multi-seed, multi-grid, causal carbon forecaster results + cross-grid deviation.
  Page 2: Carbon forecaster vs. oracle performance and exact relative performance loss.

Reads all values directly from results/carbon_forecaster_eval.json (zero hardcoded numbers)
and writes results/multiseed_multigrid_forecaster_tables.pdf.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "results/multiseed_multigrid_forecaster_tables.pdf"

FC_LABELS = {
    "oracle": "Oracle",
    "gbdt_xgb": "GBDT",
    "lstm_seq72": "LSTM",
    "persistence_24h": "Persist. 24h",
}


def _ms(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def _build_page1_rows(fc_data: dict) -> list[list[str]]:
    rows: list[list[str]] = []

    # Collect per-grid means for cross-grid deviation summary
    cross_grid: dict[tuple[str, str], dict[str, list[float]]] = {}

    for grid in ("IT-NO", "DE", "GB"):
        rows.append([f"Grid: {grid}", "", "", "", "", "", "", "", ""])
        summ = fc_data["grids"][grid]["july_28d_summary"]

        for fc in ("oracle", "gbdt_xgb", "lstm_seq72", "persistence_24h"):
            s = summ[fc]
            fc_lbl = FC_LABELS[fc]

            # 1. Model 10 Native (3 seeds)
            e3 = s["exp10_native_3seed"]
            c_m, c_sd = _ms(e3["vs_fifo_pct"]["per_seed"])
            sp_m, _ = _ms(e3["sp_cf_pct"]["per_seed"])
            tm_m, _ = _ms(e3["tm_ci_pct"]["per_seed"])
            q_m, q_sd = _ms(e3["mean_qos_pooled"]["per_seed"])
            p_m, _ = _ms(e3["p95_wait_h"]["per_seed"])
            sc_m, sc_sd = _ms(e3["avg_score"]["per_seed"])
            rows.append([
                grid,
                fc_lbl,
                "Model 10 Native (3s)",
                f"{c_m:+.2f}% +/- {c_sd:.2f}",
                f"{sp_m:+.2f}%",
                f"{tm_m:+.2f}%",
                f"{q_m:.4f} +/- {q_sd:.4f}",
                f"{p_m:.2f}",
                f"{sc_m:.2f} +/- {sc_sd:.2f}",
            ])
            cg = cross_grid.setdefault((fc, "Model 10 Native"), dict(co2=[], qos=[], p95=[], sc=[]))
            cg["co2"].append(c_m)
            cg["qos"].append(q_m)
            cg["p95"].append(p_m)
            cg["sc"].append(sc_m)

            # 2. Model 10 Zero-Shot IT->GB (3 seeds) on GB
            if grid == "GB":
                ez = s["exp10_zs_it_3seed"]
                zc_m, zc_sd = _ms(ez["vs_fifo_pct"]["per_seed"])
                zsp_m, _ = _ms(ez["sp_cf_pct"]["per_seed"])
                ztm_m, _ = _ms(ez["tm_ci_pct"]["per_seed"])
                zq_m, zq_sd = _ms(ez["mean_qos_pooled"]["per_seed"])
                zp_m, _ = _ms(ez["p95_wait_h"]["per_seed"])
                zsc_m, zsc_sd = _ms(ez["avg_score"]["per_seed"])
                rows.append([
                    grid,
                    fc_lbl,
                    "Model 10 ZS IT->GB (3s)",
                    f"{zc_m:+.2f}% +/- {zc_sd:.2f}",
                    f"{zsp_m:+.2f}%",
                    f"{ztm_m:+.2f}%",
                    f"{zq_m:.4f} +/- {zq_sd:.4f}",
                    f"{zp_m:.2f}",
                    f"{zsc_m:.2f} +/- {zsc_sd:.2f}",
                ])

            # 3. Carbon-Aware EASY
            ce = s["carbon_easy_t16_c48"]
            rows.append([
                grid,
                fc_lbl,
                "Carbon-Aware EASY",
                f"{ce['vs_fifo_pct']:+.2f}%",
                f"{ce['sp_cf_pct']:+.2f}%",
                f"{ce['tm_ci_pct']:+.2f}%",
                f"{ce['mean_qos_pooled']:.4f}",
                f"{ce['p95_wait_h']:.2f}",
                f"{ce['avg_score']:.2f}",
            ])
            cg_ce = cross_grid.setdefault((fc, "Carbon-Aware EASY"), dict(co2=[], qos=[], p95=[], sc=[]))
            cg_ce["co2"].append(float(ce["vs_fifo_pct"]))
            cg_ce["qos"].append(float(ce["mean_qos_pooled"]))
            cg_ce["p95"].append(float(ce["p95_wait_h"]))
            cg_ce["sc"].append(float(ce["avg_score"]))

    # Cross-grid deviation summary (mean +/- sample std across IT-NO, DE, GB)
    rows.append(["Cross-Grid Summary (Mean +/- SD across IT-NO, DE, GB)", "", "", "", "", "", "", "", ""])
    for fc in ("oracle", "gbdt_xgb", "lstm_seq72", "persistence_24h"):
        fc_lbl = FC_LABELS[fc]
        for sched_lbl in ("Model 10 Native", "Carbon-Aware EASY"):
            d = cross_grid[(fc, sched_lbl)]
            c_m, c_sd = _ms(d["co2"])
            q_m, q_sd = _ms(d["qos"])
            p_m, p_sd = _ms(d["p95"])
            sc_m, sc_sd = _ms(d["sc"])
            rows.append([
                "3-Grid",
                fc_lbl,
                sched_lbl,
                f"{c_m:+.2f}% +/- {c_sd:.2f}",
                "-",
                "-",
                f"{q_m:.4f} +/- {q_sd:.4f}",
                f"{p_m:.2f} +/- {p_sd:.2f}",
                f"{sc_m:.2f} +/- {sc_sd:.2f}",
            ])
    return rows


def _build_page2_rows(fc_data: dict) -> list[list[str]]:
    rows: list[list[str]] = []

    for grid in ("IT-NO", "DE", "GB"):
        g_obj = fc_data["grids"][grid]
        acc = g_obj["forecast_accuracy_july_28d"]
        summ = g_obj["july_28d_summary"]
        rows.append([f"Grid: {grid}", "", "", "", "", "", "", "", "", ""])

        for fc in ("gbdt_xgb", "lstm_seq72", "persistence_24h"):
            o = acc[fc]["overall_48h"]
            fc_tag = f"{FC_LABELS[fc]} ({o['mae_g']:.1f}g / {o['mape_pct']:.1f}%)"

            entries: list[tuple[str, float, float, float, float, float, float]] = []
            # Helper for seed group vs dict
            def _extract_group(key: str) -> tuple[float, float, float]:
                e = summ["oracle"][key]
                o_save = -float(np.mean(e["vs_fifo_pct"]["per_seed"]))
                o_qos = float(np.mean(e["mean_qos_pooled"]["per_seed"]))
                o_sc = float(np.mean(e["avg_score"]["per_seed"]))
                return o_save, o_qos, o_sc

            def _extract_group_fc(key: str) -> tuple[float, float, float]:
                e = summ[fc][key]
                f_save = -float(np.mean(e["vs_fifo_pct"]["per_seed"]))
                f_qos = float(np.mean(e["mean_qos_pooled"]["per_seed"]))
                f_sc = float(np.mean(e["avg_score"]["per_seed"]))
                return f_save, f_qos, f_sc

            o_s, o_q, o_sc = _extract_group("exp10_native_3seed")
            f_s, f_q, f_sc = _extract_group_fc("exp10_native_3seed")
            entries.append(("Model 10 Native (3s)", o_s, f_s, o_q, f_q, o_sc, f_sc))

            if grid == "GB":
                o_s, o_q, o_sc = _extract_group("exp10_zs_it_3seed")
                f_s, f_q, f_sc = _extract_group_fc("exp10_zs_it_3seed")
                entries.append(("Model 10 ZS IT->GB (3s)", o_s, f_s, o_q, f_q, o_sc, f_sc))

            for lbl, key in (("Carbon-Aware EASY", "carbon_easy_t16_c48"), ("K8s Filter-Score ST", "k8s_st_frozen")):
                or_r = summ["oracle"][key]
                fc_r = summ[fc][key]
                entries.append((
                    lbl,
                    -float(or_r["vs_fifo_pct"]),
                    -float(fc_r["vs_fifo_pct"]),
                    float(or_r["mean_qos_pooled"]),
                    float(fc_r["mean_qos_pooled"]),
                    float(or_r["avg_score"]),
                    float(fc_r["avg_score"]),
                ))

            for sched_lbl, o_save, f_save, o_qos, f_qos, o_sc, f_sc in entries:
                abs_loss = f_save - o_save  # negative = lost saving in pp
                rel_loss = 100.0 * (f_save - o_save) / max(o_save, 1e-9)
                retained = 100.0 * f_save / max(o_save, 1e-9)
                dq = f_qos - o_qos
                dsc = f_sc - o_sc
                rows.append([
                    grid,
                    fc_tag,
                    sched_lbl,
                    f"{o_save:.2f}%",
                    f"{f_save:.2f}%",
                    f"{abs_loss:+.2f} pp",
                    f"{rel_loss:+.1f}%",
                    f"{retained:.1f}%",
                    f"{dq:+.4f}",
                    f"{dsc:+.2f}",
                ])
    return rows


def _render_page(
    pdf: PdfPages,
    title: str,
    subtitle: str,
    headers: list[str],
    col_widths: list[float],
    rows: list[list[str]],
    left_cols: set[int],
    font_size: float,
) -> None:
    fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
    ax = fig.add_axes([0.025, 0.035, 0.95, 0.875])
    ax.axis("off")

    fig.text(0.025, 0.96, title, fontsize=11.0, fontweight="bold", color="black", ha="left", va="top", family="DejaVu Sans")
    fig.text(0.025, 0.933, subtitle, fontsize=7.8, color="black", ha="left", va="top", family="DejaVu Sans")

    cell_text = [headers] + rows
    table = ax.table(
        cellText=cell_text,
        colWidths=col_widths,
        loc="upper center",
        cellLoc="right",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)

    n_rows = len(rows)
    for (r_idx, c_idx), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        txt = cell.get_text()
        txt.set_color("black")
        txt.set_family("DejaVu Sans")
        txt.set_fontsize(font_size)

        if c_idx in left_cols:
            txt.set_ha("left")
            cell.PAD = 0.015
        else:
            txt.set_ha("right")
            cell.PAD = 0.025

        if r_idx == 0:
            txt.set_weight("bold")
            cell.set_linewidth(0.9)
            cell.visible_edges = "TB"
        else:
            is_group = rows[r_idx - 1][1] == ""
            if is_group:
                txt.set_weight("bold")
                cell.set_linewidth(0.7)
                cell.visible_edges = "TB"
            else:
                cell.visible_edges = "B"
                cell.set_linewidth(0.25)

    for c_idx in range(len(headers)):
        c = table[(n_rows, c_idx)]
        c.visible_edges = "B"
        c.set_linewidth(0.9)

    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def main() -> None:
    fc_data = json.loads((ROOT / "results/carbon_forecaster_eval.json").read_text())

    p1_headers = [
        "Grid",
        "Forecast",
        "Scheduler",
        "CO2 vs FIFO",
        "Spatial",
        "Temporal",
        "QoS",
        "P95 (h)",
        "Score*",
    ]
    p1_widths = [0.065, 0.095, 0.20, 0.165, 0.075, 0.075, 0.145, 0.075, 0.105]
    p1_rows = _build_page1_rows(fc_data)

    p2_headers = [
        "Grid",
        "Forecaster (48h MAE / MAPE)",
        "Scheduler",
        "Oracle Saved",
        "Forecast Saved",
        "Abs. Loss",
        "Rel. Loss",
        "Retained",
        "QoS Delta",
        "Score Delta",
    ]
    p2_widths = [0.055, 0.215, 0.175, 0.085, 0.09, 0.08, 0.075, 0.075, 0.075, 0.075]
    p2_rows = _build_page2_rows(fc_data)

    with PdfPages(OUT_PDF) as pdf:
        _render_page(
            pdf,
            "Table 1: Multi-Seed, Multi-Grid & Causal Carbon Forecaster Results (28 Unseen July Days)",
            "Mean +/- sample SD (ddof=1, 3 seeds). *Score = 0.5 * (QoS * 100 + CO2_Saved_vs_FIFO_%). Billed on ground-truth grid CI.",
            p1_headers,
            p1_widths,
            p1_rows,
            left_cols={0, 1, 2},
            font_size=6.8,
        )
        _render_page(
            pdf,
            "Table 2: Causal Carbon Forecaster vs. Oracle Performance & Relative Loss (28 Unseen July Days)",
            "Abs. Loss = Forecast_Saved - Oracle_Saved (pp). Rel. Loss = 100 * (Forecast_Saved - Oracle_Saved) / Oracle_Saved. Retained = 100 * Forecast_Saved / Oracle_Saved.",
            p2_headers,
            p2_widths,
            p2_rows,
            left_cols={0, 1, 2},
            font_size=6.9,
        )

    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
