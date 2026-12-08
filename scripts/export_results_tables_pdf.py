"""Generate a plain black-and-white PDF with 3 separate tables (IT-NO, DE, GB).

Reads all verified 28-day unseen July metrics directly from results/*.json
(zero hardcoded numbers) and writes results/benchmark_tables_all_grids.pdf.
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
OUT_PDF = ROOT / "results/benchmark_tables_all_grids.pdf"


def _score(vs_fifo_pct: float, qos: float) -> float:
    return 0.5 * (qos * 100.0 + (-vs_fifo_pct))


def _row(
    name: str,
    co2_kg: float,
    vs_fifo: float,
    sp_cf: float,
    tm_ci: float,
    qos: float,
    ce_qos: float,
    *,
    is_group: bool = False,
) -> list[str]:
    if is_group:
        return [name, "", "", "", "", "", "", ""]
    dq = qos - ce_qos
    sc = _score(vs_fifo, qos)
    return [
        name,
        f"{co2_kg:,.1f}",
        f"{vs_fifo:+.2f}%",
        f"{sp_cf:+.2f}%",
        f"{tm_ci:+.2f}%",
        f"{qos:.4f}",
        f"{dq:+.4f}",
        f"{sc:.2f}",
    ]


def _build_itno_rows() -> list[list[str]]:
    b_it = json.loads((ROOT / "results/full_july_28day_benchmark.json").read_text())["pooled"]
    ef = b_it["earliest_finish"]
    ef_co2, ef_cf, ef_ci = float(ef["cohort_carbon_kg"]), float(ef["avg_cf"]), float(ef["avg_ci"])

    fc_it = json.loads((ROOT / "results/carbon_forecaster_eval.json").read_text())["grids"]["IT-NO"]["july_28d_summary"]
    ce_ref = fc_it["oracle"]["carbon_easy_t16_c48"]
    ce_qos = float(ce_ref["mean_qos_pooled"])

    sef_pc = json.loads((ROOT / "results/sef_and_power_cap_eval.json").read_text())["july_test_it_no"]
    fs = json.loads((ROOT / "results/filter_score_eval.json").read_text())["july_28d_pooled"]
    cs = json.loads((ROOT / "results/carbon_scaler_eval.json").read_text())["july_test_it_no"]
    m8 = json.loads((ROOT / "results/exp8_multiseed_summary.json").read_text())["ws_qos_step_gh16_ce"]["mean"]
    m12 = json.loads((ROOT / "results/exp12_maskable_ppo_ensemble_48h/july_28day_eval.json").read_text())["policies"]
    cv = json.loads((ROOT / "results/cvar_lagrangian_eval.json").read_text())["july_28d_pooled"]

    def from_core(label: str, key: str) -> list[str]:
        r = b_it[key]
        co2 = float(r["cohort_carbon_kg"])
        vs = 100.0 * (co2 - ef_co2) / ef_co2
        sp = 100.0 * (float(r["avg_cf"]) - ef_cf) / ef_cf
        tm = 100.0 * (float(r["avg_ci"]) - ef_ci) / ef_ci
        return _row(label, co2, vs, sp, tm, float(r["mean_qos_pooled"]), ce_qos)

    def from_dict(label: str, r: dict) -> list[str]:
        co2 = float(r["cohort_carbon_kg"])
        vs = float(r["vs_fifo_pct"] if "vs_fifo_pct" in r else r["vs_ef_pct"])
        sp = float(r["sp_cf_pct"])
        tm = float(r["tm_ci_pct"])
        qos = float(r["mean_qos_pooled"])
        return _row(label, co2, vs, sp, tm, qos, ce_qos)

    def from_seed_group(label: str, g: dict) -> list[str]:
        return _row(
            label,
            float(g["cohort_carbon_kg"]["mean"]),
            float(g["vs_fifo_pct"]["mean"]),
            float(g["sp_cf_pct"]["mean"]),
            float(g["tm_ci_pct"]["mean"]),
            float(g["mean_qos_pooled"]["mean"]),
            ce_qos,
        )

    rows: list[list[str]] = []
    rows.append(_row("Standard HPC & Queue Baselines", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(from_core("Earliest-Finish (FIFO)", "earliest_finish"))
    rows.append(from_core("EASY-Backfill", "easy_backfill"))
    rows.append(from_core("SJF", "sjf"))
    rows.append(from_core("Round-Robin", "round_robin"))
    rows.append(from_core("Cleanest-Idle", "cleanest_idle"))
    rows.append(from_core("Lowest-Carbon", "lowest_carbon"))
    rows.append(from_dict("Carbon-Aware EASY (t16, 48h) [Oracle]", fc_it["oracle"]["carbon_easy_t16_c48"]))
    rows.append(from_dict("Carbon-Aware EASY [GBDT Forecast]", fc_it["gbdt_xgb"]["carbon_easy_t16_c48"]))
    rows.append(from_dict("Carbon-Aware EASY [LSTM Forecast]", fc_it["lstm_seq72"]["carbon_easy_t16_c48"]))
    rows.append(from_dict("Carbon-Aware EASY [24h Persistence]", fc_it["persistence_24h"]["carbon_easy_t16_c48"]))

    rows.append(_row("Energy-Ordered (SEF) & Power-Capping (TPDS '25)", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(from_dict("SEF (VC index)", sef_pc["sef_idx"]))
    rows.append(from_dict("SEF (cleanest VC)", sef_pc["sef_clean"]))
    rows.append(from_dict("EASY-SEF (cleanest VC)", sef_pc["easy_sef_clean"]))
    rows.append(from_dict("Carbon-EASY-SEF (t16, 48h)", sef_pc["csef_t16_c48"]))
    rows.append(from_dict("EASY+PC SAF (p50, cleanest)", sef_pc["epc_saf_p50_q60_cln"]))
    rows.append(from_dict("Knapsack Stretch+BF (p50, cleanest)", sef_pc["knap_sbf_p50_q60_cln"]))
    rows.append(from_dict("Knapsack Stretch+BF (p35, cleanest)", sef_pc["knap_sbf_p35_q60_cln"]))

    rows.append(_row("Kubernetes Filter-Score & CarbonScaler (POMACS '23)", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(from_dict("K8s Filter-Score LeastAllocated", fs["k8s_least_allocated"]))
    rows.append(from_dict("K8s Filter-Score MostAllocated", fs["k8s_most_allocated"]))
    rows.append(from_dict("K8s Filter-Score Carbon-Wait-Soft", fs["k8s_carbon_wait_soft"]))
    rows.append(from_dict("K8s Filter-Score ST (June frozen) [Oracle]", fc_it["oracle"]["k8s_st_frozen"]))
    rows.append(from_dict("K8s Filter-Score ST [GBDT Forecast]", fc_it["gbdt_xgb"]["k8s_st_frozen"]))
    rows.append(from_dict("CarbonScaler Vanilla (0-slack, 2x Amdahl)", cs["van_m2_a85_s0"]))
    rows.append(from_dict("CarbonScaler Vanilla (4x Linear, 48h)", cs["van_m4_lin_c48_t16"]))
    rows.append(from_dict("CarbonScaler Spatial Suspend-Resume (48h)", cs["ne_t16_c48"]))
    rows.append(from_dict("CarbonScaler Spatial 4x Elastic (Linear, 48h)", cs["el_m4_lin_c48_t16"]))

    rows.append(_row("RL Models (Model 8, Model 10, Model 11/12, CVaR-Lag)", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(_row("Model 8 (Exp8 Flat D3QN + W(s), 5-seed) [Oracle]", float(m8["co2_kg"]), float(m8["vs_fifo_pct"]), float(m8["sp_cf_pct"]), float(m8["tm_ci_pct"]), float(m8["qos"]), ce_qos))
    rows.append(from_dict("Model 10 (Exp10 AC-D3QN + W(s), seed 0) [Oracle]", fc_it["oracle"]["exp10_native_s0"]))
    rows.append(from_seed_group("Model 10 (Exp10 AC-D3QN + W(s), 3-seed) [Oracle]", fc_it["oracle"]["exp10_native_3seed"]))
    rows.append(from_dict("Model 10 (Exp10 AC-D3QN + W(s), seed 0) [GBDT]", fc_it["gbdt_xgb"]["exp10_native_s0"]))
    rows.append(from_seed_group("Model 10 (Exp10 AC-D3QN + W(s), 3-seed) [GBDT]", fc_it["gbdt_xgb"]["exp10_native_3seed"]))
    rows.append(from_seed_group("Model 10 (Exp10 AC-D3QN + W(s), 3-seed) [LSTM]", fc_it["lstm_seq72"]["exp10_native_3seed"]))
    rows.append(from_seed_group("Model 10 (Exp10 AC-D3QN + W(s), 3-seed) [Persist.]", fc_it["persistence_24h"]["exp10_native_3seed"]))
    p12 = m12["ws_qos_ce_gh16"]
    rows.append(_row("Model 11/12 (MaskablePPO Ens. + W(s)) [Oracle]", float(p12["co2_kg"]), float(p12["vs_fifo_pct"]), float(p12["sp_cf_pct"]), float(p12["tm_ci_pct"]), float(p12["mean_qos"]), ce_qos))
    rows.append(from_dict("CVaR-Lagrangian AC-D3QN (d=0.65) [Oracle]", cv["oracle__cvar_d65"]))
    rows.append(from_dict("CVaR-Lagrangian AC-D3QN (d=0.78) [Oracle]", cv["oracle__cvar_d78"]))
    rows.append(from_dict("CVaR-Lagrangian AC-D3QN (d=0.90) [Oracle]", cv["oracle__cvar_d90"]))
    rows.append(from_dict("CVaR-Lagrangian AC-D3QN (d=0.65) [GBDT]", cv["gbdt_xgb__cvar_d65"]))
    return rows


def _build_de_or_gb_rows(grid: str) -> list[list[str]]:
    zs_base = json.loads((ROOT / "results/zero_shot_transfer_july_28day.json").read_text())["targets"][grid]["pooled"]
    ef = zs_base["earliest_finish"]
    ef_co2, ef_cf, ef_ci = float(ef["cohort_carbon_kg"]), float(ef["avg_cf"]), float(ef["avg_ci"])

    fc_g = json.loads((ROOT / "results/carbon_forecaster_eval.json").read_text())["grids"][grid]["july_28d_summary"]
    ce_ref = fc_g["oracle"]["carbon_easy_t16_c48"]
    ce_qos = float(ce_ref["mean_qos_pooled"])

    zs_exp10 = json.loads((ROOT / "results/exp10_zeroshot_3seeds_july28.json").read_text())[grid]

    def from_base(label: str, key: str) -> list[str]:
        r = zs_base[key]
        co2 = float(r["cohort_carbon_kg"])
        vs = 100.0 * (co2 - ef_co2) / ef_co2
        sp = 100.0 * (float(r["avg_cf"]) - ef_cf) / ef_cf
        tm = 100.0 * (float(r["avg_ci"]) - ef_ci) / ef_ci
        return _row(label, co2, vs, sp, tm, float(r["mean_qos_pooled"]), ce_qos)

    def from_dict(label: str, r: dict) -> list[str]:
        return _row(
            label,
            float(r["cohort_carbon_kg"]),
            float(r["vs_fifo_pct"]),
            float(r["sp_cf_pct"]),
            float(r["tm_ci_pct"]),
            float(r["mean_qos_pooled"]),
            ce_qos,
        )

    def from_seed_group(label: str, g: dict) -> list[str]:
        return _row(
            label,
            float(g["cohort_carbon_kg"]["mean"]),
            float(g["vs_fifo_pct"]["mean"]),
            float(g["sp_cf_pct"]["mean"]),
            float(g["tm_ci_pct"]["mean"]),
            float(g["mean_qos_pooled"]["mean"]),
            ce_qos,
        )

    rows: list[list[str]] = []
    rows.append(_row("Standard HPC & Queue Baselines", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(from_base("Earliest-Finish (FIFO)", "earliest_finish"))
    rows.append(from_base("EASY-Backfill", "easy_backfill"))
    rows.append(from_base("SJF", "sjf"))
    rows.append(from_base("Round-Robin", "round_robin"))
    rows.append(from_base("Cleanest-Idle", "cleanest_idle"))
    rows.append(from_base("Lowest-Carbon", "lowest_carbon"))
    rows.append(from_dict("Carbon-Aware EASY (t16, 48h) [Oracle]", fc_g["oracle"]["carbon_easy_t16_c48"]))
    rows.append(from_dict("Carbon-Aware EASY [GBDT Forecast]", fc_g["gbdt_xgb"]["carbon_easy_t16_c48"]))
    rows.append(from_dict("Carbon-Aware EASY [LSTM Forecast]", fc_g["lstm_seq72"]["carbon_easy_t16_c48"]))
    rows.append(from_dict("Carbon-Aware EASY [24h Persistence]", fc_g["persistence_24h"]["carbon_easy_t16_c48"]))

    rows.append(_row("Kubernetes Filter-Score (Spatio-Temporal)", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(from_dict("K8s Filter-Score ST (June frozen) [Oracle]", fc_g["oracle"]["k8s_st_frozen"]))
    rows.append(from_dict("K8s Filter-Score ST [GBDT Forecast]", fc_g["gbdt_xgb"]["k8s_st_frozen"]))
    rows.append(from_dict("K8s Filter-Score ST [LSTM Forecast]", fc_g["lstm_seq72"]["k8s_st_frozen"]))
    rows.append(from_dict("K8s Filter-Score ST [24h Persistence]", fc_g["persistence_24h"]["k8s_st_frozen"]))

    rows.append(_row("RL Models (Model 8 Zero-Shot, Model 10 Native & Zero-Shot)", 0, 0, 0, 0, 0, 0, is_group=True))
    rows.append(from_base(f"Model 8 (Exp8 Zero-Shot IT->{grid} + W(s)) [Oracle]", "zs_ws_gh16"))
    rows.append(from_dict("Model 10 (Exp10 Native, seed 0 + W(s)) [Oracle]", fc_g["oracle"]["exp10_native_s0"]))
    rows.append(from_seed_group("Model 10 (Exp10 Native, 3-seed + W(s)) [Oracle]", fc_g["oracle"]["exp10_native_3seed"]))
    rows.append(from_seed_group("Model 10 (Exp10 Native, 3-seed + W(s)) [GBDT]", fc_g["gbdt_xgb"]["exp10_native_3seed"]))
    rows.append(from_seed_group("Model 10 (Exp10 Native, 3-seed + W(s)) [LSTM]", fc_g["lstm_seq72"]["exp10_native_3seed"]))
    rows.append(from_seed_group("Model 10 (Exp10 Native, 3-seed + W(s)) [Persist.]", fc_g["persistence_24h"]["exp10_native_3seed"]))

    if grid == "GB":
        zs_s0 = zs_exp10["zs_it0_to_GB__ws_frozen_gh16"]
        rows.append(from_dict("Model 10 (Exp10 Zero-Shot IT->GB, seed 0) [Oracle]", zs_s0))
        rows.append(from_seed_group("Model 10 (Exp10 Zero-Shot IT->GB, 3-seed) [Oracle]", fc_g["oracle"]["exp10_zs_it_3seed"]))
        rows.append(from_seed_group("Model 10 (Exp10 Zero-Shot IT->GB, 3-seed) [GBDT]", fc_g["gbdt_xgb"]["exp10_zs_it_3seed"]))
        rows.append(from_seed_group("Model 10 (Exp10 Zero-Shot IT->GB, 3-seed) [LSTM]", fc_g["lstm_seq72"]["exp10_zs_it_3seed"]))
        rows.append(from_seed_group("Model 10 (Exp10 Zero-Shot IT->GB, 3-seed) [Persist.]", fc_g["persistence_24h"]["exp10_zs_it_3seed"]))
    else:
        zs_s0 = zs_exp10["zs_it0_to_DE__ws_frozen_gh16"]
        rows.append(from_dict("Model 10 (Exp10 Zero-Shot IT->DE, seed 0) [Oracle]", zs_s0))
        vals = [zs_exp10[k] for k in sorted(zs_exp10.keys()) if "ws_frozen_gh16" in k]
        rows.append(
            _row(
                "Model 10 (Exp10 Zero-Shot IT->DE, 3-seed) [Oracle]",
                float(np.mean([r["cohort_carbon_kg"] for r in vals])),
                float(np.mean([r["vs_fifo_pct"] for r in vals])),
                float(np.mean([r["sp_cf_pct"] for r in vals])),
                float(np.mean([r["tm_ci_pct"] for r in vals])),
                float(np.mean([r["mean_qos_pooled"] for r in vals])),
                ce_qos,
            )
        )
    return rows


def _render_table_page(pdf: PdfPages, title: str, rows: list[list[str]]) -> None:
    headers = [
        "Algorithm",
        "Raw CO2 (kg)",
        "vs FIFO",
        "Spatial",
        "Temporal",
        "QoS",
        "QoS vs C-EASY",
        "Score*",
    ]
    col_widths = [0.37, 0.11, 0.085, 0.085, 0.085, 0.075, 0.11, 0.08]

    n_rows = len(rows)
    # Landscape letter: 11 x 8.5 in
    fig = plt.figure(figsize=(11.0, 8.5), facecolor="white")
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.87])
    ax.axis("off")

    fig.text(
        0.03,
        0.955,
        title,
        fontsize=11.5,
        fontweight="bold",
        color="black",
        ha="left",
        va="top",
        family="DejaVu Sans",
    )
    fig.text(
        0.03,
        0.928,
        "*Score = 0.5 * (QoS * 100 + CO2_Saved_vs_FIFO_%)   |   28 Unseen July Days (N = 259,091 jobs)",
        fontsize=8.2,
        color="black",
        ha="left",
        va="top",
        family="DejaVu Sans",
    )

    cell_text = [headers] + rows
    table = ax.table(
        cellText=cell_text,
        colWidths=col_widths,
        loc="upper center",
        cellLoc="right",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    table.auto_set_font_size(False)
    font_size = 7.4 if n_rows > 30 else 8.2

    for (r_idx, c_idx), cell in table.get_celld().items():
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.set_linewidth(0.4)
        txt = cell.get_text()
        txt.set_color("black")
        txt.set_family("DejaVu Sans")
        txt.set_fontsize(font_size)

        if c_idx == 0:
            txt.set_ha("left")
            cell.PAD = 0.02
        else:
            txt.set_ha("right")
            cell.PAD = 0.03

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

    # Bold bottom rule on last row
    for c_idx in range(len(headers)):
        c = table[(n_rows, c_idx)]
        c.visible_edges = "B"
        c.set_linewidth(0.9)

    pdf.savefig(fig, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT_PDF) as pdf:
        _render_table_page(pdf, "Grid 1: IT-NO (Northern Italy)", _build_itno_rows())
        _render_table_page(pdf, "Grid 2: DE (Germany)", _build_de_or_gb_rows("DE"))
        _render_table_page(pdf, "Grid 3: GB (Great Britain)", _build_de_or_gb_rows("GB"))
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    main()
