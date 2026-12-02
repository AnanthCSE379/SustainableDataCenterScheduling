"""Compare Germany (DE) vs Northern Italy (IT-NO) 5-min carbon intensity swings (Apr-Jul 2021)
and compute exact 28-day July Marconi100 temporal oracle ceilings for both grids.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import Carbon, case_jobs, load_dataset

IT_CSV = ROOT / "data/external/carbon_emissions_data_15m.csv"
DE_CSV = ROOT / "data/external/carbon_emissions_DE_5m.csv"
OUT_PNG = ROOT / "results/broader_analysis/plots/de_vs_itno_ci_swings.png"


def load_ci_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["datetime", "carbonIntensity", "zone"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    return df


def to_carbon(df: pd.DataFrame) -> Carbon:
    times = df["datetime"].astype("int64").to_numpy() / 1e9
    vals = df["carbonIntensity"].to_numpy(dtype=np.float64)
    return Carbon(times, vals)


def main():
    it_df = load_ci_df(IT_CSV)
    de_df = load_ci_df(DE_CSV)

    print("=== SUMMARY STATS (Apr-Jul 2021, 5-min samples) ===")
    for name, df in [("IT-NO (Italy)", it_df), ("DE (Germany) ", de_df)]:
        v = df["carbonIntensity"].to_numpy(dtype=float)
        # Daily min-max swing
        daily = df.groupby(df["datetime"].dt.date)["carbonIntensity"].agg(["min", "max", "mean"])
        daily_drop = (1.0 - daily["min"] / daily["max"]) * 100.0
        print(
            f"{name} | N={len(v):5d} | mean={v.mean():5.1f} std={v.std():5.1f} "
            f"min={v.min():5.1f} max={v.max():5.1f} g/kWh | "
            f"avg daily peak->trough drop={daily_drop.mean():4.1f}% (max={daily_drop.max():4.1f}%)"
        )

    print("\n=== HORIZON DROP PROBABILITIES (Apr-Jul 2021) ===")
    horizons_min = [15, 60, 180, 360, 720, 1440]
    h_labels = ["15m", "1h", "3h", "6h", "12h", "24h"]
    drop_stats = {"IT-NO": {"ge15": [], "ge25": [], "mean_drop": []}, "DE": {"ge15": [], "ge25": [], "mean_drop": []}}
    for tag, df in [("IT-NO", it_df), ("DE", de_df)]:
        v = df["carbonIntensity"].to_numpy(dtype=float)
        print(f"  {tag}:")
        for hm, hl in zip(horizons_min, h_labels):
            step = hm // 5
            # Best (minimum) CI reachable within [t, t + h] vs CI(t)
            # Rolling forward min over next `step` samples
            n = len(v) - step
            # Vectorized sliding window min via pandas
            rev_min = pd.Series(v[::-1]).rolling(step + 1, min_periods=1).min().to_numpy()[::-1][:n]
            best_drop_pct = (1.0 - rev_min / np.maximum(v[:n], 1.0)) * 100.0
            ge15 = float((best_drop_pct >= 15.0).mean() * 100.0)
            ge25 = float((best_drop_pct >= 25.0).mean() * 100.0)
            md = float(best_drop_pct.mean())
            drop_stats[tag]["ge15"].append(ge15)
            drop_stats[tag]["ge25"].append(ge25)
            drop_stats[tag]["mean_drop"].append(md)
            print(f"    <={hl:3s}: avg best drop={md:5.2f}% | P(drop>=15%)={ge15:5.1f}% | P(drop>=25%)={ge25:5.1f}%")

    # Compute exact 28-day July Marconi100 temporal oracle ceilings on both IT-NO and DE!
    print("\n=== EXACT 28-DAY JULY MARCONI100 TEMPORAL ORACLE CEILINGS (259,091 jobs) ===")
    bundle = load_dataset(ROOT, gpus_per_node=4, load_power_profiles=False, gpu_filter="requested_only", completed_only=False, load_pue=False)
    days = [f"2021-07-{d:02d}" for d in range(2, 30)]
    day_arrays = []
    for day in days:
        jobs, _ = case_jobs(bundle, day)
        day_arrays.append((
            np.array([j.request.submit for j in jobs], dtype=np.float64),
            np.array([j.runtime for j in jobs], dtype=np.float64),
            np.array([j.gpus for j in jobs], dtype=np.float64),
        ))

    oracle_res = {}
    for tag, df in [("IT-NO", it_df), ("DE", de_df)]:
        carb = to_carbon(df)
        tot_imm = 0.0
        tot_h = {6: 0.0, 12: 0.0, 24: 0.0}
        shifts = np.arange(0, 24 * 3600 + 1, 1800, dtype=np.float64)
        for sub, rt, gpus in day_arrays:
            imm = carb.integrate_hours(sub, sub + rt, allow_wrap=True)
            tot_imm += float(np.sum(imm * 0.6 * gpus))
            b6, b12, b24 = imm.copy(), imm.copy(), imm.copy()
            for sh in shifts[1:]:
                c = carb.integrate_hours(sub + sh, sub + sh + rt, allow_wrap=True)
                if sh <= 6 * 3600:
                    b6 = np.minimum(b6, c)
                if sh <= 12 * 3600:
                    b12 = np.minimum(b12, c)
                b24 = np.minimum(b24, c)
            tot_h[6] += float(np.sum(b6 * 0.6 * gpus))
            tot_h[12] += float(np.sum(b12 * 0.6 * gpus))
            tot_h[24] += float(np.sum(b24 * 0.6 * gpus))
        oracle_res[tag] = {h: (tot_h[h] / tot_imm - 1.0) * 100.0 for h in (6, 12, 24)}
        print(
            f"  {tag:5s} | <=6h: {oracle_res[tag][6]:+.2f}% | "
            f"<=12h: {oracle_res[tag][12]:+.2f}% | <=24h: {oracle_res[tag][24]:+.2f}%  "
            f"(+ spatial VC[1.0,1.2] -9.19% -> <=6h floor {((1+oracle_res[tag][6]/100)*0.9081 - 1)*100:+.2f}%, "
            f"<=12h {((1+oracle_res[tag][12]/100)*0.9081 - 1)*100:+.2f}%)"
        )

    # Generate crisp 3-panel publication figure (high-contrast monochrome + clear dash/tint distinction)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 10.0), dpi=200)

    # Panel (a): July 2021 full month trace (DE vs IT-NO)
    ax = axes[0]
    jul_it = it_df[(it_df["datetime"] >= "2021-07-01") & (it_df["datetime"] < "2021-07-31")]
    jul_de = de_df[(de_df["datetime"] >= "2021-07-01") & (de_df["datetime"] < "2021-07-31")]
    ax.plot(jul_de["datetime"], jul_de["carbonIntensity"], color="#111111", lw=1.0, label="Germany (DE) — July 2021")
    ax.plot(jul_it["datetime"], jul_it["carbonIntensity"], color="#666666", lw=1.0, ls="--", label="Northern Italy (IT-NO) — July 2021")
    ax.set_ylabel("Grid CI (gCO$_2$eq/kWh)")
    ax.set_ylim(80, 665)
    ax.set_title("(a) July 2021 Grid Carbon Intensity Trace: Germany (DE) vs. Northern Italy (IT-NO)", loc="left", fontweight="bold")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(frameon=False, loc="upper right", ncol=2)

    # Panel (b): Diurnal 24h profile (mean + P10-P90 band, Apr-Jul 2021)
    ax = axes[1]
    for tag, df, col, ls, fill_a in [
        ("Germany (DE)", de_df, "#111111", "-", 0.16),
        ("Northern Italy (IT-NO)", it_df, "#666666", "--", 0.12),
    ]:
        hrs = df["datetime"].dt.hour + df["datetime"].dt.minute / 60.0
        g = df.groupby(hrs)["carbonIntensity"]
        x = g.mean().index.to_numpy()
        mu = g.mean().to_numpy()
        p10 = g.quantile(0.10).to_numpy()
        p90 = g.quantile(0.90).to_numpy()
        ax.plot(x, mu, color=col, lw=2.0, ls=ls, label=f"{tag} mean (P10–P90 shaded)")
        ax.fill_between(x, p10, p90, color=col, alpha=fill_a)
    ax.set_xlim(0, 24)
    ax.set_ylim(130, 610)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Hour of Day (UTC)")
    ax.set_ylabel("Grid CI (gCO$_2$eq/kWh)")
    ax.set_title("(b) Diurnal Carbon Intensity Profile (Apr–Jul 2021 Mean and P10–P90 Band)", loc="left", fontweight="bold")
    ax.grid(True, alpha=0.25, ls=":")
    ax.legend(frameon=False, loc="upper center", ncol=2)

    # Panel (c): Probability of >=15% and >=25% CI drop vs Defer Horizon
    ax = axes[2]
    x = np.arange(len(h_labels))
    w = 0.20
    ax.bar(x - 1.5*w, drop_stats["DE"]["ge15"], width=w, color="#111111", label="DE: P(drop ≥ 15%)")
    ax.bar(x - 0.5*w, drop_stats["DE"]["ge25"], width=w, color="#555555", label="DE: P(drop ≥ 25%)")
    ax.bar(x + 0.5*w, drop_stats["IT-NO"]["ge15"], width=w, color="#999999", edgecolor="#333333", hatch="//", label="IT-NO: P(drop ≥ 15%)")
    ax.bar(x + 1.5*w, drop_stats["IT-NO"]["ge25"], width=w, color="#DDDDDD", edgecolor="#333333", hatch="..", label="IT-NO: P(drop ≥ 25%)")
    for i in range(len(h_labels)):
        ax.text(x[i] - 1.5*w, drop_stats["DE"]["ge15"][i] + 1.5, f"{drop_stats['DE']['ge15'][i]:.0f}%", ha="center", va="bottom", fontsize=7.5)
        if drop_stats["DE"]["ge25"][i] >= 1.0:
            ax.text(x[i] - 0.5*w, drop_stats["DE"]["ge25"][i] + 1.5, f"{drop_stats['DE']['ge25'][i]:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(x[i] + 0.5*w, drop_stats["IT-NO"]["ge15"][i] + 1.5, f"{drop_stats['IT-NO']['ge15'][i]:.0f}%", ha="center", va="bottom", fontsize=7.5)
        if drop_stats["IT-NO"]["ge25"][i] >= 1.0:
            ax.text(x[i] + 1.5*w, drop_stats["IT-NO"]["ge25"][i] + 1.5, f"{drop_stats['IT-NO']['ge25'][i]:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"≤ {h}" for h in h_labels])
    ax.set_ylim(0, 108)
    ax.set_xlabel("Maximum Temporal Defer Horizon")
    ax.set_ylabel("Share of Time Windows (%)")
    ax.set_title("(c) Frequency of Meaningful Carbon Drops (≥15% and ≥25%) by Defer Horizon", loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, ls=":")
    ax.legend(frameon=False, ncol=2, loc="upper left")

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    print(f"\nSaved comparison plot to {OUT_PNG}")


if __name__ == "__main__":
    main()
