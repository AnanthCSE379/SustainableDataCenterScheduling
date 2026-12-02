"""Accurate empirical analysis of short-horizon `Hold / Wait-for-Cleaner-VC`
opportunities across hold thresholds k in {1, 2, 5, 10, 20, 50, 100, 1000} s.

Fixes two pitfalls of naive hold tests:
1. Meaningful carbon threshold (`min_gain_pct = 5%`): ignores trivial <0.5% hops
   such as idle VC 2 (1.0082) waiting 500s for busy VC 3 (1.0033).
2. Non-snowballed opportunity measurement (Panel a): measures how often a >=5%
   cleaner VC frees up within `k` extra seconds along the unmodified Cleanest-Idle
   (k=0) trajectory, avoiding self-inflicted queue snowballing.
3. True closed-loop simulation (Panels b & c): runs `CleanestWithinK` with the
   exact same >=5% carbon-gain requirement and compares CO2 vs. FIFO and Mean QoS
   on a properly log-scaled X-axis.

Outputs:
    results/broader_analysis/hold_wait_sweep.csv
    results/broader_analysis/plots/hold_wait_sweep.png

Usage:
    python3 analyze_hold_opportunities.py
"""

from __future__ import annotations

import csv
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
from src.evaluate import Heuristic, rollout

OUT_CSV = ROOT / "results/broader_analysis/hold_wait_sweep.csv"
OUT_PNG = ROOT / "results/broader_analysis/plots/hold_wait_sweep.png"

K_POS = [1, 2, 5, 10, 20, 50, 100, 1000]
K_ALL = [0] + K_POS
MIN_GAIN = 0.05  # require >= 5% lower VC carbon multiplier to justify holding
STUDY_DAYS = [
    ("2021-06-29", "Mild (06-29)"),
    ("2021-07-17", "Light (07-17)"),
    ("2021-07-14", "Moderate (07-14)"),
    ("2021-07-08", "Heavy (07-08)"),
]


class CleanestWithinK:
    """Switch from earliest-available VC only if another VC starts within `k`
    extra seconds AND has at least `min_gain` (e.g., 5%) lower carbon factor.
    """

    def __init__(self, max_extra_wait_s: float, min_gain: float = MIN_GAIN):
        self.k = float(max_extra_wait_s)
        self.min_gain = float(min_gain)
        self.triggered_jobs = 0

    def act(self, env: SchedulingEnv) -> int:
        legal = np.flatnonzero(env.mask())
        submit = env.jobs[env.cursor].request.submit

        waits = np.empty(len(legal), dtype=np.float64)
        factors = np.empty(len(legal), dtype=np.float64)
        for i, vc in enumerate(legal):
            _, starts, _ = env.preview(int(vc))
            waits[i] = float(starts.max() - submit)
            factors[i] = float(env.factors[int(vc)])

        min_w = float(waits.min())
        zero_mask = waits <= min_w + 1e-9
        zero_i = int(np.argmin(np.where(zero_mask, factors, np.inf)))
        zero_factor = factors[zero_i]

        if self.k <= 0.0:
            return int(legal[zero_i])

        # Only consider VCs that are at least `min_gain` cleaner than zero_factor
        eligible = (waits <= min_w + self.k + 1e-9) & (factors <= zero_factor * (1.0 - self.min_gain))
        if not np.any(eligible):
            return int(legal[zero_i])

        best_i = None
        best_key = None
        for i in range(len(legal)):
            if not eligible[i]:
                continue
            key = (factors[i], waits[i], int(legal[i]))
            if best_key is None or key < best_key:
                best_key = key
                best_i = i

        assert best_i is not None
        self.triggered_jobs += 1
        return int(legal[best_i])


def measure_counterfactual_opportunities(env: SchedulingEnv, min_gain: float = MIN_GAIN) -> tuple[dict[int, float], float, float]:
    """Run baseline Cleanest-Idle (k=0) and record:
    - % of jobs with a >=min_gain cleaner VC available within k extra seconds
    - % of jobs already placed on clean VCs (VC 1, 2, or 3; factor <= 1.06) at k=0
    - % of jobs already placed on the two cleanest VCs (VC 2 or 3; factor <= 1.01) at k=0
    """
    env.reset()
    pol = Heuristic("cleanest_idle")
    n = len(env.jobs)
    hits = {k: 0 for k in K_POS}
    on_top3 = 0
    on_top2 = 0

    while True:
        legal = np.flatnonzero(env.mask())
        submit = env.jobs[env.cursor].request.submit
        waits = np.array([float(env.preview(int(v))[1].max() - submit) for v in legal], dtype=np.float64)
        facs = np.array([float(env.factors[int(v)]) for v in legal], dtype=np.float64)

        a = pol.act(env)
        a_pos = int(np.where(legal == a)[0][0])
        w0, f0 = waits[a_pos], facs[a_pos]
        if f0 <= 1.06:
            on_top3 += 1
        if f0 <= 1.01:
            on_top2 += 1

        for k in K_POS:
            if np.any((waits <= w0 + k + 1e-9) & (facs <= f0 * (1.0 - min_gain))):
                hits[k] += 1

        _, _, done, _, _ = env.step(a)
        if done:
            break

    opp_pct = {k: 100.0 * hits[k] / n for k in K_POS}
    return opp_pct, 100.0 * on_top3 / n, 100.0 * on_top2 / n


def main() -> None:
    topo = json.loads((ROOT / "results/strict_may_stabilized_v2/topology.json").read_text())
    bundle = load_dataset(ROOT, gpus_per_node=4, gpu_filter="requested_only", use_cache=True)

    per_day_ref: dict[tuple[str, str], dict] = {}
    with (ROOT / "results/broader_analysis/table1_per_day.csv").open() as f:
        for r in csv.DictReader(f):
            per_day_ref[(r["day"], r["algorithm"])] = r

    rows: list[dict] = []
    opp_by_day: dict[str, dict[int, float]] = {}

    print("=== Baseline k=0 Clean-VC Placement Share & >=5% Hold Opportunities ===")
    for day, label in STUDY_DAYS:
        t0 = timestamp(day)
        jobs, warm = case_jobs(bundle, day)
        fifo_ce = float(per_day_ref[(day, "FIFO (Earliest-Finish)")]["carbon_kg"])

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

        opp_pct, top3_pct, top2_pct = measure_counterfactual_opportunities(make_env(), MIN_GAIN)
        opp_by_day[day] = opp_pct
        print(f"  {label:16s} | k=0 already on VC 2/3 (<=1.01): {top2_pct:5.1f}% | on VC 1/2/3 (<=1.06): {top3_pct:5.1f}%")

        for k in K_ALL:
            env = make_env()
            pol = CleanestWithinK(max_extra_wait_s=k, min_gain=MIN_GAIN)
            m = rollout(env, pol)
            ce = float(m["cohort_carbon_kg"])
            rows.append(dict(
                day=day,
                day_label=label,
                k_seconds=k,
                jobs=int(m["jobs"]),
                counterfactual_opp_pct=0.0 if k == 0 else opp_pct[k],
                closed_loop_trig_jobs=pol.triggered_jobs,
                closed_loop_trig_pct=100.0 * pol.triggered_jobs / int(m["jobs"]),
                carbon_kg=ce,
                carbon_vs_fifo_pct=(ce / fifo_ce - 1.0) * 100.0,
                mean_qos=float(m["mean_qos"]),
                mean_wait_s=float(m["mean_wait_seconds"]),
                p95_wait_s=float(m["p95_wait_seconds"]),
                makespan_h=float(m["makespan_hours"]),
            ))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== Closed-Loop Results Requiring >=5% Cleaner VC ===")
    print("%16s | %5s | %6s | %6s | %10s | %8s | %8s | %8s" % (
        "Day", "k (s)", "Opp%", "Trig%", "CO2 (kg)", "vs FIFO", "MeanQoS", "MeanW(s)"
    ))
    for day, label in STUDY_DAYS:
        print("-" * 82)
        for r in rows:
            if r["day"] == day:
                print("%16s | %5d | %5.1f%% | %5.1f%% | %10.2f | %+7.2f%% | %8.4f | %8.1f" % (
                    label, r["k_seconds"], r["counterfactual_opp_pct"], r["closed_loop_trig_pct"],
                    r["carbon_kg"], r["carbon_vs_fifo_pct"], r["mean_qos"], r["mean_wait_s"]
                ))

    print("-" * 82)
    fifo_tot = sum(float(per_day_ref[(d, "FIFO (Earliest-Finish)")]["carbon_kg"]) for d, _ in STUDY_DAYS)
    for k in K_ALL:
        sub = [r for r in rows if r["k_seconds"] == k]
        tot_j = sum(r["jobs"] for r in sub)
        tot_ce = sum(r["carbon_kg"] for r in sub)
        p_opp = sum(r["counterfactual_opp_pct"] * r["jobs"] for r in sub) / tot_j
        p_tr = sum(r["closed_loop_trig_pct"] * r["jobs"] for r in sub) / tot_j
        p_qos = sum(r["mean_qos"] * r["jobs"] for r in sub) / tot_j
        p_w = sum(r["mean_wait_s"] * r["jobs"] for r in sub) / tot_j
        print("%16s | %5d | %5.1f%% | %5.1f%% | %10.2f | %+7.2f%% | %8.4f | %8.1f" % (
            "4-Day Pooled", k, p_opp, p_tr, tot_ce, (tot_ce / fifo_tot - 1.0) * 100.0, p_qos, p_w
        ))

    # Plot 3-panel Google-Docs-ready figure with TRUE log X-axis (k = 1..1000 s)
    plt.rcParams.update({"font.family": "serif"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1), facecolor="white")

    day_styles = {
        "2021-06-29": dict(color="#777777", ls=":", marker="o", lw=1.8, label="Mild (06-29)"),
        "2021-07-17": dict(color="#555555", ls="-.", marker="s", lw=1.8, label="Light (07-17)"),
        "2021-07-14": dict(color="#222222", ls="--", marker="^", lw=1.9, label="Moderate (07-14)"),
        "2021-07-08": dict(color="#000000", ls="-", marker="D", lw=2.1, label="Heavy (07-08)"),
    }

    for day, _ in STUDY_DAYS:
        st = day_styles[day]
        sub_pos = [r for r in rows if r["day"] == day and r["k_seconds"] > 0]
        r0 = next(r for r in rows if r["day"] == day and r["k_seconds"] == 0)
        ks = [r["k_seconds"] for r in sub_pos]

        axes[0].plot(ks, [r["counterfactual_opp_pct"] for r in sub_pos], markersize=5.2, **st)
        axes[1].plot(ks, [r["carbon_vs_fifo_pct"] for r in sub_pos], markersize=5.2, **st)
        axes[2].plot(ks, [r["mean_qos"] for r in sub_pos], markersize=5.2, **st)

        # Mark k=0 baseline cleanly on left edge of Panels (b) and (c) via subtle tick/marker at x=0.55
        axes[1].scatter([0.55], [r0["carbon_vs_fifo_pct"]], color=st["color"], marker=st["marker"], s=28, zorder=4)
        axes[2].scatter([0.55], [r0["mean_qos"]], color=st["color"], marker=st["marker"], s=28, zorder=4)

    axes[0].set_title("(a) True Opportunity Rate (>=5% Cleaner VC)", fontsize=10.3, fontweight="bold", pad=8)
    axes[0].set_ylabel("Jobs With >=5% Cleaner VC in k s (%)", fontsize=9.1)
    axes[0].set_ylim(-2, 65)

    axes[1].set_title("(b) Net Carbon Change vs. FIFO (%)", fontsize=10.3, fontweight="bold", pad=8)
    axes[1].set_ylabel("CO2 vs. FIFO (%, lower is better)", fontsize=9.1)
    axes[1].axhline(0.0, color="#999999", lw=0.8, ls=":")
    axes[1].axvline(0.75, color="#bbbbbb", lw=0.8, ls="--")
    axes[1].set_ylim(-10.0, 1.0)

    axes[2].set_title("(c) Resulting Mean QoS", fontsize=10.3, fontweight="bold", pad=8)
    axes[2].set_ylabel("Per-Day Mean QoS (higher is better)", fontsize=9.1)
    axes[2].axvline(0.75, color="#bbbbbb", lw=0.8, ls="--")
    axes[2].set_ylim(0.25, 1.05)

    axes[0].set_xscale("log")
    axes[0].set_xticks(K_POS)
    axes[0].set_xticklabels([str(k) for k in K_POS], fontsize=8.3)
    axes[0].set_xlim(0.8, 1350)

    for ax in (axes[1], axes[2]):
        ax.set_xscale("log")
        ax.set_xticks([0.55] + K_POS)
        ax.set_xticklabels(["0"] + [str(k) for k in K_POS], fontsize=8.1)
        ax.set_xlim(0.42, 1350)

    for ax in axes:
        ax.set_xlabel("Max Extra Hold Time k (seconds, log scale)", fontsize=9.1)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#aaaaaa")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#999999",
        fontsize=9.2,
    )
    fig.suptitle(
        "Short-Horizon Hold Analysis (k = 1 to 1,000 s, Requiring >=5% Cleaner VC): Opportunity vs. Net Carbon & QoS",
        fontsize=11.6,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"\nSaved CSV to {OUT_CSV}")
    print(f"Saved PNG to {OUT_PNG}")


if __name__ == "__main__":
    main()
