"""Post-training scheduling & strict split evaluation CLI.

Examples:
    # Single-day full Pareto sweep + Fig. 5 & 6 plots:
    python3 schedule.py --model results/case_june29_m3pro/final_model.pt --day 2021-06-29 --pareto

    # Single-day concrete schedule with explicit ensemble weights (w_CE, w_bal, w_QoS):
    python3 schedule.py --model results/case_june29_m3pro/final_model.pt --day 2021-06-29 --weights 0.5 0.1 0.4

    # Strict May-trained model -> June validation split (selects & freezes weights):
    python3 schedule.py --model results/strict_may_m3pro/best_model.pt --split val

    # Strict May-trained model -> ONE-SHOT untouched July test split (uses frozen June weights):
    python3 schedule.py --model results/strict_may_m3pro/best_model.pt --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import (
    EDRLScheduler,
    Heuristic,
    evaluate_split,
    export_schedule_csv,
    historical_log_baseline,
    plot_pareto_evolution,
    plot_schedule_comparison,
    rollout,
)
from src.model import resolve_device
from src.train import write_json

ROOT = Path(__file__).resolve().parent


def _print_split_table(title: str, pooled_baselines: dict, pooled_edrl: dict) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Policy':42s} | {'Carbon kg':>10s} | {'vs Hist':>8s} | {'QoS':>7s} | {'Wait (s)':>9s}")
    print("-" * 88)
    h_ce = pooled_baselines["historical_log"]["cohort_carbon_kg"]
    for label, row in [
        ("Historical Log (Paper Base)", pooled_baselines["historical_log"]),
        ("Round-Robin", pooled_baselines["round_robin"]),
        ("Earliest-Finish (FIFO)", pooled_baselines["earliest_finish"]),
        ("Cleanest-Idle (Smart Heuristic)", pooled_baselines["cleanest_idle"]),
        ("Lowest-Carbon (Greedy VC)", pooled_baselines["lowest_carbon"]),
    ]:
        diff = (row["cohort_carbon_kg"] / h_ce - 1.0) * 100.0
        print(
            f"{label:42s} | {row['cohort_carbon_kg']:10.2f} | {diff:+7.2f}% | "
            f"{row['mean_qos']:7.4f} | {row['mean_wait_seconds']:9.1f}"
        )
    print("-" * 88)
    for name, row in pooled_edrl.items():
        w = row.get("ensemble_weights")
        w_str = f"[{', '.join(f'{x:.2f}' for x in w)}]" if w is not None else ""
        label = f"{name} {w_str}".strip()
        diff = (row["cohort_carbon_kg"] / h_ce - 1.0) * 100.0
        print(
            f"{label[:42]:42s} | {row['cohort_carbon_kg']:10.2f} | {diff:+7.2f}% | "
            f"{row['mean_qos']:7.4f} | {row['mean_wait_seconds']:9.1f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to trained .pt model/checkpoint")
    parser.add_argument("--day", default=None, help="Single UTC date string to schedule, e.g. 2021-06-29")
    parser.add_argument(
        "--split",
        default=None,
        choices=["val", "test"],
        help="Evaluate on June validation split ('val') or untouched July test split ('test')",
    )
    parser.add_argument(
        "--weights",
        nargs=3,
        type=float,
        default=None,
        help="Ensemble weights [w_CE, w_balanced, w_QoS] (for single-day --day mode)",
    )
    parser.add_argument(
        "--pareto",
        action="store_true",
        help="Sweep simplex weight grid to generate full Pareto front and Fig. 5/6 plots",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.1,
        help="Simplex grid resolution for Pareto sweep (default 0.1 -> 66 combinations)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cpu", "cuda"],
        help="Compute device for inference/Pareto sweep (default: auto)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output folder",
    )
    args = parser.parse_args()

    if not args.day and not args.split:
        parser.error("specify either --day YYYY-MM-DD or --split val|test")
    if args.day and args.split:
        parser.error("use either --day or --split, not both")

    dev, dev_note = resolve_device(args.device)
    print(f"Inference device: {dev_note}")
    model_path = Path(args.model)
    scheduler = EDRLScheduler.load(model_path, device=dev)
    top = scheduler.topology
    cfg = scheduler.metadata.get("config", {})
    gpus_per_node = int(top["gpus_per_node"])
    gpu_power_watts = float(cfg.get("gpu_power_watts", 600.0))
    power_mode = str(cfg.get("power_mode", "paper"))
    state_mode = str(cfg.get("state_mode", "paper"))

    bundle = load_dataset(
        ROOT,
        gpus_per_node=gpus_per_node,
        load_power_profiles=(power_mode == "trace"),
        gpu_filter=str(cfg.get("gpu_filter", "requested_only")),
        completed_only=bool(cfg.get("completed_only", False)),
        load_pue=bool(cfg.get("use_pue", False)),
    )

    # ------------------------------------------------------------------
    # Multi-day strict split evaluation (--split val | test)
    # ------------------------------------------------------------------
    if args.split:
        disk_cfg = json.loads((ROOT / "config.json").read_text())
        days = list(cfg.get(f"{args.split}_days") or disk_cfg.get(f"{args.split}_days") or [])
        if not days:
            raise ValueError(f"no {args.split}_days configured in model or config.json")
        out_dir = Path(args.output) if args.output else model_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.split == "val":
            report = evaluate_split(
                scheduler,
                bundle,
                days,
                top,
                cfg,
                frozen_weights=None,
                resolution=args.resolution,
            )
            write_json(out_dir / "frozen_validation.json", report)
            _print_split_table(
                f"JUNE VALIDATION SPLIT ({len(days)} days: {', '.join(days)})",
                report["pooled_baselines"],
                report["selected_summary"],
            )
            print(f"\nSaved frozen validation weights to {out_dir / 'frozen_validation.json'}")
            return

        # Strict untouched test mode: MUST use frozen validation weights (never tune on July!)
        val_file = model_path.parent / "frozen_validation.json"
        if not val_file.exists():
            raise SystemExit(
                f"Refusing to evaluate untouched July test split without frozen June weights.\n"
                f"Missing {val_file}. Run --split val first to select & freeze weights on June."
            )
        frozen_weights = json.loads(val_file.read_text())["selected_weights"]
        report = evaluate_split(
            scheduler,
            bundle,
            days,
            top,
            cfg,
            frozen_weights=frozen_weights,
        )
        write_json(out_dir / "test_report.json", report)
        _print_split_table(
            f"UNTOUCHED JULY TEST SPLIT ({len(days)} days: {', '.join(days)})",
            report["pooled_baselines"],
            report["pooled_edrl"],
        )
        print(f"\nSaved untouched July test report to {out_dir / 'test_report.json'}")
        return

    # ------------------------------------------------------------------
    # Single-day scheduling mode (--day YYYY-MM-DD)
    # ------------------------------------------------------------------
    jobs, warm = case_jobs(bundle, args.day)
    if not jobs:
        raise ValueError(f"No arriving jobs found on {args.day}")

    start = timestamp(args.day)
    warm_bindings = {j.job_id: bundle["allocations"][j.job_id] for j in warm}

    def env_factory():
        return SchedulingEnv(
            jobs=jobs,
            carbon=bundle["carbon"],
            capacity=sum(top["node_counts"]),
            start=start,
            arrivals_end=start + 86400.0,
            topology=top,
            warm_jobs=warm,
            warm_bindings=warm_bindings,
            gpu_power_watts=gpu_power_watts,
            power_mode=power_mode,
            state_mode=state_mode,
            reward_mode=str(cfg.get("reward_mode", "paper")),
            defer_horizons=tuple(float(h) for h in cfg.get("defer_horizons", ())),
            max_total_defer=float(cfg.get("max_total_defer", 21600.0)),
            min_defer_runtime=float(cfg.get("min_defer_runtime", 3600.0)),
            pue=bundle.get("pue") if cfg.get("use_pue", False) else None,
        )

    out_dir = Path(args.output) if args.output else ROOT / "results" / f"schedule_{args.day}"
    out_dir.mkdir(parents=True, exist_ok=True)

    hist_metrics, hist_profile = historical_log_baseline(
        bundle, args.day, top, gpu_power_watts=gpu_power_watts, power_mode=power_mode
    )
    ef_metrics = rollout(env_factory(), Heuristic("earliest_finish"))
    ci_metrics = rollout(env_factory(), Heuristic("cleanest_idle"))
    lc_metrics = rollout(env_factory(), Heuristic("lowest_carbon"))
    rr_metrics = rollout(env_factory(), Heuristic("round_robin"))

    print(f"\n=== Scheduling Day: {args.day} ({len(jobs)} jobs, {len(warm)} warm jobs) ===")
    print(f"Historical Log  : carbon={hist_metrics['cohort_carbon_kg']:.2f} kg | QoS={hist_metrics['mean_qos']:.4f}")
    print(f"Earliest-Finish : carbon={ef_metrics['cohort_carbon_kg']:.2f} kg | QoS={ef_metrics['mean_qos']:.4f}")
    print(f"Cleanest-Idle   : carbon={ci_metrics['cohort_carbon_kg']:.2f} kg | QoS={ci_metrics['mean_qos']:.4f}")
    print(f"Lowest-Carbon   : carbon={lc_metrics['cohort_carbon_kg']:.2f} kg | QoS={lc_metrics['mean_qos']:.4f}")
    print(f"Round-Robin     : carbon={rr_metrics['cohort_carbon_kg']:.2f} kg | QoS={rr_metrics['mean_qos']:.4f}")

    if args.weights is not None and not args.pareto:
        res = scheduler.schedule_day(env_factory(), weights=tuple(args.weights))
        m = res["metrics"]
        print(
            f"EDRL {args.weights}: carbon={m['cohort_carbon_kg']:.2f} kg | "
            f"QoS={m['mean_qos']:.4f} | mean_wait={m['mean_wait_seconds']:.1f}s | "
            f"actions={m['action_counts']}"
        )
        export_schedule_csv(res["schedule"], out_dir / "schedule.csv")
        (out_dir / "schedule_summary.json").write_text(
            json.dumps(
                dict(
                    day=args.day,
                    weights=args.weights,
                    edrl=m,
                    baselines=dict(
                        historical_log=hist_metrics,
                        earliest_finish=ef_metrics,
                        cleanest_idle=ci_metrics,
                        lowest_carbon=lc_metrics,
                        round_robin=rr_metrics,
                    ),
                ),
                indent=2,
            )
            + "\n"
        )
        print(f"Saved concrete schedule to {out_dir / 'schedule.csv'}")
        return

    pareto_res = scheduler.evaluate_pareto(env_factory, resolution=args.resolution)
    front = pareto_res["pareto_front"]
    qos_choice = pareto_res["qos_focused"]
    carbon_choice = pareto_res["carbon_focused"]

    qos_sched = scheduler.schedule_day(env_factory(), weights=tuple(qos_choice["ensemble_weights"]))
    carbon_sched = scheduler.schedule_day(env_factory(), weights=tuple(carbon_choice["ensemble_weights"]))

    export_schedule_csv(qos_sched["schedule"], out_dir / "schedule_qos_focused.csv")
    export_schedule_csv(carbon_sched["schedule"], out_dir / "schedule_carbon_focused.csv")

    print(f"\nPareto Front ({len(front)} non-dominated solutions):")
    for pt in front:
        print(
            f"  W={pt['ensemble_weights']} -> carbon={pt['cohort_carbon_kg']:.2f} kg | "
            f"QoS={pt['mean_qos']:.4f} | actions={pt['action_counts']}"
        )

    plot_pareto_evolution(
        {"Trained EDRL Pareto Front": front},
        out_dir / "pareto_front.png",
        baselines={
            "Historical Log": (hist_metrics["cohort_carbon_kg"], hist_metrics["mean_qos"]),
            "Earliest-Finish": (ef_metrics["cohort_carbon_kg"], ef_metrics["mean_qos"]),
            "Cleanest-Idle": (ci_metrics["cohort_carbon_kg"], ci_metrics["mean_qos"]),
            "Lowest-Carbon": (lc_metrics["cohort_carbon_kg"], lc_metrics["mean_qos"]),
        },
        title=f"Pareto Front ({args.day})",
    )
    plot_schedule_comparison(
        hist_profile,
        qos_sched["profile"],
        carbon_sched["profile"],
        out_dir / "schedule_comparison.png",
        day_label=args.day,
    )
    (out_dir / "pareto_report.json").write_text(
        json.dumps(
            dict(
                day=args.day,
                baselines=dict(
                    historical_log=hist_metrics,
                    earliest_finish=ef_metrics,
                    cleanest_idle=ci_metrics,
                    lowest_carbon=lc_metrics,
                    round_robin=rr_metrics,
                ),
                qos_focused=qos_choice,
                carbon_focused=carbon_choice,
                pareto_front=front,
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved schedules, JSON report, and plots to {out_dir}")


if __name__ == "__main__":
    main()
