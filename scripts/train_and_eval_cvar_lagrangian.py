"""Train CVaR-Constrained Lagrangian AC-D3QN on May15-Jun10, validate on June, test on July 28d.

Strict zero-leakage protocol:
  - Train strictly on MAY15_JUN10_TRAIN_DAYS (27 days, IT-NO) with 3 CVaR_95(1 - QoS)
    budgets: d_max in {0.65 (tight), 0.78 (balanced), 0.90 (carbon-priority)}.
  - Validate & select best feasible checkpoint strictly on OPTION_B_VAL_DAYS (8 June days).
  - Evaluate frozen models on all 28 unseen July days (JULY_28_DAYS, N=259,091 jobs,
    verify=True) under both Oracle CI and causal GBDT forecasts (< 2021-06-11), billing
    actual CO2 on ground-truth grid CI.
  - Saves checkpoints under results/cvar_lagrangian_<tag>/ and full report to
    results/cvar_lagrangian_eval.json.
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_custom_grid import JULY_28_DAYS, _summarize_env
from scripts.run_multiseed_exp10 import _load_ef_ref
from src.carbon_forecaster import (
    CausalHourlyGrid,
    GBDTCarbonForecaster,
    build_predicted_window_table,
)
from src.cvar_lagrangian_d3qn import (
    CVaRLagrangianAgent,
    CVaRLagrangianConfig,
    CVaRLagrangianPolicy,
    empirical_var_cvar,
    train_cvar_episode,
)
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler, Heuristic, rollout
from src.train import MAY15_JUN10_TRAIN_DAYS, OPTION_B_VAL_DAYS, write_json

OUT_JSON = ROOT / "results/cvar_lagrangian_eval.json"
TMP_DIR = Path("/tmp/_cvar_eval_workers")
DEFAULT_HORIZONS = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0, 129600.0, 172800.0)
TRAIN_CUTOFF_DAY = "2021-06-11"


def _make_env(bundle: dict, day: str, top: dict, record_assignments: bool = True) -> SchedulingEnv:
    jobs, warm = case_jobs(bundle, day)
    start = timestamp(day)
    wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
    return SchedulingEnv(
        jobs=jobs,
        carbon=bundle["carbon"],
        capacity=sum(top["node_counts"]),
        start=start,
        arrivals_end=start + 86400.0,
        topology=top,
        warm_jobs=warm,
        warm_bindings=wb,
        gpu_power_watts=600.0,
        power_mode="paper",
        state_mode="paper_ci_window_effective_wait",
        reward_mode="additive_energy_weighted",
        defer_horizons=DEFAULT_HORIZONS,
        max_total_defer=172800.0,
        min_defer_runtime=3600.0,
        min_defer_gpu_hours=0.0,
        record_assignments=record_assignments,
    )


def _eval_agent_on_envs(
    agent: CVaRLagrangianAgent,
    envs_by_day: dict[str, SchedulingEnv],
    ef_co2: float,
    lam_override: float | None = None,
    verify: bool = False,
) -> dict:
    """Fast deterministic rollout across a dict of days; returns pooled CO2, QoS, VaR/CVaR."""
    agent.online.eval()
    pol = CVaRLagrangianPolicy(agent, lam_override=lam_override)
    co2_tot = 0.0
    n_tot = 0
    qos_sum = 0.0
    q_short_list: list[np.ndarray] = []
    waits_list: list[np.ndarray] = []
    defers_tot = 0

    for day, base_env in envs_by_day.items():
        env = base_env.clone_empty(record_assignments=verify)
        while True:
            action = pol.act(env)
            _, _, done, truncated, _ = env.step(action)
            if truncated:
                raise RuntimeError(f"truncated on {day}")
            if done:
                break
        m = env.metrics(verify=verify)
        co2_tot += float(m["cohort_carbon_kg"])
        n_tot += int(m["jobs"])
        qos_sum += float(m["mean_qos"]) * int(m["jobs"])
        defers_tot += int(m.get("total_defer_actions", 0))
        q_vals = np.fromiter(env.job_qos.values(), dtype=np.float64, count=len(env.job_qos))
        w_vals = np.fromiter(env.waits.values(), dtype=np.float64, count=len(env.waits))
        q_short_list.append(np.clip(1.0 - q_vals, 0.0, 1.0))
        waits_list.append(w_vals / 3600.0)

    q_all = np.concatenate(q_short_list)
    w_all = np.concatenate(waits_list)
    var_q, cvar_q = empirical_var_cvar(q_all, agent.config.alpha)
    var_w, cvar_w = empirical_var_cvar(w_all, agent.config.alpha)
    vs_fifo = 100.0 * (co2_tot - ef_co2) / ef_co2
    mean_qos = qos_sum / max(n_tot, 1)
    avg_score = 0.5 * (mean_qos * 100.0 + (-vs_fifo))
    return dict(
        jobs=int(n_tot),
        cohort_carbon_kg=float(co2_tot),
        vs_fifo_pct=float(vs_fifo),
        mean_qos_pooled=float(mean_qos),
        var95_qos_shortfall=float(var_q),
        cvar95_qos_shortfall=float(cvar_q),
        p95_wait_h=float(var_w),
        cvar95_wait_h=float(cvar_w),
        p99_wait_h=float(np.percentile(w_all, 99)),
        total_defers=int(defers_tot),
        avg_score=float(avg_score),
        lam=float(agent.lam if lam_override is None else lam_override),
        eta=float(agent.eta),
    )


def _train_worker(spec_json: str) -> None:
    torch.set_num_threads(2)
    sp = json.loads(Path(spec_json).read_text())
    tag = str(sp["tag"])
    d_max = float(sp["cvar_budget"])
    episodes = int(sp["episodes"])
    val_every = int(sp["val_every"])
    seed = int(sp["seed"])
    run_dir = Path(sp["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    top = sp["topology"]

    t0 = time.perf_counter()
    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )

    # Prebuild train and June val envs once (cloning is ~O(1) per episode)
    train_envs = {
        d: _make_env(bundle, d, top, record_assignments=False) for d in MAY15_JUN10_TRAIN_DAYS
    }
    val_envs = {
        d: _make_env(bundle, d, top, record_assignments=False) for d in OPTION_B_VAL_DAYS
    }
    # June EF reference for validation scoring
    ef_june_co2 = 0.0
    for d, be in val_envs.items():
        e = be.clone_empty(record_assignments=False)
        rollout(e, Heuristic("earliest_finish"))
        ef_june_co2 += float(e.metrics(verify=False)["cohort_carbon_kg"])

    sample_env = next(iter(train_envs.values()))
    cfg = CVaRLagrangianConfig(
        alpha=0.95,
        cvar_budget=d_max,
        cost_mode="qos_shortfall",
        lambda_init=float(sp.get("lambda_init", 0.12)),
        lambda_max=float(sp.get("lambda_max", 5.0)),
        lambda_lr=float(sp.get("lambda_lr", 0.04)),
        pid_kp=float(sp.get("pid_kp", 0.05)),
        pid_kd=float(sp.get("pid_kd", 0.02)),
        eta_ema=float(sp.get("eta_ema", 0.08)),
        dual_warmup_episodes=int(sp.get("dual_warmup_episodes", 15)),
        base_cost_weight=float(sp.get("base_cost_weight", 0.02)),
        hidden=(64, 64),
        heads=(64, 32),
        layer_norm=True,
        gamma=0.99,
        tau=0.005,
        learning_rate=2e-4,
        lr_min=2e-5,
        lr_total_episodes=episodes,
        batch_size=256,
        buffer_size=200_000,
        learning_starts=2_000,
        update_every=16,
        max_grad_norm=10.0,
        huber_delta=1.0,
        epsilon_start=0.35,
        epsilon_min=0.05,
        epsilon_decay=0.988,
        seed=seed,
    )

    agent = CVaRLagrangianAgent(
        state_dim=sample_env.state_dim,
        action_dim=sample_env.action_dim,
        vc_factors=sample_env.factors.tolist(),
        defer_horizons=sample_env.defer_horizons,
        vc_capacities=sample_env.vc_capacities.tolist(),
        config=cfg,
        device="cpu",
    )

    day_rng = np.random.default_rng(seed + 101)
    day_order: list[str] = []
    history: list[dict] = []
    val_history: list[dict] = []

    best_key = None  # tuple (is_feasible_int, -cvar_excess_if_infeasible, avg_score_or_co2)
    best_val_summary = None

    for ep in range(1, episodes + 1):
        if not day_order:
            day_order = list(MAY15_JUN10_TRAIN_DAYS)
            day_rng.shuffle(day_order)
        day = day_order.pop()
        ep_env = train_envs[day].clone_empty(record_assignments=False)
        ep_res = train_cvar_episode(agent, ep_env)
        ep_res["episode"] = ep
        ep_res["day"] = day
        history.append(ep_res)

        if ep % val_every == 0 or ep == episodes:
            v = _eval_agent_on_envs(agent, val_envs, ef_june_co2, verify=False)
            v["episode"] = ep
            val_history.append(v)

            # Zero-leakage June selection: prefer feasible (CVaR95 <= d_max + 0.02) with
            # highest carbon reduction (and QoS >= 0.90 guard); else lowest violation.
            cvar_v = v["cvar95_qos_shortfall"]
            feasible = int(cvar_v <= d_max + 0.02 and v["mean_qos_pooled"] >= 0.88)
            if feasible:
                cand_key = (1, 0.0, -v["vs_fifo_pct"], v["mean_qos_pooled"])
            else:
                cand_key = (0, -(cvar_v - d_max), v["avg_score"], v["mean_qos_pooled"])

            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_val_summary = dict(v)
                agent.save(
                    run_dir / "best_model.pt",
                    top,
                    metadata=dict(tag=tag, best_episode=ep, june_val=v),
                )

            print(
                f"  [{tag}] ep {ep:3d}/{episodes} ({time.perf_counter()-t0:5.1f}s) | "
                f"June CO2 {v['vs_fifo_pct']:+6.2f}% QoS {v['mean_qos_pooled']:.4f} "
                f"CVaR95 {cvar_v:.4f} (d_max={d_max:.2f}) P95 {v['p95_wait_h']:.2f}h | "
                f"lam={agent.lam:.3f} eta={agent.eta:.3f}",
                flush=True,
            )

    agent.save(
        run_dir / "final_model.pt",
        top,
        metadata=dict(tag=tag, final_episode=episodes, june_val=val_history[-1]),
    )

    # Also run June-only lambda sensitivity sweep on best_model.pt to check saddle-point quality
    best_agent, _, _ = CVaRLagrangianAgent.load(run_dir / "best_model.pt", device="cpu")
    lam0 = max(best_agent.lam, 0.02)
    lam_grid = sorted({0.0, round(0.5 * lam0, 4), round(lam0, 4), round(1.5 * lam0, 4), round(2.5 * lam0, 4)})
    june_lam_sweep = []
    for lv in lam_grid:
        vs = _eval_agent_on_envs(best_agent, val_envs, ef_june_co2, lam_override=lv, verify=False)
        june_lam_sweep.append(vs)

    write_json(
        run_dir / "training_summary.json",
        dict(
            tag=tag,
            config=cfg.to_dict(),
            elapsed_seconds=float(time.perf_counter() - t0),
            best_june_val=best_val_summary,
            final_june_val=val_history[-1],
            june_lambda_sweep=june_lam_sweep,
            val_history=val_history,
            train_history_tail=history[-27:],
        ),
    )
    print(f"  [{tag}] training complete in {time.perf_counter()-t0:.1f}s.", flush=True)


def _eval_july_worker(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(1)
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    top = sp["topology"]
    models = sp["models"]  # list of {tag, ckpt_path}
    gbdt_pkl = Path(sp["gbdt_pkl"])

    with gbdt_pkl.open("rb") as fh:
        gbdt_fc = pickle.load(fh)

    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )
    hourly_grid = CausalHourlyGrid.from_carbon(bundle["carbon"])

    loaded = {
        m["tag"]: CVaRLagrangianAgent.load(Path(m["ckpt_path"]), device="cpu")[0]
        for m in models
    }

    per_day: dict[str, dict] = {d: {} for d in days}
    arrays_out: dict[str, np.ndarray] = {}

    for day in days:
        base_env = _make_env(bundle, day, top, record_assignments=True)
        gbdt_tab = build_predicted_window_table(
            gbdt_fc, base_env.carbon, base_env.jobs, base_env._forecast_horizons, grid=hourly_grid
        )

        for fc_label, pred_tab in (("oracle", None), ("gbdt_xgb", gbdt_tab)):
            for m in models:
                tag = m["tag"]
                agent = loaded[tag]
                env = base_env.clone_empty(record_assignments=True)
                if pred_tab is not None:
                    env._window_forecast = pred_tab
                    env._cached_obs_key = None
                    env._cached_obs = None
                pol = CVaRLagrangianPolicy(agent)
                while True:
                    action = pol.act(env)
                    _, _, done, truncated, _ = env.step(action)
                    if truncated:
                        raise RuntimeError(f"truncated on {day}")
                    if done:
                        break

                key = f"{fc_label}__{tag}"
                row, waits, _, _ = _summarize_env(
                    env, factors, bundle["carbon"], num_vcs, verify=True
                )
                q_vals = np.fromiter(env.job_qos.values(), dtype=np.float64, count=len(env.job_qos))
                per_day[day][key] = row
                arrays_out[f"w__{key}__{day}"] = waits
                arrays_out[f"q__{key}__{day}"] = np.clip(1.0 - q_vals, 0.0, 1.0)

    Path(out_json).write_text(json.dumps(dict(per_day=per_day)) + "\n")
    np.savez_compressed(out_npz, **arrays_out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=270)
    parser.add_argument("--val-every", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--train-worker", metavar="SPEC_JSON")
    parser.add_argument("--eval-worker", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()

    if args.train_worker:
        _train_worker(args.train_worker)
        return
    if args.eval_worker:
        _eval_july_worker(*args.eval_worker)
        return

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ref_sched = EDRLScheduler.load(
        ROOT / "results/exp10_action_conditioned_48h/best_model.pt", device="cpu"
    )
    top = ref_sched.topology

    budgets = [
        dict(tag="cvar_d65", cvar_budget=0.65, lambda_init=0.20, seed=0),
        dict(tag="cvar_d78", cvar_budget=0.78, lambda_init=0.12, seed=0),
        dict(tag="cvar_d90", cvar_budget=0.90, lambda_init=0.06, seed=0),
    ]

    if not args.skip_train:
        print(
            f"=== Training 3 CVaR-Lagrangian AC-D3QN budgets in parallel ({args.episodes} eps each) ===",
            flush=True,
        )
        procs = []
        for b in budgets:
            run_dir = ROOT / "results" / f"cvar_lagrangian_{b['tag']}"
            spec_p = TMP_DIR / f"train_{b['tag']}.json"
            spec_p.write_text(
                json.dumps(
                    dict(
                        tag=b["tag"],
                        cvar_budget=b["cvar_budget"],
                        lambda_init=b["lambda_init"],
                        episodes=args.episodes,
                        val_every=args.val_every,
                        seed=b["seed"],
                        run_dir=str(run_dir),
                        topology=top,
                    )
                )
            )
            proc = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--train-worker", str(spec_p)],
                cwd=str(ROOT),
            )
            procs.append((b["tag"], proc))
        for tag, proc in procs:
            if proc.wait() != 0:
                raise RuntimeError(f"CVaR training worker failed for {tag}")

    # Fit strictly causal GBDT forecaster (< 2021-06-11) for non-oracle July test
    print("\n=== Fitting causal GBDT forecaster (< 2021-06-11) & evaluating July 28d ===", flush=True)
    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
    )
    gbdt_fc = GBDTCarbonForecaster(
        n_estimators=80, max_depth=4, learning_rate=0.06, reg_lambda=8.0, min_child_weight=12.0, seed=0
    ).fit(bundle["carbon"], timestamp(TRAIN_CUTOFF_DAY))
    gbdt_pkl = TMP_DIR / "itno_gbdt.pkl"
    with gbdt_pkl.open("wb") as fh:
        pickle.dump(gbdt_fc, fh)

    models_spec = [
        dict(
            tag=b["tag"],
            ckpt_path=str(ROOT / "results" / f"cvar_lagrangian_{b['tag']}" / "best_model.pt"),
        )
        for b in budgets
    ]
    eval_spec = TMP_DIR / "eval_july_spec.json"
    eval_spec.write_text(
        json.dumps(dict(topology=top, models=models_spec, gbdt_pkl=str(gbdt_pkl)))
    )

    n_chunks = max(1, min(args.workers, len(JULY_28_DAYS)))
    chunks = [JULY_28_DAYS[i::n_chunks] for i in range(n_chunks)]
    procs = []
    files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"july_c{idx}.json"
        on = TMP_DIR / f"july_c{idx}.npz"
        for p in (oj, on):
            if p.exists():
                p.unlink()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--eval-worker",
                str(eval_spec),
                ",".join(ch),
                str(oj),
                str(on),
            ],
            cwd=str(ROOT),
        )
        procs.append((idx, proc))
        files.append((oj, on))
    for idx, proc in procs:
        if proc.wait() != 0:
            raise RuntimeError(f"July eval worker {idx} failed")

    per_day = {d: {} for d in JULY_28_DAYS}
    waits_by_k: dict[str, list[np.ndarray]] = {}
    qshort_by_k: dict[str, list[np.ndarray]] = {}
    keys_order: list[str] = []
    for oj, on in files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, ents in data["per_day"].items():
            for k, row in ents.items():
                if k not in waits_by_k:
                    waits_by_k[k] = []
                    qshort_by_k[k] = []
                    keys_order.append(k)
                per_day[day][k] = row
                waits_by_k[k].append(npz[f"w__{k}__{day}"])
                qshort_by_k[k].append(npz[f"q__{k}__{day}"])

    ef_ref = _load_ef_ref("IT-NO")
    ef_co2 = float(ef_ref["cohort_carbon_kg"])
    ef_cf = float(ef_ref["avg_cf"])
    ef_ci = float(ef_ref["avg_ci"])

    july_pooled: dict[str, dict] = {}
    for k in keys_order:
        rows = [per_day[d][k] for d in JULY_28_DAYS]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_p = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = (co2_tot * 1000.0 / max(e_tot, 1e-9)) / max(avg_cf, 1e-9)
        vs_fifo = 100.0 * (co2_tot - ef_co2) / ef_co2
        w_all = np.concatenate(waits_by_k[k]) / 3600.0
        q_all = np.concatenate(qshort_by_k[k])
        var_q, cvar_q = empirical_var_cvar(q_all, 0.95)
        var_w, cvar_w = empirical_var_cvar(w_all, 0.95)
        avg_score = 0.5 * (qos_p * 100.0 + (-vs_fifo))
        july_pooled[k] = dict(
            jobs=int(n_tot),
            cohort_carbon_kg=float(co2_tot),
            vs_fifo_pct=float(vs_fifo),
            sp_cf_pct=float(100.0 * (avg_cf - ef_cf) / ef_cf),
            tm_ci_pct=float(100.0 * (avg_ci - ef_ci) / ef_ci),
            mean_qos_pooled=float(qos_p),
            var95_qos_shortfall=float(var_q),
            cvar95_qos_shortfall=float(cvar_q),
            p95_wait_h=float(var_w),
            cvar95_wait_h=float(cvar_w),
            p99_wait_h=float(np.percentile(w_all, 99)),
            max_wait_h=float(np.max(w_all)),
            total_defers=int(sum(r["total_defers"] for r in rows)),
            short_defers=int(sum(r["short_defers"] for r in rows)),
            avg_score=float(avg_score),
        )

    train_summaries = {
        b["tag"]: json.loads(
            (ROOT / "results" / f"cvar_lagrangian_{b['tag']}" / "training_summary.json").read_text()
        )
        for b in budgets
    }
    report = dict(
        grid="IT-NO",
        train_days=list(MAY15_JUN10_TRAIN_DAYS),
        val_days=list(OPTION_B_VAL_DAYS),
        test_days=list(JULY_28_DAYS),
        budgets=budgets,
        train_and_june_val=train_summaries,
        july_28d_pooled=july_pooled,
        elapsed_seconds=float(time.perf_counter() - t_all),
    )
    write_json(OUT_JSON, report)
    print(f"\nSaved {OUT_JSON} (total elapsed: {time.perf_counter() - t_all:.1f}s).", flush=True)
    for k in keys_order:
        r = july_pooled[k]
        print(
            f"  {k:22s}: CO2={r['vs_fifo_pct']:+6.2f}% (sp {r['sp_cf_pct']:+5.2f}%, tm {r['tm_ci_pct']:+6.2f}%) "
            f"QoS={r['mean_qos_pooled']:.4f} CVaR95_q={r['cvar95_qos_shortfall']:.4f} "
            f"P95={r['p95_wait_h']:.2f}h Score={r['avg_score']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
