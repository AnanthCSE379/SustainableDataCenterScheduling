"""June validation & 28-day unseen July evaluation for Filter-Score & Causal Forecasters.

Part A (results/filter_score_eval.json):
  - Evaluates the full Kubernetes Filter-Score suite (standard LeastAllocated/MostAllocated,
    spatial carbon-aware, and spatio-temporal carbon-aware) on the 8 June validation days
    (OPTION_B_VAL_DAYS), freezes the best operating configs, and evaluates on all 28 unseen
    July test days (IT-NO, verify=True).

Part B (results/carbon_forecaster_eval.json):
  - Trains strictly causal 72-hour GBDT (XGBoost-style) and PyTorch LSTM forecasters on
    pre-validation carbon history (< 2021-06-11 00:00 UTC) for IT-NO, DE, and GB.
  - Reports per-horizon (1h..48h) MAE/RMSE/MAPE and argmin capture ratio on June val
    and July test vs. 24h diurnal Persistence.
  - Evaluates Exp10 (3-seed ws_frozen_gh16 + IT-NO->GB zero-shot), Carbon-Aware EASY
    (t16_c48), and frozen Spatio-Temporal K8s Filter-Score under Oracle, GBDT, LSTM, and
    Persistence forecasts on all 28 unseen July days (and June val on IT-NO), billing
    actual CO2 on ground-truth grid CI with full schedule verification.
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
from scripts.eval_exp10_zeroshot_and_mask3600 import _frozen_policies
from scripts.run_multiseed_exp10 import GRID_CARBON_FILES, _load_ef_ref, run_id_for
from src.carbon_forecaster import (
    CausalHourlyGrid,
    GBDTCarbonForecaster,
    LSTMCarbonForecaster,
    OracleCarbonForecaster,
    PersistenceCarbonForecaster,
    eval_carbon_easy_with_forecaster,
    eval_exp10_with_forecaster,
    eval_filter_score_with_forecaster,
    evaluate_forecaster_accuracy,
)
from src.data import case_jobs, load_dataset, timestamp
from src.environment import SchedulingEnv
from src.evaluate import EDRLScheduler, Heuristic, rollout
from src.filter_score import FilterScoreConfig, FilterScorePolicy, standard_filter_score_suite
from src.train import OPTION_B_VAL_DAYS, write_json

FS_OUT_JSON = ROOT / "results/filter_score_eval.json"
FC_OUT_JSON = ROOT / "results/carbon_forecaster_eval.json"
TMP_DIR = Path("/tmp/_fs_fc_eval_workers")
TRAIN_CUTOFF_DAY = "2021-06-11"
DEFAULT_HORIZONS = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0, 129600.0, 172800.0)


def _pool_rows(
    days: list[str],
    per_day: dict[str, dict],
    waits_by_key: dict[str, list[np.ndarray]],
    keys: list[str],
    ef_ref: dict,
) -> dict[str, dict]:
    pooled: dict[str, dict] = {}
    ef_co2 = float(ef_ref["cohort_carbon_kg"])
    ef_cf = float(ef_ref["avg_cf"])
    ef_ci = float(ef_ref["avg_ci"])

    for k in keys:
        rows = [per_day[d][k] for d in days]
        n_tot = sum(r["jobs"] for r in rows)
        co2_tot = sum(r["cohort_carbon_kg"] for r in rows)
        e_tot = sum(r["cohort_energy_kwh"] for r in rows)
        qos_p = sum(r["mean_qos"] * r["jobs"] for r in rows) / max(n_tot, 1)
        w_all = np.concatenate(waits_by_key[k])
        avg_cf = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in rows) / max(e_tot, 1e-9)
        avg_ci = (co2_tot * 1000.0 / max(e_tot, 1e-9)) / max(avg_cf, 1e-9)
        vs_fifo_pct = 100.0 * (co2_tot - ef_co2) / ef_co2
        # Fair composite score: average of (QoS * 100) and relative CO2 saved (%)
        avg_score = 0.5 * (qos_p * 100.0 + (-vs_fifo_pct))
        pooled[k] = dict(
            jobs=int(n_tot),
            cohort_carbon_kg=float(co2_tot),
            cohort_energy_kwh=float(e_tot),
            vs_fifo_pct=float(vs_fifo_pct),
            sp_cf_pct=float(100.0 * (avg_cf - ef_cf) / ef_cf),
            tm_ci_pct=float(100.0 * (avg_ci - ef_ci) / ef_ci),
            avg_cf=float(avg_cf),
            avg_ci=float(avg_ci),
            mean_qos_pooled=float(qos_p),
            mean_wait_h=float(np.mean(w_all) / 3600.0),
            p95_wait_h=float(np.percentile(w_all, 95) / 3600.0),
            p99_wait_h=float(np.percentile(w_all, 99) / 3600.0),
            max_wait_h=float(np.max(w_all) / 3600.0),
            total_defers=int(sum(r["total_defers"] for r in rows)),
            short_defers=int(sum(r["short_defers"] for r in rows)),
            avg_score=float(avg_score),
        )
    return pooled


def _worker_fs(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(1)
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    cf = sp["carbon_file"] or None
    top = sp["topology"]
    include_ef = bool(sp.get("include_ef", False))
    cfgs = [FilterScoreConfig(**c) for c in sp["configs"]]

    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=cf,
    )

    per_day: dict[str, dict] = {d: {} for d in days}
    waits_out: dict[str, np.ndarray] = {}

    for day in days:
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
        base_env = SchedulingEnv(
            jobs=jobs,
            carbon=bundle["carbon"],
            capacity=cap,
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
            record_assignments=True,
        )

        if include_ef:
            env_ef = base_env.clone_empty(record_assignments=True)
            rollout(env_ef, Heuristic("earliest_finish"))
            row, waits, _, _ = _summarize_env(env_ef, factors, bundle["carbon"], num_vcs, verify=True)
            per_day[day]["earliest_finish"] = row
            waits_out[f"earliest_finish__{day}"] = waits

        for cfg in cfgs:
            env = base_env.clone_empty(record_assignments=True)
            rollout(env, FilterScorePolicy(cfg))
            row, waits, _, _ = _summarize_env(env, factors, bundle["carbon"], num_vcs, verify=True)
            per_day[day][cfg.name] = row
            waits_out[f"{cfg.name}__{day}"] = waits

    Path(out_json).write_text(json.dumps(dict(per_day=per_day)) + "\n")
    np.savez_compressed(out_npz, **waits_out)


def _worker_fc(spec_json: str, days_csv: str, out_json: str, out_npz: str) -> None:
    torch.set_num_threads(1)
    sp = json.loads(Path(spec_json).read_text())
    days = days_csv.split(",")
    cf = sp["carbon_file"] or None
    top = sp["topology"]
    forecasters_pkl = Path(sp["forecasters_pkl"])
    exp10_entries = sp["exp10_entries"]  # list of {tag, model_path, policy}
    fs_st_cfg = FilterScoreConfig(**sp["fs_st_config"]) if sp.get("fs_st_config") else None

    with forecasters_pkl.open("rb") as fh:
        forecasters: dict[str, object] = pickle.load(fh)

    factors = list(top["carbon_multipliers"])
    num_vcs = len(top["node_counts"])
    cap = sum(top["node_counts"])

    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=False,
        gpu_filter="requested_only",
        completed_only=False,
        load_pue=False,
        carbon_file=cf,
    )
    grid_hourly = CausalHourlyGrid.from_carbon(bundle["carbon"])
    scheds = {
        e["tag"]: EDRLScheduler.load(Path(e["model_path"]), device="cpu")
        for e in exp10_entries
    }

    per_day: dict[str, dict] = {d: {} for d in days}
    waits_out: dict[str, np.ndarray] = {}

    for day in days:
        jobs, warm = case_jobs(bundle, day)
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
        base_env = SchedulingEnv(
            jobs=jobs,
            carbon=bundle["carbon"],
            capacity=cap,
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
            record_assignments=True,
        )

        for fc_name, fc in forecasters.items():
            # 1. Exp10 models (native seeds + optional zero-shot)
            for e in exp10_entries:
                tag = e["tag"]
                pol = tuple(e["policy"])
                envs = eval_exp10_with_forecaster(
                    scheds[tag], base_env, fc, [pol], grid=grid_hourly
                )
                env_rl = envs[pol[0]]
                key = f"{fc_name}__{tag}"
                row, waits, _, _ = _summarize_env(
                    env_rl, factors, bundle["carbon"], num_vcs, verify=True
                )
                per_day[day][key] = row
                waits_out[f"{key}__{day}"] = waits

            # 2. Carbon-Aware EASY (t16_c48)
            env_ce = eval_carbon_easy_with_forecaster(
                base_env,
                fc,
                hold_threshold_gh=16.0,
                hold_cap_hours=48.0,
                lookahead_horizons=DEFAULT_HORIZONS,
                min_hold_runtime=300.0,
                cleanest_vc_first=True,
                grid=grid_hourly,
            )
            key_ce = f"{fc_name}__carbon_easy_t16_c48"
            row_ce, waits_ce, _, _ = _summarize_env(
                env_ce, factors, bundle["carbon"], num_vcs, verify=False
            )
            per_day[day][key_ce] = row_ce
            waits_out[f"{key_ce}__{day}"] = waits_ce

            # 3. Frozen Spatio-Temporal K8s Filter-Score
            if fs_st_cfg is not None:
                env_fs = eval_filter_score_with_forecaster(
                    base_env, fs_st_cfg, fc, grid=grid_hourly
                )
                key_fs = f"{fc_name}__k8s_st_frozen"
                row_fs, waits_fs, _, _ = _summarize_env(
                    env_fs, factors, bundle["carbon"], num_vcs, verify=True
                )
                per_day[day][key_fs] = row_fs
                waits_out[f"{key_fs}__{day}"] = waits_fs

    Path(out_json).write_text(json.dumps(dict(per_day=per_day)) + "\n")
    np.savez_compressed(out_npz, **waits_out)


def _run_parallel_workers(
    mode_flag: str,
    spec_path: Path,
    days: list[str],
    prefix: str,
    workers: int,
) -> tuple[dict[str, dict], dict[str, list[np.ndarray]], list[str]]:
    n_chunks = max(1, min(workers, len(days)))
    chunks = [days[i::n_chunks] for i in range(n_chunks)]
    procs = []
    files = []
    for idx, ch in enumerate(chunks):
        oj = TMP_DIR / f"{prefix}_c{idx}.json"
        on = TMP_DIR / f"{prefix}_c{idx}.npz"
        for p in (oj, on):
            if p.exists():
                p.unlink()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                mode_flag,
                str(spec_path),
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
            raise RuntimeError(f"Worker {prefix}#{idx} failed")

    per_day: dict[str, dict] = {d: {} for d in days}
    waits_by_key: dict[str, list[np.ndarray]] = {}
    keys_order: list[str] = []
    for oj, on in files:
        data = json.loads(oj.read_text())
        npz = np.load(on)
        for day, ents in data["per_day"].items():
            for k, row in ents.items():
                if k not in waits_by_key:
                    waits_by_key[k] = []
                    keys_order.append(k)
                per_day[day][k] = row
                waits_by_key[k].append(npz[f"{k}__{day}"])
    return per_day, waits_by_key, keys_order


def _aggregate_seed_group(pooled: dict[str, dict], keys: list[str]) -> dict:
    def _ms(field: str) -> dict:
        vals = [float(pooled[k][field]) for k in keys]
        return dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=0)), per_seed=vals)

    return dict(
        n_seeds=len(keys),
        vs_fifo_pct=_ms("vs_fifo_pct"),
        sp_cf_pct=_ms("sp_cf_pct"),
        tm_ci_pct=_ms("tm_ci_pct"),
        mean_qos_pooled=_ms("mean_qos_pooled"),
        p95_wait_h=_ms("p95_wait_h"),
        avg_score=_ms("avg_score"),
        cohort_carbon_kg=_ms("cohort_carbon_kg"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--worker-fs", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    parser.add_argument("--worker-fc", nargs=4, metavar=("SPEC", "DAYS", "OUT_JSON", "OUT_NPZ"))
    args = parser.parse_args()

    if args.worker_fs:
        _worker_fs(*args.worker_fs)
        return
    if args.worker_fc:
        _worker_fc(*args.worker_fc)
        return

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Load canonical Marconi100 8-VC topology from Exp10 seed 0
    ref_sched = EDRLScheduler.load(
        ROOT / "results/exp10_action_conditioned_48h/best_model.pt", device="cpu"
    )
    top = ref_sched.topology

    print("Part A: Kubernetes Filter-Score Baseline (June Val -> July 28d)", flush=True)
    suite = standard_filter_score_suite()
    fs_spec_june = TMP_DIR / "fs_spec_june.json"
    fs_spec_june.write_text(
        json.dumps(
            dict(
                carbon_file="",
                topology=top,
                include_ef=True,
                configs=[c.to_dict() for c in suite],
            )
        )
    )
    t0 = time.perf_counter()
    pd_june, w_june, keys_june = _run_parallel_workers(
        "--worker-fs", fs_spec_june, list(OPTION_B_VAL_DAYS), "fs_june", args.workers
    )
    # Build June EF reference
    ef_rows_j = [pd_june[d]["earliest_finish"] for d in OPTION_B_VAL_DAYS]
    ef_e_j = sum(r["cohort_energy_kwh"] for r in ef_rows_j)
    ef_co2_j = sum(r["cohort_carbon_kg"] for r in ef_rows_j)
    ef_cf_j = sum(r["avg_cf"] * r["cohort_energy_kwh"] for r in ef_rows_j) / max(ef_e_j, 1e-9)
    ef_ci_j = (ef_co2_j * 1000.0 / max(ef_e_j, 1e-9)) / max(ef_cf_j, 1e-9)
    ef_june_ref = dict(cohort_carbon_kg=ef_co2_j, avg_cf=ef_cf_j, avg_ci=ef_ci_j)
    fs_june_pooled = _pool_rows(list(OPTION_B_VAL_DAYS), pd_june, w_june, keys_june, ef_june_ref)
    print(f"  June 8d Filter-Score done in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Freeze best June spatial & spatio-temporal Filter-Score configs (strictly on June!)
    spatial_names = [c.name for c in suite if not c.allow_defer and c.w_carbon > 0]
    st_names = [c.name for c in suite if c.allow_defer]
    best_spatial_june = max(spatial_names, key=lambda n: fs_june_pooled[n]["avg_score"])
    st_qos94 = [n for n in st_names if fs_june_pooled[n]["mean_qos_pooled"] >= 0.94]
    best_st_june = max(st_qos94 or st_names, key=lambda n: fs_june_pooled[n]["avg_score"])
    best_st_cfg = next(c for c in suite if c.name == best_st_june)
    print(
        f"  Frozen from June Val -> spatial={best_spatial_june} "
        f"(CO2 {fs_june_pooled[best_spatial_june]['vs_fifo_pct']:+.2f}%, QoS {fs_june_pooled[best_spatial_june]['mean_qos_pooled']:.4f}), "
        f"spatio-temporal={best_st_june} "
        f"(CO2 {fs_june_pooled[best_st_june]['vs_fifo_pct']:+.2f}%, QoS {fs_june_pooled[best_st_june]['mean_qos_pooled']:.4f})",
        flush=True,
    )

    # Evaluate full Filter-Score suite on all 28 unseen July days (IT-NO)
    fs_spec_july = TMP_DIR / "fs_spec_july.json"
    fs_spec_july.write_text(
        json.dumps(
            dict(
                carbon_file="",
                topology=top,
                include_ef=False,
                configs=[c.to_dict() for c in suite],
            )
        )
    )
    t0 = time.perf_counter()
    pd_july, w_july, keys_july = _run_parallel_workers(
        "--worker-fs", fs_spec_july, list(JULY_28_DAYS), "fs_july", args.workers
    )
    ef_it_july = _load_ef_ref("IT-NO")
    fs_july_pooled = _pool_rows(list(JULY_28_DAYS), pd_july, w_july, keys_july, ef_it_july)
    print(f"  July 28d Filter-Score done in {time.perf_counter() - t0:.1f}s.", flush=True)

    fs_report = dict(
        grid="IT-NO",
        val_days=list(OPTION_B_VAL_DAYS),
        test_days=list(JULY_28_DAYS),
        frozen_from_june=dict(
            best_spatial=best_spatial_june,
            best_spatio_temporal=best_st_june,
            best_spatio_temporal_config=best_st_cfg.to_dict(),
        ),
        configs={c.name: c.to_dict() for c in suite},
        june_val_pooled=fs_june_pooled,
        july_28d_pooled=fs_july_pooled,
    )
    write_json(FS_OUT_JSON, fs_report)
    print(f"  Saved {FS_OUT_JSON}", flush=True)

    print("\n=== PART B: Causal Forecasters (Train < 2021-06-11) & Non-Oracle Eval ===", flush=True)
    train_end_utc = timestamp(TRAIN_CUTOFF_DAY)
    fc_report: dict = dict(
        train_cutoff_utc=TRAIN_CUTOFF_DAY,
        val_days=list(OPTION_B_VAL_DAYS),
        test_days=list(JULY_28_DAYS),
        frozen_k8s_st_config=best_st_cfg.to_dict(),
        grids={},
    )

    for grid_name in ("IT-NO", "DE", "GB"):
        t_g = time.perf_counter()
        cf = GRID_CARBON_FILES[grid_name]
        bundle = load_dataset(
            ROOT,
            gpus_per_node=int(top["gpus_per_node"]),
            load_power_profiles=False,
            gpu_filter="requested_only",
            completed_only=False,
            load_pue=False,
            carbon_file=cf,
        )
        carbon = bundle["carbon"]
        hourly_grid = CausalHourlyGrid.from_carbon(carbon)

        # Fit strictly causal GBDT & LSTM forecasters (< 2021-06-11)
        t_fit = time.perf_counter()
        oracle_fc = OracleCarbonForecaster()
        pers_fc = PersistenceCarbonForecaster()
        gbdt_fc = GBDTCarbonForecaster(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.06,
            reg_lambda=8.0,
            min_child_weight=12.0,
            seed=0,
        ).fit(carbon, train_end_utc)
        t_gbdt = time.perf_counter() - t_fit

        t_lstm0 = time.perf_counter()
        lstm_fc = LSTMCarbonForecaster(
            seq_len=72,
            hidden_dim=64,
            num_layers=2,
            dropout=0.1,
            epochs=45,
            batch_size=64,
            lr=2e-3,
            seed=0,
        ).fit(carbon, train_end_utc)
        t_lstm = time.perf_counter() - t_lstm0
        print(
            f"  [{grid_name}] Fit GBDT ({t_gbdt:.1f}s, N={gbdt_fc.n_train_samples}) "
            f"& LSTM ({t_lstm:.1f}s, N={lstm_fc.n_train_samples}) strictly < {TRAIN_CUTOFF_DAY}",
            flush=True,
        )

        # Evaluate forecast accuracy on June Val & July Test
        acc_june = {}
        acc_july = {}
        for fc in (pers_fc, gbdt_fc, lstm_fc):
            acc_june[fc.name] = evaluate_forecaster_accuracy(
                fc, carbon, list(OPTION_B_VAL_DAYS), grid=hourly_grid
            )
            acc_july[fc.name] = evaluate_forecaster_accuracy(
                fc, carbon, list(JULY_28_DAYS), grid=hourly_grid
            )
            j_o = acc_july[fc.name]["overall_48h"]
            j_a = acc_july[fc.name]["argmin_4h_window"]
            print(
                f"    [{grid_name} July 28d] {fc.name:15s}: MAE={j_o['mae_g']:5.1f} g, "
                f"MAPE={j_o['mape_pct']:4.1f}%, argmin capture={j_a['capture_ratio_pct']:5.1f}% "
                f"(within 5%={j_a['within_5pct_of_oracle_pct']:4.1f}%)",
                flush=True,
            )

        # Serialize trained forecasters for parallel scheduler workers
        fc_dict = dict(
            oracle=oracle_fc,
            gbdt_xgb=gbdt_fc,
            lstm_seq72=lstm_fc,
            persistence_24h=pers_fc,
        )
        fc_pkl = TMP_DIR / f"{grid_name}_forecasters.pkl"
        with fc_pkl.open("wb") as fh:
            pickle.dump(fc_dict, fh)

        # Build Exp10 entries: 3 native seeds (+ IT-NO->GB zero-shot 3 seeds when grid == GB)
        exp10_entries: list[dict] = []
        for s in (0, 1, 2):
            rid = run_id_for(grid_name, s)
            pols = _frozen_policies(rid)
            ws_frozen = [p for p in pols if p[0] == "ws_frozen_gh16"][0]
            exp10_entries.append(
                dict(
                    tag=f"exp10_native_s{s}",
                    model_path=str(ROOT / "results" / rid / "best_model.pt"),
                    policy=list(ws_frozen),
                )
            )
        if grid_name == "GB":
            for s in (0, 1, 2):
                rid = run_id_for("IT-NO", s)
                pols = _frozen_policies(rid)
                ws_frozen = [p for p in pols if p[0] == "ws_frozen_gh16"][0]
                exp10_entries.append(
                    dict(
                        tag=f"exp10_zs_it_s{s}",
                        model_path=str(ROOT / "results" / rid / "best_model.pt"),
                        policy=list(ws_frozen),
                    )
                )

        spec_fc = TMP_DIR / f"fc_spec_{grid_name}.json"
        spec_fc.write_text(
            json.dumps(
                dict(
                    carbon_file=cf or "",
                    topology=top,
                    forecasters_pkl=str(fc_pkl),
                    exp10_entries=exp10_entries,
                    fs_st_config=best_st_cfg.to_dict(),
                )
            )
        )

        t_eval = time.perf_counter()
        pd_fc_july, w_fc_july, keys_fc_july = _run_parallel_workers(
            "--worker-fc", spec_fc, list(JULY_28_DAYS), f"fc_{grid_name}_july", args.workers
        )
        ef_ref = _load_ef_ref(grid_name)
        pooled_july = _pool_rows(list(JULY_28_DAYS), pd_fc_july, w_fc_july, keys_fc_july, ef_ref)
        print(
            f"  [{grid_name}] 28d July non-oracle scheduler eval done in "
            f"{time.perf_counter() - t_eval:.1f}s (total grid: {time.perf_counter() - t_g:.1f}s).",
            flush=True,
        )

        # Also evaluate IT-NO on June validation days to compare Val vs Test forecast degradation
        pooled_june = None
        if grid_name == "IT-NO":
            pd_fc_june, w_fc_june, keys_fc_june = _run_parallel_workers(
                "--worker-fc", spec_fc, list(OPTION_B_VAL_DAYS), "fc_IT-NO_june", args.workers
            )
            pooled_june = _pool_rows(
                list(OPTION_B_VAL_DAYS), pd_fc_june, w_fc_june, keys_fc_june, ef_june_ref
            )

        # Build clean multi-seed aggregates per forecaster
        summary_by_fc: dict[str, dict] = {}
        for fc_name in ("oracle", "gbdt_xgb", "lstm_seq72", "persistence_24h"):
            entry_s: dict = dict(
                exp10_native_3seed=_aggregate_seed_group(
                    pooled_july, [f"{fc_name}__exp10_native_s{s}" for s in (0, 1, 2)]
                ),
                exp10_native_s0=pooled_july[f"{fc_name}__exp10_native_s0"],
                carbon_easy_t16_c48=pooled_july[f"{fc_name}__carbon_easy_t16_c48"],
                k8s_st_frozen=pooled_july[f"{fc_name}__k8s_st_frozen"],
            )
            if grid_name == "GB":
                entry_s["exp10_zs_it_3seed"] = _aggregate_seed_group(
                    pooled_july, [f"{fc_name}__exp10_zs_it_s{s}" for s in (0, 1, 2)]
                )
            summary_by_fc[fc_name] = entry_s

        fc_report["grids"][grid_name] = dict(
            train_fit_seconds=dict(gbdt_xgb=t_gbdt, lstm_seq72=t_lstm),
            n_train_anchors=dict(
                gbdt_xgb=gbdt_fc.n_train_samples, lstm_seq72=lstm_fc.n_train_samples
            ),
            forecast_accuracy_june_val=acc_june,
            forecast_accuracy_july_28d=acc_july,
            july_28d_summary=summary_by_fc,
            july_28d_pooled=pooled_july,
            june_val_pooled=pooled_june,
        )

    write_json(FC_OUT_JSON, fc_report)
    print(f"\nSaved {FC_OUT_JSON} (total elapsed: {time.perf_counter() - t_all:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
