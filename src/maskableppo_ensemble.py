"""3-agent Action-Conditioned MaskablePPO ensemble with June W(s) selection and July evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
import torch as th

from .data import load_dataset
from .environment import PROTOCOL, SchedulingEnv
from .evaluate import Heuristic, rollout
from .maskableppo import (
    ActionConditionedMaskablePolicy,
    MaskableActorCriticPolicy,
    MaskablePPO,
    MaskablePPOScheduler,
    MaskableSchedulingGymEnv,
)
from .rewards import DEFAULT_PREFERENCES
from .train import (
    MAY15_JUN10_TRAIN_DAYS,
    OPTION_B_TRAIN_DAYS,
    OPTION_B_VAL_DAYS,
    ROOT,
    make_env_factory,
    make_topology,
    worker_lock,
    write_json,
)

AGENT_SPECS: tuple[tuple[str, tuple[float, float]], ...] = (
    ("agent0_carbon", DEFAULT_PREFERENCES[0]),
    ("agent1_balanced", DEFAULT_PREFERENCES[1]),
    ("agent2_qos", DEFAULT_PREFERENCES[2]),
)

JULY_28_DAYS: list[str] = [f"2021-07-{d:02d}" for d in range(2, 30)]


class _PreferenceValidationCallback(BaseCallback):
    """Validates a single specialized MaskablePPO agent on June using its own (lambda_CE, lambda_QoS)."""

    def __init__(
        self,
        gym_env: MaskableSchedulingGymEnv,
        env_factories: dict[str, Any],
        val_days: list[str],
        topology: dict[str, Any],
        config: dict[str, Any],
        run_dir: Path,
        preference: tuple[float, float],
        val_every_episodes: int = 50,
        max_episodes: int = 250,
        agent_label: str = "agent",
        verbose_print: bool = True,
    ):
        super().__init__(verbose=0)
        self.gym_env = gym_env
        self.env_factories = env_factories
        self.val_days = list(val_days)
        self.topology = topology
        self.config = config
        self.run_dir = run_dir
        self.preference = (float(preference[0]), float(preference[1]))
        p_sum = max(self.preference[0] + self.preference[1], 1e-9)
        self.w_ce = self.preference[0] / p_sum
        self.w_qos = self.preference[1] / p_sum
        self.val_every_episodes = max(1, int(val_every_episodes))
        self.max_episodes = int(max_episodes)
        self.agent_label = agent_label
        self.verbose_print = verbose_print

        self.val_envs = {d: env_factories[d]() for d in self.val_days}
        self.val_ref_ce = (
            float(
                sum(
                    rollout(self.val_envs[d], Heuristic("earliest_finish"))["cohort_carbon_kg"]
                    for d in self.val_days
                )
            )
            if self.val_days
            else 0.0
        )
        self.ef_reference: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []
        self.val_history: list[dict[str, Any]] = []
        self.best_val_score = -float("inf")
        self._processed_episodes = 0
        self._t0 = time.perf_counter()

    def _run_validation(self, ep_num: int) -> None:
        if not self.val_days:
            return
        assert isinstance(self.model.policy, MaskableActorCriticPolicy)
        sched = MaskablePPOScheduler(
            self.model.policy, self.topology, self.config, device=self.model.device
        )
        rows = []
        for d in self.val_days:
            ve = self.val_envs[d]
            ve.reset()
            while True:
                act = sched.act(ve)
                _, _, dn, _, _ = ve.step(act)
                if dn:
                    break
            rows.append(ve.metrics(verify=False))

        v_jobs = sum(r["jobs"] for r in rows)
        v_ce = float(sum(r["cohort_carbon_kg"] for r in rows))
        v_qos = float(sum(r["mean_qos"] * r["jobs"] for r in rows) / max(v_jobs, 1))
        ce_saving = 1.0 - (v_ce / max(self.val_ref_ce, 1e-6))
        # Preference-aligned validation score for this specialized agent
        v_score = self.w_ce * ce_saving + self.w_qos * v_qos
        val_rec = dict(
            episode=ep_num,
            total_steps=int(self.num_timesteps),
            val_days=self.val_days,
            preference=list(self.preference),
            pooled_carbon_kg=v_ce,
            pooled_mean_qos=v_qos,
            ref_ef_carbon_kg=self.val_ref_ce,
            co2_saving_pct=ce_saving * 100.0,
            val_score=v_score,
        )
        self.val_history.append(val_rec)
        write_json(self.run_dir / "validation_history.json", self.val_history)

        is_best = v_score > self.best_val_score
        if is_best:
            self.best_val_score = v_score
            sched.save(
                self.run_dir / "best_model.pt",
                extra=dict(
                    selected_episode=ep_num,
                    total_steps=int(self.num_timesteps),
                    preference=list(self.preference),
                    val_summary=val_rec,
                ),
            )
        if self.verbose_print:
            tag = " *BEST*" if is_best else ""
            print(
                f"  [{self.agent_label} VAL Ep {ep_num:4d}] June CO2={-ce_saving * 100.0:+.2f}% "
                f"| QoS={v_qos:.4f} | pref_score={v_score:.4f}{tag}",
                flush=True,
            )

    def _on_step(self) -> bool:
        while self._processed_episodes < len(self.gym_env.completed_episodes):
            ep_rec = dict(self.gym_env.completed_episodes[self._processed_episodes])
            self._processed_episodes += 1
            ep_num = int(ep_rec["episode"])
            day = str(ep_rec["day"])
            if day not in self.ef_reference:
                self.ef_reference[day] = float(
                    rollout(self.env_factories[day](), Heuristic("earliest_finish"))[
                        "cohort_carbon_kg"
                    ]
                )
            ef_ce = self.ef_reference[day]
            ep_rec["total_steps"] = int(self.num_timesteps)
            ep_rec["ef_carbon_kg"] = ef_ce
            ep_rec["carbon_ratio_vs_ef"] = float(ep_rec["cohort_carbon_kg"]) / max(ef_ce, 1e-9)
            self.history.append(ep_rec)

            if self.verbose_print and (
                ep_num == 1
                or ep_num % max(1, self.max_episodes // 10) == 0
                or ep_num == self.max_episodes
            ):
                elapsed = time.perf_counter() - self._t0
                co2_pct = (ep_rec["carbon_ratio_vs_ef"] - 1.0) * 100.0
                print(
                    f"[{self.agent_label} Ep {ep_num:4d}/{self.max_episodes}] day={day} "
                    f"CO2={co2_pct:+.2f}% QoS={ep_rec['mean_qos']:.4f} "
                    f"defers={sum(ep_rec['action_counts'][8:])} ({elapsed:.1f}s)",
                    flush=True,
                )

            if ep_num % self.val_every_episodes == 0 or ep_num == self.max_episodes:
                self._run_validation(ep_num)
                write_json(self.run_dir / "training_history.json", self.history)
                write_json(
                    self.run_dir / "status.json",
                    dict(
                        protocol=PROTOCOL,
                        algo="maskable_ppo_ensemble_member",
                        agent=self.agent_label,
                        preference=list(self.preference),
                        status="training",
                        episode=ep_num,
                        max_episodes=self.max_episodes,
                        total_steps=int(self.num_timesteps),
                        best_val_score=self.best_val_score,
                        pid=os.getpid(),
                    ),
                )

            if ep_num >= self.max_episodes:
                return False
        return True


def _extract_raw_logits(policy: MaskableActorCriticPolicy, obs_t: th.Tensor) -> np.ndarray:
    """Return unmasked action logits shape (action_dim,) for one observation tensor (1, obs_dim)."""
    with th.no_grad():
        if isinstance(policy, ActionConditionedMaskablePolicy):
            action_feats, _ = policy._extract_ac_features(obs_t)
            logits = policy.action_scorer(action_feats).squeeze(-1)
        else:
            features = policy.extract_features(obs_t, policy.pi_features_extractor)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            logits = policy.action_net(latent_pi)
    return logits[0].cpu().numpy().astype(np.float64)


def _standardize_valid_logits(raw_logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Shift- and scale-invariant z-score of raw logits over valid actions only."""
    valid = raw_logits[mask]
    if valid.size <= 1:
        return np.zeros_like(raw_logits)
    mu = float(valid.mean())
    sigma = float(valid.std())
    if sigma <= 1e-8:
        return np.zeros_like(raw_logits)
    return (raw_logits - mu) / sigma


class MaskablePPOEnsembleScheduler:
    """Combines 3 specialized MaskablePPO policies via static W or job-size-dependent W(s)."""

    def __init__(
        self,
        schedulers: list[MaskablePPOScheduler],
        preferences: list[tuple[float, float]] | None = None,
        device: str | th.device = "cpu",
    ):
        if not schedulers:
            raise ValueError("MaskablePPOEnsembleScheduler requires at least one scheduler")
        self.device = th.device(device)
        self.schedulers = schedulers
        for s in self.schedulers:
            s.policy.to(self.device)
            s.policy.set_training_mode(False)
        self.topology = schedulers[0].topology
        self.config = schedulers[0].config
        self.preferences = (
            [tuple(float(x) for x in p) for p in preferences]
            if preferences is not None
            else [tuple(DEFAULT_PREFERENCES[i]) for i in range(len(schedulers))]
        )

    @classmethod
    def load_dir(
        cls,
        ensemble_dir: str | Path,
        checkpoint_name: str = "best_model.pt",
        device: str | th.device = "cpu",
    ) -> "MaskablePPOEnsembleScheduler":
        base = Path(ensemble_dir)
        scheds: list[MaskablePPOScheduler] = []
        prefs: list[tuple[float, float]] = []
        for name, pref in AGENT_SPECS:
            ckpt = base / name / checkpoint_name
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing ensemble member checkpoint: {ckpt}")
            scheds.append(MaskablePPOScheduler.load(ckpt, device=device))
            prefs.append(pref)
        return cls(scheds, preferences=prefs, device=device)

    def combined_scores(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        weights: np.ndarray | list[float],
    ) -> np.ndarray:
        """Compute weighted sum of z-scored valid-action logits across the 3 PPO agents."""
        w = np.asarray(weights, dtype=np.float64)
        mask_arr = np.asarray(mask, dtype=bool)
        if w.shape != (len(self.schedulers),) or (w < 0).any() or w.sum() <= 0 or not mask_arr.any():
            raise ValueError("invalid ensemble weights or all-False mask")
        w_norm = w / w.sum()
        obs_t = th.as_tensor(obs, dtype=th.float32, device=self.device).unsqueeze(0)
        scores = np.zeros(len(mask_arr), dtype=np.float64)
        for weight, sched in zip(w_norm, self.schedulers):
            if weight <= 0.0:
                continue
            raw = _extract_raw_logits(sched.policy, obs_t)
            z = _standardize_valid_logits(raw, mask_arr)
            scores += weight * z
        return np.where(mask_arr, scores, -np.inf)

    def make_static_policy(self, weights: list[float] | tuple[float, ...]):
        w = tuple(float(x) for x in weights)
        ens = self

        class _StaticPolicy:
            def act(self, env: SchedulingEnv) -> int:
                return int(ens.combined_scores(env.observation(), env.mask(), w).argmax())

        return _StaticPolicy()

    def make_ws_policy(
        self,
        w_lo: list[float] | tuple[float, ...],
        w_hi: list[float] | tuple[float, ...],
        threshold_gh: float = 16.0,
    ):
        lo = tuple(float(x) for x in w_lo)
        hi = tuple(float(x) for x in w_hi)
        thr = float(threshold_gh)
        ens = self

        class _WSPolicy:
            def act(self, env: SchedulingEnv) -> int:
                job = env.jobs[env.cursor]
                gh = float(job.gpus) * (float(job.runtime) / 3600.0)
                w = hi if gh >= thr else lo
                return int(ens.combined_scores(env.observation(), env.mask(), w).argmax())

        return _WSPolicy()


def _eval_policies_on_days(
    ens: MaskablePPOEnsembleScheduler,
    bundle: dict[str, Any],
    days: list[str],
    policy_specs: list[tuple[str, str, list[float], list[float], float]],
    verify: bool = True,
) -> dict[str, Any]:
    """Evaluate Earliest-Finish plus multiple static/W(s) PPO ensemble policies in lockstep."""
    cfg = ens.config
    top = ens.topology
    factors = [float(x) for x in top["carbon_multipliers"]]
    n_agents = len(ens.schedulers)
    k_pol = len(policy_specs)

    parsed = []
    for name, mode, wlo_l, whi_l, thr in policy_specs:
        wlo = np.asarray(wlo_l, dtype=np.float64)
        wlo = wlo / wlo.sum()
        whi = np.asarray(whi_l, dtype=np.float64)
        whi = whi / whi.sum()
        parsed.append((name, mode, wlo, whi, float(thr)))

    ef_co2 = ef_e = ef_cf_num = 0.0
    agg = {
        s[0]: dict(co2=0.0, e=0.0, cf_num=0.0, qos_num=0.0, n_jobs=0, waits=[], defers=0, short_def=0)
        for s in policy_specs
    }

    for day in days:
        base_env = make_env_factory(bundle, day, top, cfg)()
        env_ef = base_env.clone_empty(record_assignments=True)
        m_ef = rollout(env_ef, Heuristic("earliest_finish"))
        recs_ef = env_ef.schedule_records()
        ef_co2 += m_ef["cohort_carbon_kg"]
        ef_e += sum(r["energy_kwh"] for r in recs_ef)
        ef_cf_num += sum(r["energy_kwh"] * factors[r["vc_id"]] for r in recs_ef)

        envs = [base_env.clone_empty(record_assignments=True) for _ in range(k_pol)]
        jobs = envs[0].jobs
        n_jobs = len(jobs)
        state_dim = envs[0].state_dim
        obs_buf = np.empty((k_pol, state_dim), dtype=np.float32)
        w_mat = np.empty((k_pol, n_agents), dtype=np.float64)

        with th.no_grad():
            for j_idx in range(n_jobs):
                job = jobs[j_idx]
                gh = float(job.gpus) * (float(job.runtime) / 3600.0)
                mask = envs[0].mask()
                for k, (env, (_, mode, wlo, whi, thr)) in enumerate(zip(envs, parsed)):
                    obs_buf[k] = env.observation()
                    w_mat[k] = whi if (mode == "static" or gh >= thr) else wlo

                obs_t = th.from_numpy(obs_buf).to(ens.device)
                z_logits = np.empty((n_agents, k_pol, len(mask)), dtype=np.float64)
                for n, sched in enumerate(ens.schedulers):
                    pol = sched.policy
                    if isinstance(pol, ActionConditionedMaskablePolicy):
                        af, _ = pol._extract_ac_features(obs_t)
                        raw = pol.action_scorer(af).squeeze(-1).cpu().numpy().astype(np.float64)
                    else:
                        feat = pol.extract_features(obs_t, pol.pi_features_extractor)
                        lat = pol.mlp_extractor.forward_actor(feat)
                        raw = pol.action_net(lat).cpu().numpy().astype(np.float64)
                    valid = raw[:, mask]
                    if valid.shape[1] <= 1:
                        z_logits[n] = 0.0
                    else:
                        mu = valid.mean(axis=1, keepdims=True)
                        sd = valid.std(axis=1, keepdims=True)
                        z_logits[n] = np.where(sd > 1e-8, (raw - mu) / np.maximum(sd, 1e-8), 0.0)

                scores = np.einsum("kn,nkj->kj", w_mat, z_logits)
                scores[:, ~mask] = -np.inf
                actions = scores.argmax(axis=1)
                for k, env in enumerate(envs):
                    env.step(int(actions[k]))

        for (name, *_), env in zip(policy_specs, envs):
            m = env.metrics(verify=verify)
            recs = env.schedule_records()
            a = agg[name]
            a["co2"] += m["cohort_carbon_kg"]
            a["e"] += sum(r["energy_kwh"] for r in recs)
            a["cf_num"] += sum(r["energy_kwh"] * factors[r["vc_id"]] for r in recs)
            a["qos_num"] += m["mean_qos"] * len(recs)
            a["n_jobs"] += len(recs)
            a["waits"].extend(r["wait_seconds"] for r in recs)
            for r in recs:
                if env.defer_counts.get(r["job_id"], 0) > 0:
                    a["defers"] += 1
                    if r["runtime_seconds"] < 1800.0:
                        a["short_def"] += 1

    ef_cf = ef_cf_num / max(ef_e, 1e-9)
    ef_ci = (ef_co2 * 1000.0 / max(ef_e, 1e-9)) / max(ef_cf, 1e-9)
    summary: dict[str, Any] = {}
    for name, mode, wlo, whi, thr in policy_specs:
        a = agg[name]
        co2_pct = (a["co2"] / max(ef_co2, 1e-9) - 1.0) * 100.0
        avg_cf = a["cf_num"] / max(a["e"], 1e-9)
        avg_ci = (a["co2"] * 1000.0 / max(a["e"], 1e-9)) / max(avg_cf, 1e-9)
        sp_pct = (avg_cf / max(ef_cf, 1e-9) - 1.0) * 100.0
        tm_pct = (avg_ci / max(ef_ci, 1e-9) - 1.0) * 100.0
        qos = a["qos_num"] / max(a["n_jobs"], 1)
        waits = np.asarray(a["waits"], dtype=np.float64)
        val_score = qos - (a["co2"] / max(ef_co2, 1e-9))
        summary[name] = dict(
            mode=mode,
            w_lo=wlo,
            w_hi=whi,
            threshold_gh=thr,
            co2_kg=a["co2"],
            vs_fifo_pct=co2_pct,
            sp_cf_pct=sp_pct,
            tm_ci_pct=tm_pct,
            mean_qos=qos,
            val_score=val_score,
            mean_wait_s=float(waits.mean()),
            p95_wait_h=float(np.percentile(waits, 95) / 3600.0),
            defers=a["defers"],
            short_defers=a["short_def"],
            num_jobs=a["n_jobs"],
        )
    return dict(
        days=days,
        ef_carbon_kg=ef_co2,
        ef_avg_cf=ef_cf,
        ef_avg_ci=ef_ci,
        policies=summary,
    )


DEFAULT_WS_CANDIDATES: list[tuple[str, str, list[float], list[float], float]] = [
    ("agent0_carbon", "static", [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 16.0),
    ("agent1_balanced", "static", [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], 16.0),
    ("agent2_qos", "static", [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 16.0),
    ("static_equal", "static", [1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3], 16.0),
    ("ws_bal_ce_gh16", "step_gh", [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 16.0),
    ("ws_qos_ce_gh16", "step_gh", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 16.0),
    ("ws_m12_gh16", "step_gh", [0.4, 0.2, 0.4], [0.8, 0.2, 0.0], 16.0),
    ("ws_bal_ce_gh8", "step_gh", [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 8.0),
    ("ws_qos_ce_gh8", "step_gh", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 8.0),
    ("ws_bal_ce_gh4", "step_gh", [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 4.0),
]


def _train_single_member(
    agent_idx: int,
    run_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    agent_name, pref = AGENT_SPECS[agent_idx]
    member_dir = run_dir / agent_name
    base_cfg = json.loads((ROOT / "config.json").read_text())

    if args.split_preset == "may15_jun10":
        train_days = list(MAY15_JUN10_TRAIN_DAYS)
        val_days = list(OPTION_B_VAL_DAYS)
    elif args.split_preset == "option_b":
        train_days = list(OPTION_B_TRAIN_DAYS)
        val_days = list(OPTION_B_VAL_DAYS)
    else:
        train_days = list(base_cfg["train_days"])
        val_days = list(base_cfg["val_days"])

    defer_horizons = (
        [float(x) for x in str(args.defer_horizons).split(",") if x.strip()]
        if args.defer_horizons
        else []
    )
    hidden = [int(x) for x in str(args.hidden).split(",") if x.strip()]
    heads = [int(x) for x in str(args.heads).split(",") if x.strip()]

    episodes = 4 if args.smoke else int(args.episodes)
    val_every = 2 if args.smoke else int(args.val_every)
    n_steps = 256 if args.smoke else int(args.n_steps)
    batch_size = 64 if args.smoke else int(args.batch_size)
    agent_seed = int(args.seed) * 100 + agent_idx

    config: dict[str, Any] = dict(
        protocol=PROTOCOL,
        algo="maskable_ppo",
        ensemble_member=agent_name,
        preference=list(pref),
        policy="ActionConditionedPolicy" if args.arch == "action_conditioned" else "MlpPolicy",
        arch=str(args.arch),
        train_days=train_days,
        val_days=val_days,
        virtual_clusters=int(base_cfg.get("virtual_clusters", 8)),
        gpus_per_node=int(base_cfg.get("gpus_per_node", 4)),
        gpu_power_watts=float(base_cfg.get("gpu_power_watts", 600.0)),
        power_mode=str(base_cfg.get("power_mode", "paper")),
        gpu_filter=str(base_cfg.get("gpu_filter", "requested_only")),
        completed_only=bool(base_cfg.get("completed_only", False)),
        use_pue=bool(base_cfg.get("use_pue", False)),
        topology_seed=int(base_cfg.get("topology_seed", 0)),
        state_mode=str(args.state_mode),
        reward_mode=str(args.reward_mode),
        defer_horizons=defer_horizons,
        max_total_defer=float(args.max_total_defer),
        min_defer_runtime=float(args.min_defer_runtime),
        min_defer_gpu_hours=float(args.min_defer_gpu_hours),
        vc_backfill=bool(args.vc_backfill),
        carbon_file=args.carbon_file,
        hidden=hidden,
        heads=heads,
        layer_norm=True,
        episodes=episodes,
        val_every=val_every,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=int(args.n_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_range=float(args.clip_range),
        ent_coef=float(args.ent_coef),
        vf_coef=float(args.vf_coef),
        max_grad_norm=float(args.max_grad_norm),
        learning_rate=float(args.learning_rate),
        seed=agent_seed,
        device=str(args.device),
    )

    th.set_num_threads(int(args.cpu_threads))
    with worker_lock(member_dir):
        try:
            bundle = load_dataset(
                ROOT,
                gpus_per_node=int(config["gpus_per_node"]),
                load_power_profiles=(config["power_mode"] == "trace"),
                gpu_filter=str(config["gpu_filter"]),
                completed_only=bool(config["completed_only"]),
                load_pue=bool(config["use_pue"]),
                carbon_file=config.get("carbon_file"),
            )
            all_days = sorted(set(train_days) | set(val_days))
            topology = make_topology(bundle, all_days, config)
            env_factories = {d: make_env_factory(bundle, d, topology, config) for d in all_days}

            write_json(member_dir / "configuration.json", config)
            write_json(member_dir / "topology.json", topology)

            # Pure single-preference training (ws_threshold_gh=0.0 disables thresholding during training)
            gym_env = MaskableSchedulingGymEnv(
                env_factories=env_factories,
                train_days=train_days,
                pref_lo=pref,
                pref_hi=pref,
                ws_threshold_gh=0.0,
                seed=agent_seed,
            )
            vec_env = DummyVecEnv([lambda: gym_env])
            avg_jobs_per_day = int(
                np.mean([len(gym_env.envs[d].jobs) for d in train_days]) + 100
            )
            total_timesteps_cap = (episodes + 5) * max(avg_jobs_per_day, n_steps)

            if args.arch == "action_conditioned":
                vc_caps = [
                    int(n) * int(topology["gpus_per_node"]) for n in topology["node_counts"]
                ]
                policy_name = "ActionConditionedPolicy"
                policy_kwargs: dict[str, Any] = dict(
                    vc_factors=tuple(float(x) for x in topology["carbon_multipliers"]),
                    defer_horizons=tuple(defer_horizons),
                    vc_capacities=vc_caps,
                    hidden=tuple(hidden),
                    heads=tuple(heads),
                    layer_norm=True,
                )
            else:
                policy_name = "MlpPolicy"
                policy_kwargs = dict(net_arch=dict(pi=hidden, vf=heads))

            ppo = MaskablePPO(
                policy=policy_name,
                env=vec_env,
                learning_rate=float(args.learning_rate),
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=int(args.n_epochs),
                gamma=float(args.gamma),
                gae_lambda=float(args.gae_lambda),
                clip_range=float(args.clip_range),
                ent_coef=float(args.ent_coef),
                vf_coef=float(args.vf_coef),
                max_grad_norm=float(args.max_grad_norm),
                policy_kwargs=policy_kwargs,
                seed=agent_seed,
                device=str(args.device),
                verbose=0,
            )

            print(
                f"[{agent_name}] pref={pref} | {policy_name} | eps={episodes} "
                f"n_steps={n_steps} bs={batch_size} ent={args.ent_coef} lr={args.learning_rate} seed={agent_seed}",
                flush=True,
            )

            cb = _PreferenceValidationCallback(
                gym_env=gym_env,
                env_factories=env_factories,
                val_days=val_days,
                topology=topology,
                config=config,
                run_dir=member_dir,
                preference=pref,
                val_every_episodes=val_every,
                max_episodes=episodes,
                agent_label=agent_name,
                verbose_print=True,
            )
            ppo.learn(total_timesteps=total_timesteps_cap, callback=cb, log_interval=None)
            if cb._processed_episodes not in [v["episode"] for v in cb.val_history]:
                cb._run_validation(cb._processed_episodes)

            final_sched = MaskablePPOScheduler(
                ppo.policy, topology, config, device=ppo.device
            )
            final_sched.save(
                member_dir / "final_model.pt",
                extra=dict(
                    preference=list(pref),
                    episodes=cb._processed_episodes,
                    total_steps=int(ppo.num_timesteps),
                    best_val_score=cb.best_val_score,
                ),
            )
            if not (member_dir / "best_model.pt").exists():
                final_sched.save(member_dir / "best_model.pt", extra=dict(preference=list(pref)))

            write_json(member_dir / "training_history.json", cb.history)
            status_out = dict(
                protocol=PROTOCOL,
                algo="maskable_ppo_ensemble_member",
                agent=agent_name,
                preference=list(pref),
                status="complete",
                episode=cb._processed_episodes,
                max_episodes=episodes,
                total_steps=int(ppo.num_timesteps),
                best_val_score=cb.best_val_score,
                pid=os.getpid(),
            )
            write_json(member_dir / "status.json", status_out)
            print(
                f"[{agent_name}] complete ({cb._processed_episodes} eps, "
                f"best_pref_val={cb.best_val_score:.4f}).",
                flush=True,
            )
            return status_out
        except Exception as exc:
            write_json(
                member_dir / "status.json",
                dict(
                    status="failed",
                    agent=agent_name,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    pid=os.getpid(),
                ),
            )
            raise


def run_june_and_july_eval(
    run_dir: Path,
    checkpoint_name: str = "best_model.pt",
    run_july: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    ens = MaskablePPOEnsembleScheduler.load_dir(
        run_dir, checkpoint_name=checkpoint_name, device=device
    )
    cfg = ens.config
    top = ens.topology
    bundle = load_dataset(
        ROOT,
        gpus_per_node=int(top["gpus_per_node"]),
        load_power_profiles=(cfg.get("power_mode", "paper") == "trace"),
        gpu_filter=str(cfg.get("gpu_filter", "requested_only")),
        completed_only=bool(cfg.get("completed_only", False)),
        load_pue=bool(cfg.get("use_pue", False)),
        carbon_file=cfg.get("carbon_file"),
    )

    t0 = time.perf_counter()
    june_days = list(cfg.get("val_days", OPTION_B_VAL_DAYS))
    june_res = _eval_policies_on_days(
        ens, bundle, june_days, DEFAULT_WS_CANDIDATES, verify=True
    )
    ws_only = {k: v for k, v in june_res["policies"].items() if v["mode"] == "step_gh"}
    best_ws_name = max(ws_only, key=lambda k: ws_only[k]["val_score"])
    best_ws_co2_qos945 = [k for k, v in ws_only.items() if v["mean_qos"] >= 0.945]
    best_ws_co2_name = (
        min(best_ws_co2_qos945, key=lambda k: ws_only[k]["vs_fifo_pct"])
        if best_ws_co2_qos945
        else best_ws_name
    )
    june_res["frozen_selection"] = dict(
        checkpoint=checkpoint_name,
        best_val_score_ws=best_ws_name,
        best_co2_qos945_ws=best_ws_co2_name,
    )
    write_json(run_dir / "june_ws_validation.json", june_res)

    print(f"\nJune Validation ({len(june_days)} days, {time.perf_counter() - t0:.1f}s):", flush=True)
    for name, p in june_res["policies"].items():
        print(
            f"  {name:16s}: CO2={p['vs_fifo_pct']:+6.2f}% | spCF={p['sp_cf_pct']:+5.2f}% "
            f"| tmCI={p['tm_ci_pct']:+6.2f}% | QoS={p['mean_qos']:.4f} | val={p['val_score']:.4f} "
            f"| P95={p['p95_wait_h']:.2f}h | def={p['defers']} (short={p['short_defers']})",
            flush=True,
        )
    print(
        f"  Frozen June W(s): best_val={best_ws_name} | best_co2(QoS>=0.945)={best_ws_co2_name}",
        flush=True,
    )

    out: dict[str, Any] = dict(june_validation=june_res)
    if run_july:
        t1 = time.perf_counter()
        july_specs = [
            s
            for s in DEFAULT_WS_CANDIDATES
            if s[0]
            in {
                "agent0_carbon",
                "agent1_balanced",
                "agent2_qos",
                "static_equal",
                best_ws_name,
                best_ws_co2_name,
                "ws_bal_ce_gh16",
                "ws_qos_ce_gh16",
            }
        ]
        july_res = _eval_policies_on_days(ens, bundle, JULY_28_DAYS, july_specs, verify=True)
        july_res["frozen_selection"] = june_res["frozen_selection"]
        write_json(run_dir / "july_28day_eval.json", july_res)
        out["july_test"] = july_res

        print(f"\n28-Day Unseen July Test ({time.perf_counter() - t1:.1f}s):", flush=True)
        for name, p in july_res["policies"].items():
            tag = " *FROZEN*" if name in (best_ws_name, best_ws_co2_name) else ""
            print(
                f"  {name:16s}: CO2={p['vs_fifo_pct']:+6.2f}% | spCF={p['sp_cf_pct']:+5.2f}% "
                f"| tmCI={p['tm_ci_pct']:+6.2f}% | QoS={p['mean_qos']:.4f} | MeanW={p['mean_wait_s']:5.0f}s "
                f"| P95={p['p95_wait_h']:.2f}h | def={p['defers']} (short={p['short_defers']}){tag}",
                flush=True,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a 3-agent Action-Conditioned MaskablePPO ensemble with W(s)."
    )
    parser.add_argument("--run-id", default="exp12_maskable_ppo_ensemble_48h")
    parser.add_argument(
        "--split-preset",
        default="may15_jun10",
        choices=["may_only", "option_b", "may15_jun10"],
    )
    parser.add_argument("--arch", default="action_conditioned", choices=["action_conditioned", "flat"])
    parser.add_argument("--state-mode", default="paper_ci_window_effective_wait")
    parser.add_argument("--reward-mode", default="additive_energy_weighted")
    parser.add_argument("--defer-horizons", default="3600,10800,21600,43200,86400,129600,172800")
    parser.add_argument("--max-total-defer", type=float, default=172800.0)
    parser.add_argument("--min-defer-runtime", type=float, default=3600.0)
    parser.add_argument("--min-defer-gpu-hours", type=float, default=0.0)
    parser.add_argument("--vc-backfill", action="store_true")
    parser.add_argument("--carbon-file", default=None)
    parser.add_argument("--hidden", default="64,64")
    parser.add_argument("--heads", default="64,32")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--n-steps", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--parallel", action="store_true", help="Train all 3 agents concurrently in 3 subprocesses")
    parser.add_argument("--agent-index", type=int, default=None, choices=[0, 1, 2], help="Train only one ensemble member (0=carbon, 1=balanced, 2=qos)")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run June W(s) evaluation (and --eval-july if set)")
    parser.add_argument("--eval-july", action="store_true", help="Run one-shot 28-day unseen July evaluation using June-frozen W(s)")
    parser.add_argument("--checkpoint-name", default="best_model.pt", choices=["best_model.pt", "final_model.pt"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    run_dir = ROOT / "results" / str(args.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.agent_index is not None:
        _train_single_member(int(args.agent_index), run_dir, args)
        return

    if not args.eval_only:
        t0 = time.perf_counter()
        if args.parallel:
            procs = []
            for idx in range(len(AGENT_SPECS)):
                cmd = [
                    sys.executable,
                    "-m",
                    "src.maskableppo_ensemble",
                    "--run-id",
                    str(args.run_id),
                    "--split-preset",
                    str(args.split_preset),
                    "--arch",
                    str(args.arch),
                    "--state-mode",
                    str(args.state_mode),
                    "--reward-mode",
                    str(args.reward_mode),
                    "--defer-horizons",
                    str(args.defer_horizons),
                    "--max-total-defer",
                    str(args.max_total_defer),
                    "--min-defer-runtime",
                    str(args.min_defer_runtime),
                    "--min-defer-gpu-hours",
                    str(args.min_defer_gpu_hours),
                    "--hidden",
                    str(args.hidden),
                    "--heads",
                    str(args.heads),
                    "--episodes",
                    str(args.episodes),
                    "--val-every",
                    str(args.val_every),
                    "--n-steps",
                    str(args.n_steps),
                    "--batch-size",
                    str(args.batch_size),
                    "--n-epochs",
                    str(args.n_epochs),
                    "--gamma",
                    str(args.gamma),
                    "--gae-lambda",
                    str(args.gae_lambda),
                    "--clip-range",
                    str(args.clip_range),
                    "--ent-coef",
                    str(args.ent_coef),
                    "--vf-coef",
                    str(args.vf_coef),
                    "--max-grad-norm",
                    str(args.max_grad_norm),
                    "--learning-rate",
                    str(args.learning_rate),
                    "--seed",
                    str(args.seed),
                    "--device",
                    str(args.device),
                    "--cpu-threads",
                    str(args.cpu_threads),
                    "--agent-index",
                    str(idx),
                ]
                if args.vc_backfill:
                    cmd.append("--vc-backfill")
                if args.carbon_file:
                    cmd.extend(["--carbon-file", str(args.carbon_file)])
                if args.smoke:
                    cmd.append("--smoke")
                procs.append((AGENT_SPECS[idx][0], subprocess.Popen(cmd)))

            failures = []
            for name, p in procs:
                rc = p.wait()
                if rc != 0:
                    failures.append((name, rc))
            if failures:
                raise RuntimeError(f"Ensemble training subprocesses failed: {failures}")
        else:
            for idx in range(len(AGENT_SPECS)):
                _train_single_member(idx, run_dir, args)

        write_json(
            run_dir / "ensemble_manifest.json",
            dict(
                protocol=PROTOCOL,
                algo="maskable_ppo_ensemble",
                arch=str(args.arch),
                agents=[{"name": name, "preference": list(pref)} for name, pref in AGENT_SPECS],
                episodes=4 if args.smoke else int(args.episodes),
                seed=int(args.seed),
                elapsed_seconds=time.perf_counter() - t0,
            ),
        )

    run_june_and_july_eval(
        run_dir,
        checkpoint_name=str(args.checkpoint_name),
        run_july=bool(args.eval_july),
        device=str(args.device),
    )


if __name__ == "__main__":
    main()
