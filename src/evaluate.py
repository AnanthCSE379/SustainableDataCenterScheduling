"""Ensemble action selection, evaluation helpers, Pareto sweeps, and plots."""

from __future__ import annotations

import csv
import heapq
import multiprocessing as mp
from pathlib import Path
import tempfile
import os
import numpy as np
import torch

from .data import Carbon, gpu_branch_cost, profile_cost, timestamp
from .environment import PROTOCOL, SchedulingEnv
from .model import BatchedDuelingNetwork, InferenceAgent
from .rewards import actual_running_time, qos_reward, scaled_carbon_reward, scaled_qos_reward


def combined_q(
    agents,
    weights,
    state: np.ndarray,
    mask: np.ndarray,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Combine z-scored agent Q-values using weights; masked actions get -inf."""
    w = np.asarray(weights, dtype=np.float64)
    mask_arr = np.asarray(mask, dtype=bool)
    if (
        len(agents) != len(w)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or w.sum() <= 0
        or not mask_arr.any()
    ):
        raise ValueError("invalid ensemble weights or all-False action mask")

    w_norm = w / w.sum()
    scores = np.zeros(len(mask_arr), dtype=np.float64)
    if diagnostics is not None:
        diagnostics.update(agent_q_values=[], agent_standardized_q=[])

    for weight, agent in zip(w_norm, agents):
        raw_q = np.asarray(agent.q_values(state), dtype=np.float64)
        if raw_q.shape != scores.shape or not np.isfinite(raw_q).all():
            raise ValueError("agent produced invalid Q-values")
        if hasattr(agent, "standardized_q"):
            z_q = np.asarray(agent.standardized_q(state, mask_arr), dtype=np.float64)
        else:
            # Generic fallback for simple mock agents in tests: Eq. (16) modulus scaling
            norm = float(np.linalg.norm(raw_q[mask_arr]))
            z_q = raw_q / norm if norm > 1e-8 else np.zeros_like(raw_q)
        scores += weight * z_q
        if diagnostics is not None:
            diagnostics["agent_q_values"].append(raw_q.tolist())
            diagnostics["agent_standardized_q"].append(
                [float(v) if ok else None for v, ok in zip(z_q, mask_arr)]
            )

    if diagnostics is not None:
        diagnostics["combined_scores"] = [
            float(v) if ok else None for v, ok in zip(scores, mask_arr)
        ]
    return np.where(mask_arr, scores, -np.inf)


class Ensemble:
    """Deterministic greedy ensemble policy for a fixed weight vector W."""

    def __init__(self, agents, weights):
        self.agents = list(agents)
        self.weights = tuple(float(x) for x in weights)

    def act(self, env: SchedulingEnv) -> int:
        return int(
            combined_q(
                self.agents, self.weights, env.observation(), env.mask()
            ).argmax()
        )


class Heuristic:
    """Standard scheduling baselines operating on the exact same SchedulingEnv."""

    def __init__(self, kind: str):
        if kind not in ("earliest_finish", "cleanest_idle", "lowest_carbon", "round_robin"):
            raise ValueError(f"unknown heuristic: {kind}")
        self.kind = kind

    def act(self, env: SchedulingEnv) -> int:
        legal = np.flatnonzero(env.mask()[: env.num_vcs])
        if self.kind == "lowest_carbon":
            return int(min(legal, key=lambda a: (float(env.factors[a]), int(a))))
        if self.kind == "round_robin":
            return int(legal[env.steps % len(legal)])
        if self.kind == "cleanest_idle":
            # Minimize finish time, breaking ties by lowest VC carbon factor
            return int(
                min(
                    legal,
                    key=lambda a: (
                        float(env.preview(int(a))[2].max()),
                        float(env.factors[a]),
                        int(a),
                    ),
                )
            )
        # earliest_finish: minimize max branch end time (FIFO QoS greedy, ties by VC index)
        return int(
            min(
                legal,
                key=lambda a: (float(env.preview(int(a))[2].max()), int(a)),
            )
        )


def rollout(
    env: SchedulingEnv,
    policy,
    return_schedule: bool = False,
    return_profile: bool = False,
    profile_hours: float = 36.0,
):
    """Run one complete deterministic scheduling pass and verify all assignments."""
    env.reset()
    while True:
        action = policy.act(env)
        _, _, done, truncated, _ = env.step(action)
        if truncated:
            raise RuntimeError("environment truncated unexpectedly during rollout")
        if done:
            break
    metrics = env.metrics()
    if not return_schedule and not return_profile:
        return metrics
    out = [metrics]
    if return_schedule:
        out.append(env.schedule_records())
    if return_profile:
        out.append(env.running_gpu_profile(hours=profile_hours))
    return tuple(out)


def run_queue_baseline(
    env: SchedulingEnv,
    kind: str,
    return_schedule: bool = False,
    return_profile: bool = False,
    profile_hours: float = 36.0,
    hold_threshold_gh: float = 16.0,
    hold_cap_hours: float = 48.0,
    lookahead_horizons: tuple[float, ...] = (
        3600.0,
        10800.0,
        21600.0,
        43200.0,
        86400.0,
        129600.0,
        172800.0,
    ),
    min_hold_runtime: float = 300.0,
    cleanest_vc_first: bool = True,
):
    """Run an online queue-based baseline ('sjf', 'easy_backfill', or 'carbon_easy').

    Uses the same cluster topology, warm jobs, job arrival times, runtimes, and
    carbon/QoS accounting as SchedulingEnv, then checks non-overlapping slot
    assignments with env.metrics().
    """
    if kind not in ("sjf", "easy_backfill", "carbon_easy"):
        raise ValueError(f"unknown queue baseline: {kind}")

    env.reset()
    jobs = env.jobs
    n_jobs = len(jobs)
    num_vcs = env.num_vcs
    vc_caps = [int(c) for c in env.vc_capacities]

    # Carbon-aware EASY prefers cleaner VCs first when choosing idle clusters
    if kind == "carbon_easy" and cleanest_vc_first:
        vc_order = sorted(range(num_vcs), key=lambda v: (float(env.factors[v]), v))
    else:
        vc_order = list(range(num_vcs))

    cap_s = max(0.0, float(hold_cap_hours) * 3600.0)
    cand_horizons = [0.0] + [float(h) for h in lookahead_horizons if 0.0 < float(h) <= cap_s + 1e-9]

    # Split each VC's slots into currently free slots and active warm-job completions
    free_slots: list[list[int]] = [[] for _ in range(num_vcs)]
    completions: list[tuple[float, int, tuple[int, ...]]] = []
    # Active running groups per VC: maps end_time -> count of GPUs finishing then
    vc_busy: list[dict[float, int]] = [{} for _ in range(num_vcs)]
    for vc in range(num_vcs):
        by_end: dict[float, list[int]] = {}
        for slot_idx, rel_end in enumerate(env._initial_releases[vc]):
            rel_f = float(rel_end)
            if rel_f <= env.start:
                free_slots[vc].append(slot_idx)
            else:
                by_end.setdefault(rel_f, []).append(slot_idx)
        for end_t, slots in by_end.items():
            heapq.heappush(completions, (end_t, vc, tuple(slots)))
            vc_busy[vc][end_t] = vc_busy[vc].get(end_t, 0) + len(slots)

    def _pick_idle_vc(demand: int) -> int | None:
        # First VC in vc_order that can start the job right now
        for vc in vc_order:
            if len(free_slots[vc]) >= demand:
                return vc
        return None

    def _shadow_reservation(head_gpus: int) -> tuple[int, float, int]:
        # Earliest time `t_res` and VC `vc_res` where `head_gpus` slots will be free
        best_vc = -1
        best_t = float("inf")
        best_extra = 0
        for vc in vc_order:
            if vc_caps[vc] < head_gpus:
                continue
            acc = len(free_slots[vc])
            if acc >= head_gpus:
                return vc, -1.0, acc - head_gpus
            t_res = float("inf")
            for end_t in sorted(vc_busy[vc]):
                acc += vc_busy[vc][end_t]
                if acc >= head_gpus:
                    t_res = end_t
                    break
            if t_res < best_t - 1e-9:
                best_vc = vc
                best_t = t_res
                best_extra = acc - head_gpus
        if best_vc < 0 or not np.isfinite(best_t):
            raise RuntimeError(f"could not compute shadow reservation for {head_gpus} GPUs")
        return best_vc, best_t, best_extra

    def _pick_carbon_hold(job) -> float:
        if len(cand_horizons) <= 1:
            return 0.0
        if job.runtime < min_hold_runtime:
            return 0.0
        gh = float(job.gpus) * (float(job.runtime) / 3600.0)
        if gh < hold_threshold_gh:
            return 0.0
        t0 = float(job.submit)
        rt = float(job.runtime)
        starts_arr = np.array([t0 + h for h in cand_horizons], dtype=np.float64)
        ci_hours = env.carbon.integrate_hours(
            starts_arr,
            starts_arr + rt,
            allow_wrap=env.allow_carbon_wrap,
        )
        best_idx = int(np.argmin(ci_hours))
        return cand_horizons[best_idx]

    def _start_job(job, vc: int, start_t: float) -> None:
        req, out = job.request, job.outcome
        end_t = start_t + job.runtime
        chosen = [free_slots[vc].pop() for _ in range(job.gpus)]
        heapq.heappush(completions, (end_t, vc, tuple(chosen)))
        vc_busy[vc][end_t] = vc_busy[vc].get(end_t, 0) + job.gpus

        if end_t > env.carbon.end:
            env.carbon_extrapolated = True

        env.routes[req.job_id] = vc
        env.starts[req.job_id] = start_t
        env.ends[req.job_id] = end_t
        wait_s = max(0.0, start_t - req.submit)
        env.waits[req.job_id] = wait_s

        if env.record_assignments:
            slot_nodes_vc = env.slot_nodes[vc]
            env.assignments[req.job_id] = [
                (int(slot_nodes_vc[s]), int(s % env.gpus_per_node), start_t, end_t)
                for s in chosen
            ]
            env.vc_slot_assignments[req.job_id] = [
                (vc, int(s), start_t, end_t) for s in chosen
            ]

        j_t = actual_running_time(wait_s, job.runtime)
        r_qos = qos_reward(job.runtime, j_t)
        if env.power_mode == "trace" and out.edges is not None and out.watts is not None:
            energy_kwh, base_kg = profile_cost(
                out,
                env.carbon,
                start_t,
                allow_wrap=env.allow_carbon_wrap,
                pue=env.pue,
            )
            r_ce = base_kg * 1000.0 * float(env.factors[vc])
        else:
            starts_arr = np.full(job.gpus, start_t, dtype=np.float64)
            ends_arr = np.full(job.gpus, end_t, dtype=np.float64)
            energy_kwh, base_g = gpu_branch_cost(
                starts_arr,
                ends_arr,
                env.carbon,
                env.gpu_power_watts,
                allow_wrap=env.allow_carbon_wrap,
                pue=env.pue,
            )
            r_ce = base_g * float(env.factors[vc])

        env.job_energy_kwh[req.job_id] = energy_kwh
        env.job_carbon_g[req.job_id] = r_ce
        env.job_qos[req.job_id] = r_qos
        env.job_vector_rewards.append([scaled_carbon_reward(r_ce), scaled_qos_reward(r_qos)])
        env.cohort_energy_kwh += energy_kwh
        env.cohort_carbon_g += r_ce
        env.action_counts[vc] += 1

    arr_idx = 0
    sjf_heap: list[tuple[float, float, int, object]] = []
    fifo_queue: list = []
    held_heap: list[tuple[float, float, int, object]] = []

    while arr_idx < n_jobs or sjf_heap or fifo_queue or held_heap:
        has_pending = bool(sjf_heap) if kind == "sjf" else bool(fifo_queue)
        next_arr = jobs[arr_idx].submit if arr_idx < n_jobs else float("inf")
        next_rel = held_heap[0][0] if held_heap else float("inf")
        next_comp = completions[0][0] if completions else float("inf")
        if not has_pending:
            now = min(next_arr, next_rel)
        else:
            now = min(next_arr, next_rel, next_comp)

        # Free all GPU slots whose running jobs finish by `now`
        while completions and completions[0][0] <= now:
            end_t, vc, slots = heapq.heappop(completions)
            free_slots[vc].extend(slots)
            rem = vc_busy[vc].get(end_t, 0) - len(slots)
            if rem <= 0:
                vc_busy[vc].pop(end_t, None)
            else:
                vc_busy[vc][end_t] = rem

        # Admit jobs arriving at or before `now`
        while arr_idx < n_jobs and jobs[arr_idx].submit <= now:
            j = jobs[arr_idx]
            if kind == "sjf":
                heapq.heappush(sjf_heap, (j.runtime, j.submit, j.job_id, j))
            elif kind == "carbon_easy":
                hold_s = _pick_carbon_hold(j)
                if hold_s > 0.0:
                    env.defer_counts[j.job_id] = 1
                    env.total_defer_actions += 1
                    heapq.heappush(held_heap, (j.submit + hold_s, j.submit, j.job_id, j))
                else:
                    fifo_queue.append(j)
            else:
                fifo_queue.append(j)
            arr_idx += 1

        # Release carbon-held jobs whose target clean window has arrived
        while held_heap and held_heap[0][0] <= now:
            _, _, _, j = heapq.heappop(held_heap)
            fifo_queue.append(j)

        if kind == "sjf":
            # Non-preemptive SJF: dispatch shortest waiting job while it fits
            while sjf_heap:
                _, _, _, cand = sjf_heap[0]
                vc = _pick_idle_vc(cand.gpus)
                if vc is None:
                    break
                heapq.heappop(sjf_heap)
                _start_job(cand, vc, now)
        else:
            # EASY-Backfill: FIFO head dispatch, then shadow reserve head and backfill
            while fifo_queue:
                head = fifo_queue[0]
                vc = _pick_idle_vc(head.gpus)
                if vc is None:
                    break
                fifo_queue.pop(0)
                _start_job(head, vc, now)

            if len(fifo_queue) > 1:
                head = fifo_queue[0]
                vc_res, t_res, extra_free = _shadow_reservation(head.gpus)
                remaining = [head]
                for cand in fifo_queue[1:]:
                    picked_vc = None
                    for vc in vc_order:
                        if len(free_slots[vc]) < cand.gpus:
                            continue
                        if vc != vc_res:
                            picked_vc = vc
                            break
                        if now + cand.runtime <= t_res or cand.gpus <= extra_free:
                            picked_vc = vc
                            break
                    if picked_vc is not None:
                        _start_job(cand, picked_vc, now)
                        if picked_vc == vc_res and now + cand.runtime > t_res:
                            extra_free -= cand.gpus
                    else:
                        remaining.append(cand)
                fifo_queue = remaining

    env.cursor = n_jobs
    env.steps = n_jobs
    env.time = float(
        max(
            [
                env.arrivals_end,
                *env.ends.values(),
                *[j.outcome.original_end for j in env.warm_jobs],
            ]
        )
    )
    if env.record_assignments:
        env.verify_schedule(check_fifo=False)
    metrics = env.metrics(verify=False)
    if not return_schedule and not return_profile:
        return metrics
    out = [metrics]
    if return_schedule:
        out.append(env.schedule_records())
    if return_profile:
        out.append(env.running_gpu_profile(hours=profile_hours))
    return tuple(out)


def historical_log_baseline(
    bundle: dict,
    day: str,
    topology: dict,
    gpu_power_watts: float = 600.0,
    power_mode: str = "paper",
    profile_hours: float = 36.0,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Score the original Marconi100 log timestamps on one day and return metrics + GPU profile."""
    from .data import case_jobs

    start = timestamp(day)
    jobs, warm = case_jobs(bundle, day)
    carbon = bundle["carbon"]
    factors = np.asarray(topology["carbon_multipliers"], dtype=np.float64)
    node_counts = topology["node_counts"]
    boundaries = np.cumsum(node_counts)
    labels = {
        label: idx
        for idx, label in enumerate(topology.get("node_labels", bundle["node_labels"]))
    }

    cohort_carbon_g = 0.0
    cohort_energy_kwh = 0.0
    qoses = []
    waits = []
    starts_all = []
    ends_all = []

    for job in warm:
        if job.outcome.original_start < start < job.outcome.original_end:
            for _ in range(job.gpus):
                starts_all.append(start)
                ends_all.append(job.outcome.original_end)

    pue = bundle.get("pue")
    for job in jobs:
        orig_nodes = bundle["allocations"].get(job.job_id, [])
        mapped = [labels[n] for n in orig_nodes if n in labels]
        if mapped:
            vc_ids = np.clip(
                np.searchsorted(boundaries, mapped, side="right"),
                0,
                len(factors) - 1,
            )
            factor = float(np.mean(factors[vc_ids]))
        else:
            factor = float(np.mean(factors))

        st = job.outcome.original_start
        et = job.outcome.original_end
        if power_mode == "trace" and job.outcome.edges is not None and job.outcome.watts is not None:
            ekwh, ekg = profile_cost(job.outcome, carbon, st, allow_wrap=True, pue=pue)
            eg = ekg * 1000.0 * factor
        else:
            b_st = np.full(job.gpus, st, dtype=np.float64)
            b_et = np.full(job.gpus, et, dtype=np.float64)
            ekwh, base_g = gpu_branch_cost(
                b_st, b_et, carbon, gpu_power_watts, allow_wrap=True, pue=pue
            )
            eg = base_g * factor

        cohort_energy_kwh += ekwh
        cohort_carbon_g += eg
        wait_s = max(0.0, st - job.submit)
        waits.append(wait_s)
        qoses.append(job.runtime / (wait_s + job.runtime))
        for _ in range(job.gpus):
            starts_all.append(st)
            ends_all.append(et)

    # 36-hour running GPU profile (30-min bins)
    step_s = 1800.0
    n_bins = int(round(profile_hours * 3600.0 / step_s))
    edges = start + np.arange(n_bins + 1, dtype=np.float64) * step_s
    midpoints = edges[:-1] + 0.5 * step_s
    if starts_all:
        st_arr = np.asarray(starts_all, dtype=np.float64)
        et_arr = np.asarray(ends_all, dtype=np.float64)
        times, inv = np.unique(np.r_[st_arr, et_arr], return_inverse=True)
        w = np.r_[np.ones(len(st_arr)), -np.ones(len(et_arr))]
        occ = np.cumsum(np.bincount(inv, weights=w))
        integral = np.r_[0.0, np.cumsum(occ[:-1] * np.diff(times))]
        idx = np.searchsorted(times, edges, side="right") - 1
        safe = np.maximum(idx, 0)
        vals = np.where(idx < 0, 0.0, integral[safe] + occ[safe] * (edges - times[safe]))
        running = np.maximum(0.0, np.diff(vals) / step_s)
    else:
        running = np.zeros(n_bins, dtype=np.float64)

    ci = np.array([carbon.at(t, allow_wrap=True) for t in midpoints], dtype=np.float64)
    profile = dict(
        hours=(midpoints - start) / 3600.0,
        timestamps=midpoints,
        running_gpus=running,
        carbon_intensity=ci,
    )
    metrics = dict(
        policy="historical_log",
        day=day,
        jobs=len(jobs),
        completed=len(jobs),
        unfinished=0,
        cohort_carbon_kg=float(cohort_carbon_g / 1000.0),
        cohort_energy_kwh=float(cohort_energy_kwh),
        mean_qos=float(np.mean(qoses)) if qoses else 1.0,
        mean_wait_seconds=float(np.mean(waits)) if waits else 0.0,
        p95_wait_seconds=float(np.quantile(waits, 0.95)) if waits else 0.0,
    )
    return metrics, profile


def weight_grid(resolution: float = 0.1) -> list[tuple[float, float, float]]:
    """Return 3-agent weight tuples (w0, w1, w2) on the simplex summing to 1."""
    denom = round(1.0 / resolution)
    if denom < 1 or not np.isclose(denom * resolution, 1.0):
        raise ValueError("resolution must evenly divide 1.0")
    return [
        (a / denom, b / denom, (denom - a - b) / denom)
        for a in range(denom + 1)
        for b in range(denom - a + 1)
    ]


def pareto_front(
    rows: list[dict],
    carbon_key: str = "cohort_carbon_kg",
    qos_key: str = "mean_qos",
) -> list[dict]:
    """Keep non-dominated schedules: lower carbon AND higher QoS are better.

    Deduplicates identical (carbon, qos) points and sorts by carbon descending
    (left-to-right matches Fig. 6's inverted x-axis).
    """
    unique: list[dict] = []
    seen: set[tuple[float, float]] = set()
    for row in rows:
        key = (round(float(row[carbon_key]), 9), round(float(row[qos_key]), 9))
        if key not in seen:
            seen.add(key)
            unique.append(row)

    front = [
        cand
        for cand in unique
        if not any(
            comp[carbon_key] <= cand[carbon_key] + 1e-12
            and comp[qos_key] >= cand[qos_key] - 1e-12
            and (
                comp[carbon_key] < cand[carbon_key] - 1e-12
                or comp[qos_key] > cand[qos_key] + 1e-12
            )
            for comp in unique
        )
    ]
    front.sort(key=lambda r: (-float(r[carbon_key]), -float(r[qos_key])))
    return front


class EDRLScheduler:
    """Inference wrapper for a trained 3-agent D3QN ensemble."""

    def __init__(
        self,
        agents: list[InferenceAgent],
        topology: dict,
        metadata: dict | None = None,
        device: str | torch.device = "cpu",
    ):
        self.agents = agents
        self.topology = topology
        self.metadata = metadata or {}
        self.device = torch.device(device)
        self._batched_net = self._build_batched_net()

    def _build_batched_net(self) -> torch.nn.Module | None:
        if not self.agents or not all(isinstance(a, InferenceAgent) for a in self.agents):
            return None
        a0 = self.agents[0]
        cfg0 = a0.config
        arch = str(cfg0.get("arch", "flat"))
        layer_norm = bool(cfg0.get("layer_norm", False))
        if arch == "action_conditioned":
            from .action_conditioned import BatchedActionConditionedDuelingNetwork

            vc_caps = cfg0.get("vc_capacities")
            net = BatchedActionConditionedDuelingNetwork.from_single_state_dicts(
                [a.model.state_dict() for a in self.agents],
                state_dim=a0.state_dim,
                action_dim=a0.action_dim,
                vc_factors=tuple(cfg0["vc_factors"]),
                defer_horizons=tuple(cfg0.get("defer_horizons") or ()),
                vc_capacities=tuple(vc_caps) if vc_caps is not None else None,
                hidden=tuple(cfg0["hidden"]),
                heads=tuple(cfg0["heads"]),
                layer_norm=layer_norm,
            ).to(self.device)
        else:
            input_scale = cfg0.get("input_scale")
            net = BatchedDuelingNetwork.from_single_state_dicts(
                [a.model.state_dict() for a in self.agents],
                state_dim=a0.state_dim,
                action_dim=a0.action_dim,
                hidden=tuple(cfg0["hidden"]),
                heads=tuple(cfg0["heads"]),
                input_scale=tuple(input_scale) if input_scale is not None else None,
                layer_norm=layer_norm,
            ).to(self.device)
        net.eval()
        net.requires_grad_(False)
        return net

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "EDRLScheduler":
        """Load a trained EDRL checkpoint or exported inference model."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("protocol") != PROTOCOL:
            raise ValueError(
                f"unsupported model protocol {payload.get('protocol')!r}; expected {PROTOCOL!r}"
            )
        if "agents" in payload:
            agents = [InferenceAgent(p, device=device) for p in payload["agents"]]
        elif "ensemble" in payload and payload["ensemble"].get("batched"):
            # Allow loading directly from a BatchedD3QNEnsemble training checkpoint
            from .model import BatchedD3QNEnsemble

            ens = BatchedD3QNEnsemble.from_checkpoint(payload["ensemble"], device="cpu")
            agents = [InferenceAgent(p, device=device) for p in ens.inference_payloads()]
        else:
            raise ValueError("saved model contains neither inference agents nor ensemble checkpoint")
        topology = payload.get("topology") or payload.get("context", {}).get("topology")
        if topology is None:
            raise ValueError("saved model is missing topology metadata")
        meta = {
            k: v
            for k, v in payload.items()
            if k not in ("agents", "ensemble", "topology", "replay")
        }
        return cls(agents, topology, meta, device=device)

    def select_action(self, state: np.ndarray, mask: np.ndarray, weights=(1 / 3, 1 / 3, 1 / 3)) -> int:
        """Select the optimal legal VC for one arriving job state."""
        return int(combined_q(self.agents, weights, state, mask).argmax())

    def schedule_day(
        self,
        env: SchedulingEnv,
        weights=(1 / 3, 1 / 3, 1 / 3),
        profile_hours: float = 36.0,
    ) -> dict:
        """Schedule an entire day deterministically and return verified results."""
        policy = Ensemble(self.agents, weights)
        metrics, records, profile = rollout(
            env,
            policy,
            return_schedule=True,
            return_profile=True,
            profile_hours=profile_hours,
        )
        return dict(
            weights=list(weights),
            metrics=metrics,
            schedule=records,
            profile=profile,
        )

    @torch.no_grad()
    def _run_batched_policies(
        self,
        env_factory,
        policy_specs: list[tuple[str, tuple[float, ...]]],
    ) -> list[dict]:
        """Run K fixed-weight policies in lockstep with one (N, K, state_dim) pass per job."""
        n_agents = len(self.agents)
        k_policies = len(policy_specs)
        w_mat = np.asarray([w for _, w in policy_specs], dtype=np.float64)
        w_mat = w_mat / w_mat.sum(axis=1, keepdims=True)  # (K, N)

        base_env = env_factory()
        if hasattr(base_env, "clone_empty"):
            envs = [base_env] + [base_env.clone_empty() for _ in range(k_policies - 1)]
        else:
            envs = [base_env] + [env_factory() for _ in range(k_policies - 1)]

        n_jobs = len(envs[0].jobs)
        state_dim = envs[0].state_dim

        use_running = np.array(
            [a.q_stats.count >= 2 and a.q_stats.std > 1e-8 for a in self.agents],
            dtype=bool,
        )
        q_means = np.array([a.q_stats.mean for a in self.agents], dtype=np.float64)
        q_stds = np.array([max(a.q_stats.std, 1e-6) for a in self.agents], dtype=np.float64)

        obs_buf = np.empty((k_policies, state_dim), dtype=np.float32)
        for _ in range(n_jobs):
            mask = envs[0].mask()
            for k, env in enumerate(envs):
                obs_buf[k] = env.observation()

            x = torch.from_numpy(obs_buf).to(self.device)
            x_exp = x.unsqueeze(0).expand(n_agents, k_policies, state_dim)
            raw_q = self._batched_net(x_exp).cpu().numpy().astype(np.float64)

            z_q = np.empty_like(raw_q)
            for n in range(n_agents):
                if use_running[n]:
                    z_q[n] = (raw_q[n] - q_means[n]) / q_stds[n]
                else:
                    norms = np.linalg.norm(raw_q[n][:, mask], axis=1, keepdims=True)
                    z_q[n] = np.where(norms > 1e-8, raw_q[n] / np.maximum(norms, 1e-8), 0.0)

            scores = np.einsum("kn,nkj->kj", w_mat, z_q)
            scores[:, ~mask] = -np.inf
            actions = scores.argmax(axis=1)
            for k, env in enumerate(envs):
                env.step(int(actions[k]))

        return [
            dict(policy=label, ensemble_weights=list(w), **env.metrics())
            for (label, w), env in zip(policy_specs, envs)
        ]

    @torch.no_grad()
    def evaluate_pareto(
        self,
        env_factory,
        resolution: float = 0.1,
    ) -> dict:
        """Evaluate all ensemble weights on the simplex using batched inference."""
        grid = weight_grid(resolution)
        n_agents = len(self.agents)
        policy_specs: list[tuple[str, tuple[float, ...]]] = [
            (f"agent{i}", tuple(1.0 if j == i else 0.0 for j in range(n_agents)))
            for i in range(n_agents)
        ] + [("ensemble", tuple(w)) for w in grid]

        if self._batched_net is None:
            all_rows = []
            for label, w in policy_specs:
                m = rollout(env_factory(), Ensemble(self.agents, w))
                all_rows.append(dict(policy=label, ensemble_weights=list(w), **m))
        else:
            all_rows = self._run_batched_policies(env_factory, policy_specs)

        front = pareto_front(all_rows)
        qos_choice = max(front, key=lambda r: (r["mean_qos"], -r["cohort_carbon_kg"]))
        carbon_choice = min(front, key=lambda r: (r["cohort_carbon_kg"], -r["mean_qos"]))
        return dict(
            all_solutions=all_rows,
            pareto_front=front,
            qos_focused=qos_choice,
            carbon_focused=carbon_choice,
        )


def export_schedule_csv(records: list[dict], path: str | Path) -> None:
    """Write concrete per-job scheduling table to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _pool_day_metrics(day_rows: list[dict]) -> dict:
    total_jobs = sum(int(r["jobs"]) for r in day_rows)
    total_ce = float(sum(float(r["cohort_carbon_kg"]) for r in day_rows))
    mean_qos = (
        float(sum(float(r["mean_qos"]) * int(r["jobs"]) for r in day_rows) / total_jobs)
        if total_jobs
        else 1.0
    )
    mean_wait = (
        float(
            sum(float(r["mean_wait_seconds"]) * int(r["jobs"]) for r in day_rows)
            / total_jobs
        )
        if total_jobs
        else 0.0
    )
    return dict(
        days=len(day_rows),
        jobs=total_jobs,
        cohort_carbon_kg=total_ce,
        mean_qos=mean_qos,
        mean_wait_seconds=mean_wait,
    )


def _agent_to_cpu_payload(agent) -> dict:
    """Serialize an InferenceAgent / D3QN to a lightweight CPU dict for worker processes."""
    return dict(
        state_dim=agent.state_dim,
        action_dim=agent.action_dim,
        preference=list(agent.preference),
        config=dict(agent.config) if isinstance(agent.config, dict) else dict(vars(agent.config)),
        online={k: v.detach().cpu() for k, v in agent.model.state_dict().items()},
        q_stats=agent.q_stats.state_dict(),
    )


def _pareto_day_worker(task):
    """Run one validation day's Pareto sweep in an isolated CPU worker process."""
    (
        day,
        jobs,
        warm,
        wb,
        start_ts,
        c_times,
        c_vals,
        topology,
        env_kwargs,
        agent_payloads,
        resolution,
    ) = task
    torch.set_num_threads(1)
    carbon = Carbon(c_times, c_vals)
    agents = [InferenceAgent(p, device="cpu") for p in agent_payloads]
    sched = EDRLScheduler(agents, topology, {}, device="cpu")
    cap = sum(topology["node_counts"])

    def _make():
        return SchedulingEnv(
            jobs=jobs,
            carbon=carbon,
            capacity=cap,
            start=start_ts,
            arrivals_end=start_ts + 86400.0,
            topology=topology,
            warm_jobs=warm,
            warm_bindings=wb,
            **env_kwargs,
        )

    return day, sched.evaluate_pareto(_make, resolution=resolution)


def evaluate_split(
    scheduler: EDRLScheduler,
    bundle: dict,
    days: list[str],
    topology: dict,
    config: dict,
    *,
    frozen_weights: dict[str, list[float]] | None = None,
    resolution: float = 0.1,
) -> dict:
    """Evaluate baselines and EDRL across a multi-day split.

    If frozen_weights is None (validation), sweeps the weight grid and picks
    operating points to freeze. If frozen_weights is given (test), evaluates
    only those weight vectors with no selection on the split.
    """
    from .data import case_jobs

    gpu_power_watts = float(config.get("gpu_power_watts", 600.0))
    power_mode = str(config.get("power_mode", "paper"))
    state_mode = str(config.get("state_mode", "paper"))
    reward_mode = str(config.get("reward_mode", "paper"))
    defer_horizons = tuple(float(h) for h in config.get("defer_horizons", ()))
    max_total_defer = float(config.get("max_total_defer", 21600.0))
    min_defer_runtime = float(config.get("min_defer_runtime", 3600.0))
    pue = bundle.get("pue") if config.get("use_pue", False) else None
    capacity = sum(topology["node_counts"])

    env_factories = {}
    day_slices = {}
    for day in days:
        jobs, warm = case_jobs(bundle, day)
        if not jobs:
            raise ValueError(f"no arriving jobs found on split day {day}")
        start = timestamp(day)
        wb = {j.job_id: bundle["allocations"][j.job_id] for j in warm}
        day_slices[day] = (jobs, warm, wb, start)

        def _make(j=jobs, w=warm, s=start, bnd=wb):
            return SchedulingEnv(
                jobs=j,
                carbon=bundle["carbon"],
                capacity=capacity,
                start=s,
                arrivals_end=s + 86400.0,
                topology=topology,
                warm_jobs=w,
                warm_bindings=bnd,
                gpu_power_watts=gpu_power_watts,
                power_mode=power_mode,
                state_mode=state_mode,
                reward_mode=reward_mode,
                defer_horizons=defer_horizons,
                max_total_defer=max_total_defer,
                min_defer_runtime=min_defer_runtime,
                pue=pue,
            )

        env_factories[day] = _make

    # 1. Baselines across every day in the split (reuse 1 env per day across heuristics)
    baseline_names = (
        "historical_log",
        "earliest_finish",
        "cleanest_idle",
        "round_robin",
        "lowest_carbon",
    )
    per_day_baselines: dict[str, dict[str, dict]] = {d: {} for d in days}
    for day in days:
        hist_m, _ = historical_log_baseline(
            bundle, day, topology, gpu_power_watts=gpu_power_watts, power_mode=power_mode
        )
        per_day_baselines[day]["historical_log"] = hist_m
        base_env = env_factories[day]()
        for kind in ("earliest_finish", "cleanest_idle", "round_robin", "lowest_carbon"):
            per_day_baselines[day][kind] = rollout(base_env, Heuristic(kind))

    pooled_baselines = {
        name: _pool_day_metrics([per_day_baselines[d][name] for d in days])
        for name in baseline_names
    }

    # 2. EDRL evaluation (frozen-weight test vs validation Pareto selection)
    if frozen_weights is not None:
        per_day_edrl: dict[str, dict[str, dict]] = {d: {} for d in days}
        if scheduler._batched_net is not None and len(frozen_weights) > 1:
            specs = [(label, tuple(w)) for label, w in frozen_weights.items()]
            for day in days:
                rows = scheduler._run_batched_policies(env_factories[day], specs)
                for row in rows:
                    label = row["policy"]
                    per_day_edrl[day][label] = row
        else:
            for label, w in frozen_weights.items():
                policy = Ensemble(scheduler.agents, w)
                for day in days:
                    per_day_edrl[day][label] = dict(
                        ensemble_weights=list(w), **rollout(env_factories[day](), policy)
                    )
        pooled_edrl = {
            label: dict(
                ensemble_weights=list(w),
                **_pool_day_metrics([per_day_edrl[d][label] for d in days]),
            )
            for label, w in frozen_weights.items()
        }
        return dict(
            mode="frozen_test",
            days=list(days),
            pooled_baselines=pooled_baselines,
            pooled_edrl=pooled_edrl,
            per_day_baselines=per_day_baselines,
            per_day_edrl=per_day_edrl,
        )

    # Validation mode: sweep simplex across all validation days & pool
    total_split_jobs = sum(len(day_slices[d][0]) for d in days)
    can_parallel = (
        len(days) > 1
        and scheduler.device.type == "cpu"
        and scheduler._batched_net is not None
        and pue is None
        and total_split_jobs >= 500
    )
    if can_parallel:
        n_workers = min(len(days), os.cpu_count() or 4, 8)
        agent_payloads = [_agent_to_cpu_payload(a) for a in scheduler.agents]
        env_kwargs = dict(
            gpu_power_watts=gpu_power_watts,
            power_mode=power_mode,
            state_mode=state_mode,
            reward_mode=reward_mode,
            defer_horizons=defer_horizons,
            max_total_defer=max_total_defer,
            min_defer_runtime=min_defer_runtime,
        )
        c_times = bundle["carbon"].times
        c_vals = bundle["carbon"].values
        tasks = [
            (
                d,
                day_slices[d][0],
                day_slices[d][1],
                day_slices[d][2],
                day_slices[d][3],
                c_times,
                c_vals,
                topology,
                env_kwargs,
                agent_payloads,
                resolution,
            )
            for d in days
        ]
        ctx = mp.get_context("spawn")
        per_day_pareto = {}
        with ctx.Pool(processes=n_workers) as pool:
            for d, res in pool.imap_unordered(_pareto_day_worker, tasks):
                per_day_pareto[d] = res
    else:
        per_day_pareto = {
            day: scheduler.evaluate_pareto(env_factories[day], resolution=resolution)
            for day in days
        }
    n_sol = len(per_day_pareto[days[0]]["all_solutions"])
    pooled_all = []
    for idx in range(n_sol):
        sample = per_day_pareto[days[0]]["all_solutions"][idx]
        pooled = _pool_day_metrics(
            [per_day_pareto[d]["all_solutions"][idx] for d in days]
        )
        pooled_all.append(
            dict(
                policy=sample["policy"],
                ensemble_weights=list(sample["ensemble_weights"]),
                **pooled,
            )
        )
    pooled_front = pareto_front(pooled_all)
    selection = select_operating_points(pooled_front)
    selected_weights = {
        name: list(row["ensemble_weights"]) for name, row in selection.items()
    }
    selected_weights["edrl_equal"] = [1.0 / len(scheduler.agents)] * len(scheduler.agents)
    return dict(
        mode="validation_selection",
        days=list(days),
        pooled_baselines=pooled_baselines,
        pooled_pareto_front=pooled_front,
        selected_weights=selected_weights,
        selected_summary=selection,
        per_day_baselines=per_day_baselines,
    )


def select_operating_points(
    front: list[dict],
    balanced_qos_fraction: float = 0.98,
    carbon_qos_fraction: float = 0.90,
) -> dict[str, dict]:
    """Pick named operating points from a (pooled) Pareto front with QoS floors.

    Taking the raw minimum-carbon point is a trap: the extreme end of the front is
    a collapsed schedule (QoS near zero, like Lowest-Carbon). Instead:
      - qos_focused:    highest QoS (ties -> lower carbon)
      - balanced:       lowest carbon with QoS >= 98% of the best front QoS
      - carbon_focused: lowest carbon with QoS >= 90% of the best front QoS
      - min_carbon_any_qos: unconstrained minimum, reported for transparency only
    """
    if not front:
        raise ValueError("empty Pareto front")
    qos_choice = max(front, key=lambda r: (r["mean_qos"], -r["cohort_carbon_kg"]))
    best_qos = float(qos_choice["mean_qos"])

    def _lowest_carbon_with_floor(fraction: float) -> dict:
        floor = fraction * best_qos
        feasible = [r for r in front if r["mean_qos"] >= floor - 1e-12]
        return min(feasible, key=lambda r: (r["cohort_carbon_kg"], -r["mean_qos"]))

    return {
        "edrl_qos_focused": qos_choice,
        "edrl_balanced": _lowest_carbon_with_floor(balanced_qos_fraction),
        "edrl_carbon_focused": _lowest_carbon_with_floor(carbon_qos_fraction),
        "edrl_min_carbon_any_qos": min(
            front, key=lambda r: (r["cohort_carbon_kg"], -r["mean_qos"])
        ),
    }


def _setup_matplotlib():
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "edrl-matplotlib")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_convergence(history: list[dict], output_path: str | Path, title: str = "EDRL Training Convergence") -> None:
    """Generate Fig. 4 style convergence curves (Carbon Emission & QoS vs Iteration)."""
    if not history:
        return
    plt = _setup_matplotlib()
    iters = np.array([h["iteration"] for h in history], dtype=np.float64)
    use_ratio = len({h.get("day") for h in history}) > 1 and all(
        "carbon_ratio_vs_ef" in h for h in history
    )
    if use_ratio:
        # Normalize multi-day carbon against the same-day Earliest-Finish baseline
        ce_vals = np.array([h["carbon_ratio_vs_ef"] for h in history], dtype=np.float64)
        ce_label = "Carbon / Earliest-Finish carbon (same day)  [lower is better]"
    else:
        ce_vals = np.array([h["cohort_carbon_kg"] for h in history], dtype=np.float64)
        ce_label = "Cohort Carbon Emission (kgCO2)"
    qos_vals = np.array([h["mean_qos"] for h in history], dtype=np.float64)

    win = max(1, min(20, len(history) // 10))
    if win > 1:
        pad_left = win // 2
        pad_right = win - 1 - pad_left
        kernel = np.ones(win, dtype=np.float64) / win
        ce_smooth = np.convolve(np.pad(ce_vals, (pad_left, pad_right), mode="edge"), kernel, mode="valid")
        qos_smooth = np.convolve(np.pad(qos_vals, (pad_left, pad_right), mode="edge"), kernel, mode="valid")
    else:
        ce_smooth, qos_smooth = ce_vals, qos_vals

    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    axes[0].plot(iters, ce_vals, alpha=0.45, linewidth=1.0, label="Raw Data")
    axes[0].plot(iters, ce_smooth, linewidth=1.8, label="Smoothed Data")
    axes[0].set_ylabel(ce_label)
    axes[0].set_title(f"{title} - Carbon Emission")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(iters, qos_vals, alpha=0.45, linewidth=1.0, label="Raw Data")
    axes[1].plot(iters, qos_smooth, linewidth=1.8, label="Smoothed Data")
    axes[1].set_xlabel("Iteration number")
    axes[1].set_ylabel("Average QoS")
    axes[1].set_title(f"{title} - QoS")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_schedule_comparison(
    base_profile: dict,
    qos_profile: dict,
    carbon_profile: dict,
    output_path: str | Path,
    day_label: str = "",
) -> None:
    """Generate Fig. 5 style 2x2 schedule comparison (QoS-focused vs Carbon-focused)."""
    plt = _setup_matplotlib()
    hours = base_profile["hours"]
    base_gpus = base_profile["running_gpus"]
    ci = base_profile["carbon_intensity"]
    ci_factor = ci / max(float(np.mean(ci)), 1e-8)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex="col")
    pairs = [
        (0, "QoS as main objective", qos_profile),
        (1, "Carbon emission as main objective", carbon_profile),
    ]
    for col, heading, prof in pairs:
        rl_gpus = prof["running_gpus"]
        diff = rl_gpus - base_gpus

        ax_top = axes[0, col]
        ax_top.plot(hours, base_gpus, label="Base (Historical/FIFO)", linewidth=1.5)
        ax_top.plot(hours, rl_gpus, label="EDRL method", linewidth=1.5)
        ax_top.set_title(f"{heading}" + (f" ({day_label})" if day_label else ""))
        ax_top.set_ylabel("Number of running GPUs")
        ax_top.legend()
        ax_top.grid(alpha=0.25)

        ax_bot = axes[1, col]
        width = float(hours[1] - hours[0]) * 0.85 if len(hours) > 1 else 0.4
        ax_bot.bar(hours, diff, width=width, color="#4CA3A3", alpha=0.65, label="GPU diff (EDRL - Base)")
        ax_bot.axhline(0.0, color="black", linewidth=0.7)
        ax_bot.set_xlabel("Time (hours from day start)")
        ax_bot.set_ylabel("Running GPU difference", color="#2B7A78")
        ax_bot.grid(alpha=0.2)

        ax_ci = ax_bot.twinx()
        ax_ci.plot(hours, ci_factor, color="#6B8E23", linewidth=1.6, label="Scaled Carbon Intensity")
        ax_ci.set_ylabel("Carbon Intensity factor", color="#6B8E23")

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_pareto_evolution(
    frontiers_by_label: dict[str, list[dict]],
    output_path: str | Path,
    baselines: dict[str, tuple[float, float]] | None = None,
    title: str = "Data Center Scheduling Pareto Front",
) -> None:
    """Generate Fig. 6 style Pareto front plot (inverted carbon x-axis, QoS y-axis)."""
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    for label, front in frontiers_by_label.items():
        if not front:
            continue
        xs = [float(r["cohort_carbon_kg"]) for r in front]
        ys = [float(r["mean_qos"]) for r in front]
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.6, label=label)

    if baselines:
        for b_label, (b_ce, b_qos) in baselines.items():
            ax.scatter([b_ce], [b_qos], marker="X", s=80, zorder=5, label=b_label)

    # Match Paper Fig. 6: lower carbon (better) is to the RIGHT
    ax.invert_xaxis()
    ax.set_xlabel("Total Carbon Emission (kgCO2)  [Lower is better ->]")
    ax.set_ylabel("Average QoS  [Higher is better]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
