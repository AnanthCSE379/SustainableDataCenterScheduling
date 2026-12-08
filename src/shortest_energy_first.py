"""Shortest Energy First (SEF) and Energy-Aware EASY-Backfill schedulers.

Implements non-preemptive online queue schedulers that prioritize jobs by lowest
estimated energy consumption E_j (identical to Smallest Area First under constant
per-GPU power, or exact/profile energy under trace power mode), running directly
on SchedulingEnv with exact non-overlap and carbon verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq

import numpy as np

from .data import Job, gpu_branch_cost, profile_cost
from .environment import SchedulingEnv
from .rewards import actual_running_time, qos_reward, scaled_carbon_reward, scaled_qos_reward


@dataclass(frozen=True)
class SEFConfig:
    """Configuration for Shortest Energy First scheduling variants."""

    name: str
    mode: str = "sef"  # sef (pure heap), easy_sef (SEF + EASY backfill), carbon_easy_sef
    cleanest_vc_first: bool = False
    hold_threshold_gh: float = 16.0  # used only when mode == "carbon_easy_sef"
    hold_cap_hours: float = 48.0  # used only when mode == "carbon_easy_sef"
    lookahead_horizons: tuple[float, ...] = (
        3600.0,
        10800.0,
        21600.0,
        43200.0,
        86400.0,
        129600.0,
        172800.0,
    )
    min_hold_runtime: float = 300.0
    aging_weight: float = 0.0  # >0 enables stretch-style aging to curb big-job starvation


def job_energy_kwh(job: Job, gpu_power_watts: float = 600.0, power_mode: str = "paper") -> float:
    """Estimate job energy consumption in kWh used as the SEF priority key."""
    out = job.outcome
    if power_mode == "trace" and out.edges is not None and out.watts is not None:
        dt = np.diff(out.edges)
        return float(np.dot(out.watts.astype(np.float64), dt) / 3.6e6)
    return float(job.gpus) * (float(job.runtime) / 3600.0) * (float(gpu_power_watts) / 1000.0)


def run_sef_scheduler(
    env: SchedulingEnv,
    cfg: SEFConfig,
    verify: bool = True,
) -> dict:
    """Run Shortest Energy First (pure, EASY-backfilled, or carbon-aware) on SchedulingEnv.

    Populates SchedulingEnv assignments, routes, waits, QoS, and carbon metrics in
    place so env.metrics(verify=verify) validates non-overlap, capacity, and carbon.
    """
    if cfg.mode not in ("sef", "easy_sef", "carbon_easy_sef"):
        raise ValueError(f"unknown SEF mode: {cfg.mode!r}")

    env.reset()
    jobs = env.jobs
    n_jobs = len(jobs)
    num_vcs = env.num_vcs
    vc_caps = [int(c) for c in env.vc_capacities]

    if cfg.cleanest_vc_first:
        vc_order = sorted(range(num_vcs), key=lambda v: (float(env.factors[v]), v))
    else:
        vc_order = list(range(num_vcs))

    cap_s = max(0.0, float(cfg.hold_cap_hours) * 3600.0)
    cand_horizons = [0.0] + [
        float(h) for h in cfg.lookahead_horizons if 0.0 < float(h) <= cap_s + 1e-9
    ]

    # Precompute static energy key per job
    energy_by_id = {
        j.job_id: job_energy_kwh(j, env.gpu_power_watts, env.power_mode) for j in jobs
    }

    # Initialize per-VC free GPU slots and active warm-job completions
    free_slots: list[list[int]] = [[] for _ in range(num_vcs)]
    completions: list[tuple[float, int, tuple[int, ...]]] = []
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
        for vc in vc_order:
            if len(free_slots[vc]) >= demand:
                return vc
        return None

    def _shadow_reservation(head_gpus: int) -> tuple[int, float, int]:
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

    def _pick_carbon_hold(job: Job) -> float:
        if len(cand_horizons) <= 1 or job.runtime < cfg.min_hold_runtime:
            return 0.0
        gh = float(job.gpus) * (float(job.runtime) / 3600.0)
        if gh < cfg.hold_threshold_gh:
            return 0.0
        t0 = float(job.submit)
        rt = float(job.runtime)
        starts_arr = np.array([t0 + h for h in cand_horizons], dtype=np.float64)
        ci_hours = env.carbon.integrate_hours(
            starts_arr, starts_arr + rt, allow_wrap=env.allow_carbon_wrap
        )
        return cand_horizons[int(np.argmin(ci_hours))]

    def _start_job(job: Job, vc: int, start_t: float) -> None:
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

    def _sef_sort_key(job: Job, now_t: float) -> tuple[float, float, int]:
        e_kwh = energy_by_id[job.job_id]
        if cfg.aging_weight > 0.0:
            wait_h = max(0.0, now_t - job.submit) / 3600.0
            # Lower score = higher priority; aging steadily lowers effective energy score
            score = e_kwh / (1.0 + cfg.aging_weight * wait_h)
            return (score, job.submit, job.job_id)
        return (e_kwh, job.submit, job.job_id)

    arr_idx = 0
    sef_heap: list[tuple[float, float, int, Job]] = []
    waiting_queue: list[Job] = []
    held_heap: list[tuple[float, float, int, Job]] = []

    while arr_idx < n_jobs or sef_heap or waiting_queue or held_heap:
        has_pending = bool(sef_heap) if (cfg.mode == "sef" and cfg.aging_weight == 0.0) else bool(waiting_queue)
        next_arr = jobs[arr_idx].submit if arr_idx < n_jobs else float("inf")
        next_rel = held_heap[0][0] if held_heap else float("inf")
        next_comp = completions[0][0] if completions else float("inf")
        now = min(next_arr, next_rel) if not has_pending else min(next_arr, next_rel, next_comp)

        # Free GPU slots from jobs completing by `now`
        while completions and completions[0][0] <= now:
            end_t, vc, slots = heapq.heappop(completions)
            free_slots[vc].extend(slots)
            rem = vc_busy[vc].get(end_t, 0) - len(slots)
            if rem <= 0:
                vc_busy[vc].pop(end_t, None)
            else:
                vc_busy[vc][end_t] = rem

        # Admit newly arriving jobs
        while arr_idx < n_jobs and jobs[arr_idx].submit <= now:
            j = jobs[arr_idx]
            if cfg.mode == "sef" and cfg.aging_weight == 0.0:
                heapq.heappush(sef_heap, (energy_by_id[j.job_id], j.submit, j.job_id, j))
            elif cfg.mode == "carbon_easy_sef":
                hold_s = _pick_carbon_hold(j)
                if hold_s > 0.0:
                    env.defer_counts[j.job_id] = 1
                    env.total_defer_actions += 1
                    heapq.heappush(held_heap, (j.submit + hold_s, j.submit, j.job_id, j))
                else:
                    waiting_queue.append(j)
            else:
                waiting_queue.append(j)
            arr_idx += 1

        # Release carbon-held jobs whose clean window has arrived
        while held_heap and held_heap[0][0] <= now:
            _, _, _, j = heapq.heappop(held_heap)
            waiting_queue.append(j)

        if cfg.mode == "sef" and cfg.aging_weight == 0.0:
            while sef_heap:
                _, _, _, cand = sef_heap[0]
                vc = _pick_idle_vc(cand.gpus)
                if vc is None:
                    break
                heapq.heappop(sef_heap)
                _start_job(cand, vc, now)
        elif cfg.mode == "sef":
            waiting_queue.sort(key=lambda j: _sef_sort_key(j, now))
            while waiting_queue:
                cand = waiting_queue[0]
                vc = _pick_idle_vc(cand.gpus)
                if vc is None:
                    break
                waiting_queue.pop(0)
                _start_job(cand, vc, now)
        else:
            # EASY-Backfill with SEF / SAF queue ordering (skip sort if cluster has no free slots)
            if not waiting_queue or max(len(s) for s in free_slots) == 0:
                continue
            if len(waiting_queue) > 1:
                waiting_queue.sort(key=lambda j: _sef_sort_key(j, now))

            while waiting_queue:
                head = waiting_queue[0]
                vc = _pick_idle_vc(head.gpus)
                if vc is None:
                    break
                waiting_queue.pop(0)
                _start_job(head, vc, now)

            if len(waiting_queue) > 1 and max(len(s) for s in free_slots) > 0:
                head = waiting_queue[0]
                vc_res, t_res, extra_free = _shadow_reservation(head.gpus)
                remaining = [head]
                for idx_c in range(1, len(waiting_queue)):
                    if max(len(s) for s in free_slots) == 0:
                        remaining.extend(waiting_queue[idx_c:])
                        break
                    cand = waiting_queue[idx_c]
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
                waiting_queue = remaining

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
    if verify and env.record_assignments:
        env.verify_schedule(check_fifo=False)
    return env.metrics(verify=False)
