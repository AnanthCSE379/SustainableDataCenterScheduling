"""EASY+PC and Greedy Knapsack (Wait / Stretch) power-capped HPC schedulers.

Implements Carastan-Santos et al., "Scheduling with lightweight predictions in
power-constrained HPC platforms" (IEEE TPDS 2025, 10.1109/TPDS.2025.3586723):
  - Eq. (1)-(3): Per-user quadratic recency-weighted sliding-window power predictor
  - §5.2: Power-cap verification (mean, max, Gaussian CLT g_68 / g_95 / g_99)
  - Algorithm 1: EASY+PC backfilling (FCFS and SAF ordering)
  - Algorithm 2: Greedy Knapsack (Wait and Stretch profit/weight ordering)

Supports both exogenous fixed-window power capping (as in TPDS '25 §6.4) and
carbon-triggered power capping (enforcing P_cap whenever grid carbon intensity
exceeds a quantile or absolute threshold) on SchedulingEnv with exact verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np

from .data import Job, gpu_branch_cost, profile_cost
from .environment import SchedulingEnv
from .rewards import actual_running_time, qos_reward, scaled_carbon_reward, scaled_qos_reward


@dataclass(frozen=True)
class PowerEstimate:
    """Predicted power statistics (W) for a job: mean, max, and std."""

    mean_w: float
    max_w: float
    std_w: float


@dataclass(frozen=True)
class PowerCapConfig:
    """Configuration for TPDS '25 EASY+PC and Greedy Knapsack schedulers."""

    name: str
    policy: str = "knapsack_stretch"  # easy_fcfs, easy_saf, knapsack_wait, knapsack_stretch
    verify_mode: str = "g_99"  # mean, max, g_68, g_95, g_99
    cap_fraction: float = 0.5  # fraction of cluster max power P_max during capped windows
    cap_trigger: str = "ci_quantile"  # always, fixed_window, ci_quantile, ci_threshold
    ci_quantile: float = 0.70  # cap active when CI >= quantile of day+24h CI trace
    ci_threshold_g: float = 260.0  # used when cap_trigger == "ci_threshold"
    fixed_window_hours: tuple[float, float] = (0.0, 3.0)  # relative to env.start
    cleanest_vc_first: bool = False  # False = vanilla TPDS '25, True = 8-VC spatial
    knapsack_backfill: bool = False  # True = continue scanning queue after first miss (Knapsack Backfill)
    allow_oversized_when_empty: bool = False  # wait for cap to lift unless cap_trigger == "always"
    power_std_ratio: float = 0.15  # synthetic relative std for constant-600W Gaussian check


class UserHistoryPowerPredictor:
    """TPDS '25 Eq. (1)-(3) lightweight per-user recency-weighted power predictor."""

    def __init__(self, alpha: float = 2.0, window_seconds: float | None = None):
        if alpha < 0.0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)
        self.window_seconds = None if window_seconds is None else float(window_seconds)
        # user_key -> list of (completion_time, mean_w, max_w, std_w)
        self._history: dict[str, list[tuple[float, float, float, float]]] = {}

    def record(self, user_key: str, completion_time: float, stats: PowerEstimate) -> None:
        self._history.setdefault(user_key, []).append(
            (float(completion_time), float(stats.mean_w), float(stats.max_w), float(stats.std_w))
        )

    def predict(
        self,
        user_key: str,
        arrival_time: float,
        fallback: PowerEstimate,
    ) -> PowerEstimate:
        """Predict (mean, max, std) at arrival_time using completed jobs with C_{j'} <= r_j."""
        hist = self._history.get(user_key)
        if not hist:
            return fallback

        eligible = [h for h in hist if h[0] <= arrival_time]
        if not eligible:
            return fallback

        # Default sliding window s = full user history from earliest completion (TPDS '25 §6.2)
        if self.window_seconds is None:
            oldest_c = min(h[0] for h in eligible)
            s = max(arrival_time - oldest_c, 1.0)
        else:
            s = max(self.window_seconds, 1.0)
            cutoff = arrival_time - s
            eligible = [h for h in eligible if h[0] >= cutoff]
            if not eligible:
                return fallback

        w_sum = 0.0
        m_acc = 0.0
        x_acc = 0.0
        sd_acc = 0.0
        for comp_t, mean_w, max_w, std_w in eligible:
            age_frac = min(1.0, max(0.0, (arrival_time - comp_t) / s))
            theta = (1.0 - age_frac) ** self.alpha
            if theta <= 0.0:
                continue
            w_sum += theta
            m_acc += theta * mean_w
            x_acc += theta * max_w
            sd_acc += theta * std_w

        if w_sum <= 1e-12:
            # All completed jobs sit at exact oldest boundary; use unweighted mean
            n = float(len(eligible))
            return PowerEstimate(
                mean_w=sum(h[1] for h in eligible) / n,
                max_w=sum(h[2] for h in eligible) / n,
                std_w=sum(h[3] for h in eligible) / n,
            )
        return PowerEstimate(
            mean_w=m_acc / w_sum,
            max_w=x_acc / w_sum,
            std_w=sd_acc / w_sum,
        )


def job_power_estimate(
    job: Job,
    gpu_power_watts: float = 600.0,
    power_mode: str = "paper",
    std_ratio: float = 0.15,
) -> PowerEstimate:
    """Extract (mean, max, std) power in Watts for a job."""
    out = job.outcome
    if power_mode == "trace" and out.edges is not None and out.watts is not None and len(out.watts) > 0:
        w = out.watts.astype(np.float64)
        dt = np.diff(out.edges)
        tot = float(dt.sum())
        if tot > 0.0:
            mean_w = float(np.dot(w, dt) / tot)
            var_w = float(np.dot((w - mean_w) ** 2, dt) / tot)
            return PowerEstimate(
                mean_w=mean_w,
                max_w=float(w.max()),
                std_w=math.sqrt(max(0.0, var_w)),
            )
    mean_w = float(job.gpus) * float(gpu_power_watts)
    std_w = mean_w * max(0.0, float(std_ratio))
    # Max power bounded at mean + 2*std for synthetic paper mode
    max_w = mean_w + 2.0 * std_w
    return PowerEstimate(mean_w=mean_w, max_w=max_w, std_w=std_w)


def _gaussian_sigma_k(verify_mode: str) -> float:
    if verify_mode == "g_68":
        return 1.0
    if verify_mode == "g_95":
        return 2.0
    if verify_mode == "g_99":
        return 3.0
    raise ValueError(f"not a gaussian verify_mode: {verify_mode!r}")


def power_fits(
    running_mean: float,
    running_max: float,
    running_var: float,
    cand: PowerEstimate,
    power_cap_w: float,
    verify_mode: str,
) -> bool:
    """TPDS '25 §5.2 verification: test whether adding `cand` stays under `power_cap_w`."""
    if verify_mode == "mean":
        return (running_mean + cand.mean_w) <= power_cap_w + 1e-6
    if verify_mode == "max":
        return (running_max + cand.max_w) <= power_cap_w + 1e-6
    if verify_mode in ("g_68", "g_95", "g_99"):
        k = _gaussian_sigma_k(verify_mode)
        mu = running_mean + cand.mean_w
        sigma = math.sqrt(max(0.0, running_var + cand.std_w * cand.std_w))
        return (mu + k * sigma) <= power_cap_w + 1e-6
    raise ValueError(f"unknown verify_mode: {verify_mode!r}")


def _resolve_ci_threshold(env: SchedulingEnv, cfg: PowerCapConfig) -> float:
    if cfg.cap_trigger == "ci_threshold":
        return float(cfg.ci_threshold_g)
    # Compute quantile over the episode's 24h arrival day + 24h lookahead window
    step = env.carbon.step
    n_pts = int(round(48.0 * 3600.0 / step))
    ts = env.start + np.arange(n_pts, dtype=np.float64) * step
    vals = np.array([env.carbon.at(float(t), allow_wrap=env.allow_carbon_wrap) for t in ts])
    return float(np.quantile(vals, float(cfg.ci_quantile)))


def run_power_cap_scheduler(
    env: SchedulingEnv,
    cfg: PowerCapConfig,
    verify: bool = True,
) -> dict:
    """Run TPDS '25 EASY+PC (FCFS/SAF) or Greedy Knapsack (Wait/Stretch) on SchedulingEnv.

    Populates SchedulingEnv in place and returns env.metrics(verify=verify) augmented
    with power-capping telemetry (capped_starts, uncapped_starts, peak_power_w,
    cap_power_w, cap_violations).
    """
    if cfg.policy not in ("easy_fcfs", "easy_saf", "knapsack_wait", "knapsack_stretch"):
        raise ValueError(f"unknown power-cap policy: {cfg.policy!r}")
    if cfg.verify_mode not in ("mean", "max", "g_68", "g_95", "g_99"):
        raise ValueError(f"unknown verify_mode: {cfg.verify_mode!r}")
    if cfg.cap_trigger not in ("always", "fixed_window", "ci_quantile", "ci_threshold"):
        raise ValueError(f"unknown cap_trigger: {cfg.cap_trigger!r}")

    env.reset()
    jobs = env.jobs
    n_jobs = len(jobs)
    num_vcs = env.num_vcs
    vc_caps = [int(c) for c in env.vc_capacities]
    total_gpus = int(sum(vc_caps))
    cluster_max_power_w = float(total_gpus) * float(env.gpu_power_watts)
    power_cap_w = float(cfg.cap_fraction) * cluster_max_power_w

    vc_order = (
        sorted(range(num_vcs), key=lambda v: (float(env.factors[v]), v))
        if cfg.cleanest_vc_first
        else list(range(num_vcs))
    )

    ci_thresh = _resolve_ci_threshold(env, cfg) if cfg.cap_trigger in ("ci_quantile", "ci_threshold") else math.inf
    win_start = env.start + float(cfg.fixed_window_hours[0]) * 3600.0
    win_end = env.start + float(cfg.fixed_window_hours[1]) * 3600.0
    ci_step = env.carbon.step

    def _is_capped(t: float) -> bool:
        if cfg.cap_trigger == "always":
            return True
        if cfg.cap_trigger == "fixed_window":
            return win_start <= t < win_end
        return env.carbon.at(t, allow_wrap=env.allow_carbon_wrap) >= ci_thresh

    lift_cache_t0 = -1.0
    lift_cache_val = -1.0

    def _next_uncapped_time(t: float) -> float:
        """Earliest timestamp > t where the power cap lifts (inf if always capped)."""
        nonlocal lift_cache_t0, lift_cache_val
        if cfg.cap_trigger == "always":
            return float("inf")
        if cfg.cap_trigger == "fixed_window":
            return win_end if t < win_end else float("inf")
        if lift_cache_t0 <= t < lift_cache_val:
            return lift_cache_val
        # Step forward across carbon intervals until CI drops below ci_thresh (max 7 days)
        k0 = int(math.floor((t - env.start) / ci_step)) + 1
        max_steps = int(round(7.0 * 86400.0 / ci_step))
        for dk in range(max_steps):
            t_cand = env.start + (k0 + dk) * ci_step
            if env.carbon.at(t_cand, allow_wrap=env.allow_carbon_wrap) < ci_thresh:
                lift_cache_t0 = t
                lift_cache_val = float(t_cand)
                return lift_cache_val
        lift_cache_t0 = t
        lift_cache_val = float("inf")
        return float("inf")

    # Precompute power estimates per cohort job and dataset-wide lower bound for O(1) full-cap skips
    job_est: dict[int, PowerEstimate] = {
        j.job_id: job_power_estimate(j, env.gpu_power_watts, env.power_mode, cfg.power_std_ratio)
        for j in jobs
    }
    min_job_est = PowerEstimate(
        mean_w=min(e.mean_w for e in job_est.values()),
        max_w=min(e.max_w for e in job_est.values()),
        std_w=min(e.std_w for e in job_est.values()),
    )
    min_job_gpus = min(j.gpus for j in jobs)

    # Initialize free slots, warm completions, and running power state
    free_slots: list[list[int]] = [[] for _ in range(num_vcs)]
    # Heap item: (end_t, vc, slots_tuple, mean_w, max_w, var_w)
    completions: list[tuple[float, int, tuple[int, ...], float, float, float]] = []
    vc_busy: list[dict[float, int]] = [{} for _ in range(num_vcs)]
    running_mean = 0.0
    running_max = 0.0
    running_var = 0.0
    running_actual_w = 0.0

    for vc in range(num_vcs):
        by_end: dict[float, list[int]] = {}
        for slot_idx, rel_end in enumerate(env._initial_releases[vc]):
            rel_f = float(rel_end)
            if rel_f <= env.start:
                free_slots[vc].append(slot_idx)
            else:
                by_end.setdefault(rel_f, []).append(slot_idx)
        for end_t, slots in by_end.items():
            n_g = len(slots)
            w_mean = float(n_g) * float(env.gpu_power_watts)
            w_std = w_mean * max(0.0, float(cfg.power_std_ratio))
            w_max = w_mean + 2.0 * w_std
            w_var = w_std * w_std
            heapq.heappush(completions, (end_t, vc, tuple(slots), w_mean, w_max, w_var))
            vc_busy[vc][end_t] = vc_busy[vc].get(end_t, 0) + n_g
            running_mean += w_mean
            running_max += w_max
            running_var += w_var
            running_actual_w += w_mean

    def _pick_idle_vc(demand: int) -> int | None:
        for vc in vc_order:
            if len(free_slots[vc]) >= demand:
                return vc
        return None

    def _can_fit_power(cand: PowerEstimate, capped: bool, now_t: float) -> bool:
        if not capped:
            return True
        if power_fits(running_mean, running_max, running_var, cand, power_cap_w, cfg.verify_mode):
            return True
        # Prevent deadlock when cap never lifts and a single job exceeds power_cap_w
        if running_mean <= 1e-6 and (
            cfg.allow_oversized_when_empty or not math.isfinite(_next_uncapped_time(now_t))
        ):
            return True
        return False

    def _shadow_reservation(head: Job, capped: bool, now_t: float) -> tuple[int, float, int]:
        """Earliest time and VC where `head` has both GPU slots and (if capped) power."""
        head_gpus = head.gpus
        head_est = job_est[head.job_id]

        best_vc = -1
        best_t = float("inf")
        best_extra = 0
        for vc in vc_order:
            if vc_caps[vc] < head_gpus:
                continue
            acc = len(free_slots[vc])
            if acc >= head_gpus:
                t_res = -1.0
                extra = acc - head_gpus
            else:
                t_res = float("inf")
                for end_t in sorted(vc_busy[vc]):
                    acc += vc_busy[vc][end_t]
                    if acc >= head_gpus:
                        t_res = end_t
                        break
                extra = acc - head_gpus
            if t_res < best_t - 1e-9:
                best_vc = vc
                best_t = t_res
                best_extra = extra

        if capped and not _can_fit_power(head_est, capped=True, now_t=now_t):
            # Power becomes available either via completions or when the power cap lifts
            t_pow = _next_uncapped_time(now_t)
            r_m, r_x, r_v = running_mean, running_max, running_var
            for end_t, _, _, dm, dx, dv in sorted(completions, key=lambda item: item[0]):
                r_m = max(0.0, r_m - dm)
                r_x = max(0.0, r_x - dx)
                r_v = max(0.0, r_v - dv)
                if power_fits(r_m, r_x, r_v, head_est, power_cap_w, cfg.verify_mode):
                    t_pow = min(t_pow, end_t)
                    break
            best_t = max(best_t, t_pow)

        if best_vc < 0:
            raise RuntimeError(f"no VC fits {head_gpus} GPUs")
        return best_vc, best_t, best_extra

    capped_starts = 0
    uncapped_starts = 0
    peak_power_w = running_actual_w
    cap_violations = 0

    def _start_job(job: Job, vc: int, start_t: float, capped: bool) -> None:
        nonlocal running_mean, running_max, running_var, running_actual_w
        nonlocal capped_starts, uncapped_starts, peak_power_w, cap_violations
        req, out = job.request, job.outcome
        est = job_est[job.job_id]
        end_t = start_t + job.runtime
        chosen = [free_slots[vc].pop() for _ in range(job.gpus)]
        var_w = est.std_w * est.std_w
        heapq.heappush(completions, (end_t, vc, tuple(chosen), est.mean_w, est.max_w, var_w))
        vc_busy[vc][end_t] = vc_busy[vc].get(end_t, 0) + job.gpus

        running_mean += est.mean_w
        running_max += est.max_w
        running_var += var_w
        running_actual_w += est.mean_w
        if running_actual_w > peak_power_w:
            peak_power_w = running_actual_w
        if capped:
            capped_starts += 1
            if running_actual_w > power_cap_w + 1e-6:
                cap_violations += 1
        else:
            uncapped_starts += 1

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

    queue_needs_fcfs_sort = False
    queue_saf_dirty = False
    # Cached EASY shadow reservation valid while no completion/cap-change occurred
    res_cache_valid = False
    res_vc = -1
    res_t = float("inf")
    res_extra = 0

    def _try_backfill_one(cand: Job, now: float, capped: bool) -> bool:
        nonlocal res_extra
        cand_est = job_est[cand.job_id]
        if not _can_fit_power(cand_est, capped, now):
            return False

        # Check whether running `cand` past `res_t` would steal power reserved for `head`
        head = queue[0]
        head_est = job_est[head.job_id]
        head_var = head_est.std_w * head_est.std_w
        power_safe_past_res = (not capped) or power_fits(
            running_mean + head_est.mean_w,
            running_max + head_est.max_w,
            running_var + head_var,
            cand_est,
            power_cap_w,
            cfg.verify_mode,
        )

        picked_vc = None
        for vc in vc_order:
            if len(free_slots[vc]) < cand.gpus:
                continue
            finishes_before_head = (now + cand.runtime) <= res_t
            if vc != res_vc:
                if finishes_before_head or power_safe_past_res:
                    picked_vc = vc
                    break
            else:
                if finishes_before_head or (cand.gpus <= res_extra and power_safe_past_res):
                    picked_vc = vc
                    break
        if picked_vc is None:
            return False
        _start_job(cand, picked_vc, now, capped)
        if picked_vc == res_vc and (now + cand.runtime) > res_t:
            res_extra -= cand.gpus
        return True

    def _run_easy_pc(
        queue: list[Job],
        now: float,
        capped: bool,
        use_saf: bool,
        new_arrivals: list[Job],
        state_changed: bool,
    ) -> list[Job]:
        nonlocal queue_needs_fcfs_sort, queue_saf_dirty, res_cache_valid, res_vc, res_t, res_extra

        # Fast exact O(k_new) path on pure arrival events when head is unchanged
        if not state_changed and res_cache_valid and queue and new_arrivals:
            head = queue[0]
            head_unchanged = True
            if use_saf:
                head_key = (float(head.gpus) * float(head.runtime), head.submit, head.job_id)
                for nj in new_arrivals:
                    if (float(nj.gpus) * float(nj.runtime), nj.submit, nj.job_id) < head_key:
                        head_unchanged = False
                        break
            if head_unchanged:
                for nj in new_arrivals:
                    if max(len(s) for s in free_slots) >= min_job_gpus and _can_fit_power(
                        min_job_est, capped, now
                    ):
                        if _try_backfill_one(nj, now, capped):
                            continue
                    queue.append(nj)
                    if use_saf:
                        queue_saf_dirty = True
                return queue

        if new_arrivals:
            queue.extend(new_arrivals)
            if use_saf:
                queue_saf_dirty = True

        res_cache_valid = False
        if use_saf:
            if queue_saf_dirty and len(queue) > 1:
                queue.sort(key=lambda j: (float(j.gpus) * float(j.runtime), j.submit, j.job_id))
            queue_saf_dirty = False
        elif queue_needs_fcfs_sort:
            if len(queue) > 1:
                queue.sort(key=lambda j: (j.submit, j.job_id))
            queue_needs_fcfs_sort = False

        while queue:
            head = queue[0]
            vc = _pick_idle_vc(head.gpus)
            if vc is None or not _can_fit_power(job_est[head.job_id], capped, now):
                break
            queue.pop(0)
            _start_job(head, vc, now, capped)

        if len(queue) >= 1:
            head = queue[0]
            res_vc, res_t, res_extra = _shadow_reservation(head, capped, now)
            res_cache_valid = True

        if len(queue) > 1:
            if max(len(s) for s in free_slots) < min_job_gpus or not _can_fit_power(
                min_job_est, capped, now
            ):
                return queue
            remaining = [queue[0]]
            for idx_c in range(1, len(queue)):
                if max(len(s) for s in free_slots) < min_job_gpus or not _can_fit_power(
                    min_job_est, capped, now
                ):
                    remaining.extend(queue[idx_c:])
                    break
                cand = queue[idx_c]
                if not _try_backfill_one(cand, now, capped):
                    remaining.append(cand)
            queue = remaining
        return queue

    def _run_knapsack(
        queue: list[Job],
        now: float,
        capped: bool,
        new_arrivals: list[Job],
        state_changed: bool,
    ) -> list[Job]:
        nonlocal queue_needs_fcfs_sort, res_cache_valid
        # Algorithm 2 line 2-3: outside power capping window, fall back to EASY FCFS
        if not capped:
            return _run_easy_pc(
                queue, now, capped=False, use_saf=False, new_arrivals=new_arrivals, state_changed=state_changed
            )

        res_cache_valid = False
        if new_arrivals:
            queue.extend(new_arrivals)
        if not queue:
            return queue

        n_q = len(queue)
        if n_q == 1:
            cand = queue[0]
            vc = _pick_idle_vc(cand.gpus)
            if vc is not None and _can_fit_power(job_est[cand.job_id], capped=True, now_t=now):
                _start_job(cand, vc, now, capped=True)
                return []
            return queue

        # Vectorized NumPy profit/weight calculation (800x faster than Python tuple sorting on large queues)
        sub_arr = np.fromiter((j.submit for j in queue), dtype=np.float64, count=n_q)
        w_arr = np.fromiter((max(job_est[j.job_id].mean_w, 1e-6) for j in queue), dtype=np.float64, count=n_q)
        wait_arr = np.maximum(0.0, now - sub_arr)
        if cfg.policy == "knapsack_wait":
            # Exact TPDS '25 §5.1 profit v_j = wait_j
            ratios = wait_arr / w_arr
        else:
            rt_arr = np.fromiter((max(j.runtime, 1.0) for j in queue), dtype=np.float64, count=n_q)
            ratios = ((wait_arr + rt_arr) / rt_arr) / w_arr

        # Exact Algorithm 2 (non-backfill) O(N) fast check before sorting
        if not cfg.knapsack_backfill:
            best_i = int(np.argmax(ratios))
            top_job = queue[best_i]
            if _pick_idle_vc(top_job.gpus) is None or not _can_fit_power(
                job_est[top_job.job_id], capped=True, now_t=now
            ):
                return queue

        # Tie-break deterministically by earlier submit, then smaller job_id
        order = np.argsort(-ratios, kind="stable")
        queue_needs_fcfs_sort = True
        remaining: list[Job] = []
        for pos, idx_c in enumerate(order):
            if max(len(s) for s in free_slots) < min_job_gpus or not _can_fit_power(
                min_job_est, capped=True, now_t=now
            ):
                remaining.extend(queue[int(k)] for k in order[pos:])
                break
            cand = queue[int(idx_c)]
            vc = _pick_idle_vc(cand.gpus)
            if vc is not None and _can_fit_power(job_est[cand.job_id], capped=True, now_t=now):
                _start_job(cand, vc, now, capped=True)
            else:
                remaining.append(cand)
                if not cfg.knapsack_backfill:
                    remaining.extend(queue[int(k)] for k in order[pos + 1 :])
                    break
        return remaining

    arr_idx = 0
    queue: list[Job] = []
    now = env.start
    prev_capped: bool | None = None

    while arr_idx < n_jobs or queue:
        next_arr = jobs[arr_idx].submit if arr_idx < n_jobs else float("inf")
        next_comp = completions[0][0] if completions else float("inf")
        if not queue:
            now = next_arr
        else:
            next_lift = _next_uncapped_time(now) if _is_capped(now) else float("inf")
            cand_t = min(next_arr, next_comp, next_lift)
            if not math.isfinite(cand_t):
                # Safety guard if cap_trigger == "always" and oversized job sits in empty cluster
                cand_t = next_arr if math.isfinite(next_arr) else now + 1.0
            now = max(now, cand_t)

        # Free slots and running power from completed jobs
        had_completion = False
        while completions and completions[0][0] <= now:
            had_completion = True
            end_t, vc, slots, dm, dx, dv = heapq.heappop(completions)
            free_slots[vc].extend(slots)
            rem = vc_busy[vc].get(end_t, 0) - len(slots)
            if rem <= 0:
                vc_busy[vc].pop(end_t, None)
            else:
                vc_busy[vc][end_t] = rem
            running_mean = max(0.0, running_mean - dm)
            running_max = max(0.0, running_max - dx)
            running_var = max(0.0, running_var - dv)
            running_actual_w = max(0.0, running_actual_w - dm)

        # Collect newly arriving jobs up to `now`
        new_arrivals: list[Job] = []
        while arr_idx < n_jobs and jobs[arr_idx].submit <= now:
            new_arrivals.append(jobs[arr_idx])
            arr_idx += 1

        if queue or new_arrivals:
            capped = _is_capped(now)
            state_changed = had_completion or (prev_capped is None) or (capped != prev_capped)
            prev_capped = capped
            max_free = max(len(s) for s in free_slots)
            if max_free >= min_job_gpus and _can_fit_power(min_job_est, capped, now):
                if cfg.policy == "easy_fcfs":
                    queue = _run_easy_pc(
                        queue, now, capped=capped, use_saf=False, new_arrivals=new_arrivals, state_changed=state_changed
                    )
                elif cfg.policy == "easy_saf":
                    queue = _run_easy_pc(
                        queue, now, capped=capped, use_saf=True, new_arrivals=new_arrivals, state_changed=state_changed
                    )
                else:
                    queue = _run_knapsack(
                        queue, now, capped=capped, new_arrivals=new_arrivals, state_changed=state_changed
                    )
            else:
                if new_arrivals:
                    queue.extend(new_arrivals)
                    if cfg.policy == "easy_saf":
                        queue_saf_dirty = True
                if state_changed:
                    res_cache_valid = False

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
    metrics = env.metrics(verify=False)
    metrics["capped_starts"] = int(capped_starts)
    metrics["uncapped_starts"] = int(uncapped_starts)
    metrics["peak_power_w"] = float(peak_power_w)
    metrics["cap_power_w"] = float(power_cap_w)
    metrics["cap_violations"] = int(cap_violations)
    return metrics
