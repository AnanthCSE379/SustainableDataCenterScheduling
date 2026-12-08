"""CarbonScaler (Hanafy et al., POMACS/SIGMETRICS 2023) algorithm and cluster simulator.

Implements Algorithm 1 (§3.4) for marginal-capacity carbon-aware autoscaling and
suspend-resume scheduling, along with a finite-capacity multi-VC cluster simulator
compatible with SchedulingEnv job cohorts, warm jobs, and carbon traces.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .data import Carbon, Job
from .environment import SchedulingEnv


@dataclass(frozen=True)
class CarbonScalerConfig:
    """Configuration for cluster-wide CarbonScaler evaluation."""

    name: str
    max_scale: int = 1  # 1 => non-elastic suspend-resume (M = m)
    scaling_profile: str = "none"  # none, linear, amdahl_85, amdahl_70
    deadline_mode: str = "cap_hours"  # zero_slack, slack_ratio, cap_hours
    slack_ratio: float = 0.0  # T = t + (1 + slack_ratio) * l
    cap_hours: float = 48.0  # T = t + l + cap_hours * 3600 (for eligible jobs)
    threshold_gh: float = 16.0  # GPU-hours threshold for slack/scaling eligibility
    min_runtime_s: float = 300.0  # skip deferral for ultra-short jobs (<5m)
    spatial_vc: str = "cleanest_vc"  # cleanest_vc, earliest_finish, or joint_migrate
    slot_seconds: float = 900.0  # 15-min slots (§3.4) matching IT-NO trace
    finite_capacity: bool = True  # enforce per-VC finite GPU capacity
    switching_overhead_s: float = 0.0  # optional checkpoint/scale overhead (§5.8)


def marginal_capacity_curve(
    max_scale: int,
    profile: str = "linear",
    custom_mc: Sequence[float] | None = None,
) -> np.ndarray:
    """Return monotonically non-increasing marginal capacity curve [MC_1, ..., MC_S].

    MC_1 = 1.0 represents baseline throughput at m GPUs. Subsequent entries MC_s
    represent incremental normalized throughput when scaling from (s-1)*m to s*m GPUs.
    """
    if custom_mc is not None:
        mc = np.asarray(custom_mc, dtype=np.float64)
        if mc.ndim != 1 or mc.size < 1 or not np.isfinite(mc).all() or (mc <= 0).any():
            raise ValueError("custom_mc must be a 1D array of positive finite values")
        if np.any(np.diff(mc) > 1e-12):
            raise ValueError("marginal capacity curve must be monotonically non-increasing")
        return mc

    if max_scale < 1:
        raise ValueError(f"max_scale must be >= 1, got {max_scale}")
    if max_scale == 1 or profile == "none":
        return np.array([1.0], dtype=np.float64)

    scales = np.arange(1, max_scale + 1, dtype=np.float64)
    if profile == "linear":
        throughput = scales
    elif profile == "amdahl_85":
        # Moderate diminishing scaling (~EfficientNetB1/ResNet50 in Fig. 2, MC_2=0.739)
        p = 0.85
        throughput = 1.0 / ((1.0 - p) + p / scales)
    elif profile == "amdahl_70":
        # Stronger communication bottleneck (~VGG16 in Fig. 2, MC_2=0.538)
        p = 0.70
        throughput = 1.0 / ((1.0 - p) + p / scales)
    else:
        raise ValueError(f"unknown scaling_profile: {profile!r}")

    mc = np.empty(max_scale, dtype=np.float64)
    mc[0] = throughput[0]
    mc[1:] = np.diff(throughput)
    return mc


def carbon_scaler_schedule(
    slot_carbon: np.ndarray | Sequence[float],
    total_work: float,
    marginal_capacity: np.ndarray | Sequence[float],
    slot_durations: np.ndarray | Sequence[float] | None = None,
    slot_max_scale: np.ndarray | Sequence[int] | None = None,
    slot_starts: np.ndarray | Sequence[float] | None = None,
) -> dict:
    """Exact CarbonScaler Algorithm 1 (Hanafy et al., POMACS Dec 2023, §3.4).

    Greedily allocates discrete scale increments (i, s) in descending order of
    marginal capacity per unit carbon MC_s / c_i until total_work W is satisfied,
    with exact fractional completion on the final allocated increment.

    Returns a dict with:
      - completed: bool (False if capacity in [t, T] is insufficient for total_work)
      - remaining_work: float (0.0 when completed)
      - scale_levels: int array (n,) of peak scale level reached in each slot
      - gpu_scale_time: float array (n,) of effective (scale * duration) per slot
      - active_duration: float array (n,) of wall-clock active duration in each slot
      - work_done: float array (n,) of normalized work completed in each slot
      - total_carbon: float (sum_i c_i * gpu_scale_time[i])
      - total_gpu_scale_time: float (sum_i gpu_scale_time[i])
      - completion_time: float (relative to slot_starts[0] if omitted)
    """
    ci = np.asarray(slot_carbon, dtype=np.float64)
    n = int(ci.size)
    mc = np.asarray(marginal_capacity, dtype=np.float64)
    n_scales = int(mc.size)

    if n < 1 or not np.isfinite(ci).all() or (ci <= 0).any():
        raise ValueError("slot_carbon must be non-empty, finite, and > 0")
    if total_work < 0 or not np.isfinite(total_work):
        raise ValueError("total_work must be finite and >= 0")
    if n_scales < 1 or not np.isfinite(mc).all() or (mc <= 0).any():
        raise ValueError("marginal_capacity must be non-empty, finite, and > 0")
    if np.any(np.diff(mc) > 1e-12):
        raise ValueError("marginal_capacity must be monotonically non-increasing")

    if slot_durations is None:
        dur = np.ones(n, dtype=np.float64)
    else:
        dur = np.asarray(slot_durations, dtype=np.float64)
        if dur.shape != (n,) or (dur < 0).any():
            raise ValueError("slot_durations must have shape (n,) and be >= 0")

    if slot_starts is None:
        starts = np.r_[0.0, np.cumsum(dur[:-1])] if n > 1 else np.array([0.0])
    else:
        starts = np.asarray(slot_starts, dtype=np.float64)
        if starts.shape != (n,):
            raise ValueError("slot_starts must have shape (n,)")

    if slot_max_scale is None:
        cap_s = np.full(n, n_scales, dtype=np.int64)
    else:
        cap_s = np.clip(np.asarray(slot_max_scale, dtype=np.int64), 0, n_scales)

    scale_levels = np.zeros(n, dtype=np.int64)
    gpu_scale_time = np.zeros(n, dtype=np.float64)
    active_duration = np.zeros(n, dtype=np.float64)
    work_done = np.zeros(n, dtype=np.float64)

    if total_work <= 1e-12:
        return dict(
            completed=True,
            remaining_work=0.0,
            scale_levels=scale_levels,
            gpu_scale_time=gpu_scale_time,
            active_duration=active_duration,
            work_done=work_done,
            total_carbon=0.0,
            total_gpu_scale_time=0.0,
            completion_time=float(starts[0]),
        )

    # Scores matrix (n, n_scales); stable descending sort breaks ties by earlier slot i, then smaller scale s
    scores = mc[None, :] / ci[:, None]
    order = np.argsort(-scores.ravel(), kind="stable")

    rem = float(total_work)
    last_slot = -1
    last_partial_frac = 1.0
    last_partial_slot = -1

    for flat_idx in order:
        i = int(flat_idx // n_scales)
        s = int(flat_idx % n_scales) + 1
        if s > cap_s[i] or dur[i] <= 1e-12:
            continue
        dw = float(mc[s - 1] * dur[i])
        if dw <= 1e-12:
            continue

        if rem > dw + 1e-12:
            scale_levels[i] = s
            gpu_scale_time[i] += dur[i]
            active_duration[i] = dur[i]
            work_done[i] += dw
            rem -= dw
            if i > last_slot:
                last_slot = i
        else:
            alpha = min(1.0, max(0.0, rem / dw))
            scale_levels[i] = s
            gpu_scale_time[i] += alpha * dur[i]
            work_done[i] += rem
            if s == 1:
                active_duration[i] = alpha * dur[i]
                last_partial_slot = i
                last_partial_frac = alpha
            else:
                active_duration[i] = dur[i]
            rem = 0.0
            if i > last_slot:
                last_slot = i
            break

    completed = rem <= 1e-9
    if last_slot < 0:
        comp_time = float(starts[0])
    elif last_slot == last_partial_slot:
        comp_time = float(starts[last_slot] + last_partial_frac * dur[last_slot])
    else:
        comp_time = float(starts[last_slot] + dur[last_slot])

    return dict(
        completed=completed,
        remaining_work=max(0.0, rem),
        scale_levels=scale_levels,
        gpu_scale_time=gpu_scale_time,
        active_duration=active_duration,
        work_done=work_done,
        total_carbon=float(np.dot(ci, gpu_scale_time)),
        total_gpu_scale_time=float(gpu_scale_time.sum()),
        completion_time=comp_time,
    )


def _compute_deadline(job: Job, cfg: CarbonScalerConfig) -> tuple[float, int]:
    """Return (deadline_utc, effective_max_scale) for a job under cfg."""
    submit = float(job.request.submit)
    runtime = float(job.runtime)
    gh = float(job.gpus) * (runtime / 3600.0)
    eligible = gh >= cfg.threshold_gh and runtime >= cfg.min_runtime_s

    if cfg.deadline_mode == "zero_slack":
        return submit + runtime, (cfg.max_scale if eligible else 1)
    if not eligible:
        return submit + runtime, 1
    if cfg.deadline_mode == "slack_ratio":
        return submit + runtime * (1.0 + max(0.0, cfg.slack_ratio)), cfg.max_scale
    if cfg.deadline_mode == "cap_hours":
        return submit + runtime + max(0.0, cfg.cap_hours) * 3600.0, cfg.max_scale
    raise ValueError(f"unknown deadline_mode: {cfg.deadline_mode!r}")


class _SlotGrid:
    """Dynamic 15-min slot capacity and carbon-intensity table for cluster simulation."""

    def __init__(
        self,
        start: float,
        slot_sec: float,
        vc_caps: np.ndarray,
        factors: np.ndarray,
        carbon: Carbon,
        allow_wrap: bool,
        warm_releases: list[np.ndarray],
        init_slots: int = 960,  # 10 days of 15-min slots
    ):
        self.start = float(start)
        self.slot_sec = float(slot_sec)
        self.vc_caps = np.asarray(vc_caps, dtype=np.float64)
        self.num_vcs = int(self.vc_caps.size)
        self.factors = np.asarray(factors, dtype=np.float64)
        self.carbon = carbon
        self.allow_wrap = bool(allow_wrap)

        # Ensure initial horizon covers all warm jobs
        max_warm = self.start
        for rel in warm_releases:
            if rel.size:
                m = float(rel.max())
                if m > max_warm:
                    max_warm = m
        needed = max(init_slots, int(math.ceil((max_warm - self.start) / self.slot_sec)) + 192)
        self.n_slots = 0
        self.rem_gpu_sec = np.empty((self.num_vcs, 0), dtype=np.float64)
        self.slot_ci = np.empty(0, dtype=np.float64)
        self._ensure_slots(needed)

        # Subtract exact warm-job GPU-seconds from every overlapping slot
        for vc in range(self.num_vcs):
            rel = warm_releases[vc]
            busy = rel[rel > self.start]
            if busy.size == 0:
                continue
            u_ends, cnts = np.unique(busy, return_counts=True)
            for end_t, cnt in zip(u_ends, cnts):
                self._deduct_interval(vc, self.start, float(end_t), float(cnt))

    def _ensure_slots(self, target: int) -> None:
        if target <= self.n_slots:
            return
        new_n = max(target, self.n_slots * 2 if self.n_slots > 0 else target)
        add = new_n - self.n_slots
        t0 = self.start + np.arange(self.n_slots, new_n, dtype=np.float64) * self.slot_sec
        t1 = t0 + self.slot_sec
        ci_new = self.carbon.integrate_hours(t0, t1, allow_wrap=self.allow_wrap) / (
            self.slot_sec / 3600.0
        )
        cap_block = np.broadcast_to(
            (self.vc_caps * self.slot_sec)[:, None], (self.num_vcs, add)
        ).copy()
        self.rem_gpu_sec = (
            np.concatenate([self.rem_gpu_sec, cap_block], axis=1)
            if self.n_slots > 0
            else cap_block
        )
        self.slot_ci = (
            np.concatenate([self.slot_ci, ci_new]) if self.n_slots > 0 else ci_new
        )
        self.n_slots = new_n

    def _deduct_interval(self, vc: int, t_start: float, t_end: float, gpus: float) -> None:
        if t_end <= t_start or gpus <= 0:
            return
        k0 = max(0, int((t_start - self.start) // self.slot_sec))
        k1 = int(math.ceil((t_end - self.start) / self.slot_sec))
        self._ensure_slots(k1 + 16)
        for k in range(k0, k1):
            s0 = self.start + k * self.slot_sec
            s1 = s0 + self.slot_sec
            ov = min(t_end, s1) - max(t_start, s0)
            if ov > 0:
                self.rem_gpu_sec[vc, k] = max(0.0, self.rem_gpu_sec[vc, k] - gpus * ov)


def _solve_on_single_vc(
    vc: int,
    grid: _SlotGrid,
    k0: int,
    k1: int,
    durs: np.ndarray,
    starts: np.ndarray,
    ci_window: np.ndarray,
    order: np.ndarray,
    mc: np.ndarray,
    gpus: int,
    runtime: float,
    finite_capacity: bool,
    switching_overhead_s: float,
) -> tuple[bool, float, float, float, np.ndarray, np.ndarray]:
    """Run Algorithm 1 on a single VC over [k0, k1) with pre-sorted (slot, scale) order.

    Returns (completed, carbon_g_base_unfactored, gpu_sec_total, completion_time,
             used_gpu_sec_arr, active_dur_arr).
    Note: carbon returned is ALREADY multiplied by factors[vc] and kw_per_gpu is applied outside.
    """
    n = k1 - k0
    n_scales = int(mc.size)
    vc_cap = float(grid.vc_caps[vc])
    max_s_vc = min(n_scales, int(vc_cap // gpus))
    if max_s_vc < 1:
        return False, math.inf, 0.0, math.inf, np.empty(0), False

    if finite_capacity:
        free = grid.rem_gpu_sec[vc, k0:k1]
    else:
        free = None

    used_gpu_sec = np.zeros(n, dtype=np.float64)
    active_dur = np.zeros(n, dtype=np.float64)
    slot_scale = np.zeros(n, dtype=np.int64)
    rem = float(runtime)
    last_slot = -1
    last_partial_slot = -1
    last_partial_dur = 0.0

    for flat_idx in order:
        i = int(flat_idx // n_scales)
        s = int(flat_idx % n_scales) + 1
        if s > max_s_vc:
            continue
        d_i = float(durs[i])
        if d_i <= 1e-12:
            continue

        # Enforce finite VC GPU-second capacity in slot i
        if finite_capacity:
            avail_gs = float(free[i]) - used_gpu_sec[i]
            if avail_gs <= 1e-9:
                continue
            max_dur_for_inc = min(d_i, avail_gs / float(gpus))
            if max_dur_for_inc <= 1e-9:
                continue
            # Upgrading to scale s requires slot i to already have full (s-1) allocation
            if s > 1 and (slot_scale[i] < s - 1 or active_dur[i] < d_i - 1e-9):
                continue
        else:
            max_dur_for_inc = d_i

        dw_max = float(mc[s - 1] * max_dur_for_inc)
        if dw_max <= 1e-12:
            continue

        if rem > dw_max + 1e-12:
            used_gpu_sec[i] += float(gpus) * max_dur_for_inc
            if s == 1:
                active_dur[i] = max_dur_for_inc
            else:
                active_dur[i] = d_i
            slot_scale[i] = s
            rem -= dw_max
            if i > last_slot:
                last_slot = i
        else:
            need_dur = rem / float(mc[s - 1])
            used_gpu_sec[i] += float(gpus) * need_dur
            if s == 1:
                active_dur[i] = need_dur
                last_partial_slot = i
                last_partial_dur = need_dur
            else:
                active_dur[i] = d_i
            slot_scale[i] = s
            rem = 0.0
            if i > last_slot:
                last_slot = i
            break

    if rem > 1e-7:
        return False, math.inf, 0.0, math.inf, used_gpu_sec, False

    # Optional scale/suspend switching overhead (§5.8)
    n_switches = 0
    if switching_overhead_s > 0.0:
        prev_s = 0
        for s_val in slot_scale:
            sv = int(s_val)
            if sv > 0 and prev_s != sv and prev_s > 0:
                n_switches += 1
            prev_s = sv

    if last_slot == last_partial_slot:
        comp_time = float(starts[last_slot] + last_partial_dur)
    else:
        comp_time = float(starts[last_slot] + durs[last_slot])
    comp_time += n_switches * switching_overhead_s

    total_gpu_sec = float(used_gpu_sec.sum())
    did_scale_up = bool(slot_scale.max() > 1)
    # Carbon in (gCO2/kWh) * GPU-seconds * factor
    carbon_weighted_gs = float(np.dot(ci_window, used_gpu_sec)) * float(grid.factors[vc])
    return True, carbon_weighted_gs, total_gpu_sec, comp_time, used_gpu_sec, did_scale_up


def _schedule_spill_vc(
    vc: int,
    grid: _SlotGrid,
    submit: float,
    k0: int,
    gpus: int,
    runtime: float,
    finite_capacity: bool,
    commit: bool,
) -> tuple[float, float, float]:
    """Fallback FIFO execution at baseline m GPUs starting at submit on VC `vc`.

    Used when a job has zero slack & max_scale=1, or when congestion prevents
    finishing within deadline T. Returns (carbon_weighted_gs, total_gpu_sec, comp_time).
    """
    rem = float(runtime)
    k = k0
    carbon_wgs = 0.0
    total_gs = 0.0
    comp_time = submit
    slot_sec = grid.slot_sec

    while rem > 1e-9:
        grid._ensure_slots(k + 32)
        s0 = grid.start + k * slot_sec
        s1 = s0 + slot_sec
        eff_start = max(submit, s0)
        d_avail = s1 - eff_start
        if d_avail <= 1e-12:
            k += 1
            continue

        if finite_capacity:
            free_gs = float(grid.rem_gpu_sec[vc, k])
            if free_gs <= 1e-9:
                k += 1
                continue
            max_dur = min(d_avail, free_gs / float(gpus))
            if max_dur <= 1e-9:
                k += 1
                continue
        else:
            max_dur = d_avail

        take = min(rem, max_dur)
        gs = float(gpus) * take
        if commit:
            if finite_capacity:
                grid.rem_gpu_sec[vc, k] = max(0.0, grid.rem_gpu_sec[vc, k] - gs)
        ci_k = float(grid.slot_ci[k])
        carbon_wgs += ci_k * gs * float(grid.factors[vc])
        total_gs += gs
        rem -= take
        comp_time = eff_start + take
        k += 1

    return carbon_wgs, total_gs, comp_time


def _schedule_joint_migrate(
    grid: _SlotGrid,
    k0: int,
    k1: int,
    durs: np.ndarray,
    starts: np.ndarray,
    ci_window: np.ndarray,
    mc: np.ndarray,
    gpus: int,
    runtime: float,
    vc_order: list[int],
    finite_capacity: bool,
) -> tuple[bool, float, float, float, float]:
    """Spatially-temporal joint CarbonScaler allowing per-slot VC selection.

    Ranks (slot i, scale s, vc v) by MC_s / (c_i * f_v) while enforcing at most
    one VC per slot for a given job and exact finite per-VC slot capacity.
    Returns (completed, carbon_weighted_gs, weighted_cf_gs, total_gpu_sec, comp_time).
    """
    n = k1 - k0
    n_scales = int(mc.size)
    eligible_vcs = [v for v in vc_order if grid.vc_caps[v] >= gpus]
    if not eligible_vcs:
        return False, math.inf, 0.0, 0.0, math.inf, False

    # Assign each slot its cleanest currently-available VC for scoring
    # Re-evaluate dynamically if a slot's cleanest VC cannot hold higher scales
    slot_vc = np.full(n, -1, dtype=np.int64)
    slot_scale = np.zeros(n, dtype=np.int64)
    used_gpu_sec = np.zeros(n, dtype=np.float64)
    active_dur = np.zeros(n, dtype=np.float64)

    # Build (slot, vc, scale) candidates only for feasible VCs
    # For speed, rank by MC_s / (c_i * f_v) over (i, v_idx, s)
    v_arr = np.array(eligible_vcs, dtype=np.int64)
    f_arr = grid.factors[v_arr]
    # shape: (n, n_v, n_scales)
    scores = mc[None, None, :] / (ci_window[:, None, None] * f_arr[None, :, None])
    order = np.argsort(-scores.ravel(), kind="stable")
    n_v = len(eligible_vcs)
    stride_i = n_v * n_scales

    rem = float(runtime)
    last_slot = -1
    last_partial_slot = -1
    last_partial_dur = 0.0

    for flat_idx in order:
        i = int(flat_idx // stride_i)
        rem_idx = int(flat_idx % stride_i)
        v_pos = int(rem_idx // n_scales)
        s = int(rem_idx % n_scales) + 1
        vc = eligible_vcs[v_pos]

        # Keep each slot on one VC once chosen
        if slot_vc[i] != -1 and slot_vc[i] != vc:
            continue
        if s * gpus > grid.vc_caps[vc]:
            continue
        d_i = float(durs[i])
        if d_i <= 1e-12:
            continue
        if s != slot_scale[i] + 1:
            continue
        if s > 1 and active_dur[i] < d_i - 1e-9:
            continue

        if finite_capacity:
            avail_gs = float(grid.rem_gpu_sec[vc, k0 + i]) - used_gpu_sec[i]
            if avail_gs <= 1e-9:
                continue
            max_dur_for_inc = min(d_i, avail_gs / float(gpus))
            if max_dur_for_inc <= 1e-9:
                continue
        else:
            max_dur_for_inc = d_i

        dw_max = float(mc[s - 1] * max_dur_for_inc)
        if dw_max <= 1e-12:
            continue

        slot_vc[i] = vc
        if rem > dw_max + 1e-12:
            used_gpu_sec[i] += float(gpus) * max_dur_for_inc
            active_dur[i] = max_dur_for_inc if s == 1 else d_i
            slot_scale[i] = s
            rem -= dw_max
            if i > last_slot:
                last_slot = i
        else:
            need_dur = rem / float(mc[s - 1])
            used_gpu_sec[i] += float(gpus) * need_dur
            if s == 1:
                active_dur[i] = need_dur
                last_partial_slot = i
                last_partial_dur = need_dur
            else:
                active_dur[i] = d_i
            slot_scale[i] = s
            rem = 0.0
            if i > last_slot:
                last_slot = i
            break

    if rem > 1e-7:
        return False, math.inf, 0.0, 0.0, math.inf, False

    # Commit reservations and compute exact emissions
    carbon_wgs = 0.0
    cf_gs = 0.0
    total_gs = 0.0
    for i in range(n):
        gs = float(used_gpu_sec[i])
        if gs <= 0.0:
            continue
        vc = int(slot_vc[i])
        if finite_capacity:
            grid.rem_gpu_sec[vc, k0 + i] = max(0.0, grid.rem_gpu_sec[vc, k0 + i] - gs)
        fv = float(grid.factors[vc])
        carbon_wgs += float(ci_window[i]) * gs * fv
        cf_gs += gs * fv
        total_gs += gs

    if last_slot == last_partial_slot:
        comp_time = float(starts[last_slot] + last_partial_dur)
    else:
        comp_time = float(starts[last_slot] + durs[last_slot])

    did_scale_up = bool(slot_scale.max() > 1)
    return True, carbon_wgs, cf_gs, total_gs, comp_time, did_scale_up


def run_carbon_scaler_cluster(
    env: SchedulingEnv,
    cfg: CarbonScalerConfig,
    verify: bool = True,
) -> tuple[dict, np.ndarray]:
    """Simulate CarbonScaler across all cohort jobs of a SchedulingEnv day.

    Uses the exact same jobs, warm occupancy, 8-VC capacities & carbon multipliers,
    600W/GPU power model, and grid carbon trace as SchedulingEnv.

    Returns (summary_row, wait_seconds_array) with keys matching _summarize_env.
    """
    slot_sec = float(cfg.slot_seconds)
    mc = marginal_capacity_curve(cfg.max_scale, cfg.scaling_profile)
    kw_per_gpu = float(env.gpu_power_watts) / 1000.0
    vc_clean_order = sorted(
        range(env.num_vcs), key=lambda v: (float(env.factors[v]), v)
    )

    grid = _SlotGrid(
        start=env.start,
        slot_sec=slot_sec,
        vc_caps=env.vc_capacities,
        factors=env.factors,
        carbon=env.carbon,
        allow_wrap=env.allow_carbon_wrap,
        warm_releases=env._initial_releases,
    )

    n_jobs = len(env.jobs)
    waits = np.empty(n_jobs, dtype=np.float64)
    qos_sum = 0.0
    total_carbon_g = 0.0
    total_energy_kwh = 0.0
    weighted_cf_kwh = 0.0
    total_baseline_kwh = 0.0
    n_shifted = 0
    n_scaled_up = 0
    n_spilled = 0
    n_short_shifted = 0
    n_speedup = 0

    for idx, job in enumerate(env.jobs):
        submit = float(job.request.submit)
        runtime = float(job.runtime)
        gpus = int(job.gpus)
        deadline, eff_max_scale = _compute_deadline(job, cfg)
        base_kwh = (float(gpus) * runtime / 3600.0) * kw_per_gpu
        total_baseline_kwh += base_kwh

        eligible_vcs_clean = [v for v in vc_clean_order if env.vc_capacities[v] >= gpus]
        eligible_vcs_idx = [v for v in range(env.num_vcs) if env.vc_capacities[v] >= gpus]

        # In zero_slack mode (§3.2), "on-time" on a finite cluster means finishing no later
        # than baseline 1x earliest-finish (avoiding forced sublinear scaling just to beat queue wait)
        if cfg.deadline_mode == "zero_slack" and eff_max_scale > 1 and cfg.finite_capacity:
            ref_vcs = eligible_vcs_idx if cfg.spatial_vc == "earliest_finish" else eligible_vcs_clean
            k0_tmp = max(0, int((submit - grid.start) // slot_sec))
            earliest_1x = min(
                _schedule_spill_vc(v, grid, submit, k0_tmp, gpus, runtime, True, commit=False)[2]
                for v in ref_vcs
            )
            if earliest_1x > deadline:
                deadline = earliest_1x

        k0 = max(0, int((submit - grid.start) // slot_sec))
        k1 = max(k0 + 1, int(math.ceil((deadline - grid.start) / slot_sec)))
        grid._ensure_slots(k1 + 32)
        has_flexibility = (deadline > submit + runtime + 1e-6) or (eff_max_scale > 1)

        # Fast path: immediate non-elastic job
        if not has_flexibility:
            if cfg.spatial_vc == "earliest_finish":
                chosen_vc = eligible_vcs_idx[0]
                best_comp = math.inf
                for v in eligible_vcs_idx:
                    _, _, ct = _schedule_spill_vc(
                        v, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=False
                    )
                    if ct < best_comp - 1e-9:
                        best_comp = ct
                        chosen_vc = v
            else:
                # Prefer cleanest VC that starts immediately; otherwise earliest finisher
                chosen_vc = eligible_vcs_clean[0]
                best_comp = math.inf
                for v in eligible_vcs_clean:
                    _, _, ct = _schedule_spill_vc(
                        v, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=False
                    )
                    if ct <= submit + runtime + 1e-6:
                        chosen_vc = v
                        best_comp = ct
                        break
                    if ct < best_comp - 1e-9:
                        best_comp = ct
                        chosen_vc = v

            c_wgs, t_gs, comp_time = _schedule_spill_vc(
                chosen_vc, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=True
            )
            e_kwh = (t_gs / 3600.0) * kw_per_gpu
            c_g = (c_wgs / 3600.0) * kw_per_gpu
            cf_kwh = e_kwh * float(env.factors[chosen_vc])
        else:
            # Build exact clipped slot starts and durations for [submit, deadline)
            slot_s = grid.start + np.arange(k0, k1, dtype=np.float64) * slot_sec
            slot_e = slot_s + slot_sec
            starts = np.maximum(slot_s, submit)
            ends = np.minimum(slot_e, deadline)
            durs = np.maximum(0.0, ends - starts)
            ci_window = grid.slot_ci[k0:k1]
            eff_mc = mc[:eff_max_scale]

            if cfg.spatial_vc == "joint_migrate":
                ok, c_wgs, cf_gs, t_gs, comp_time, did_scale = _schedule_joint_migrate(
                    grid=grid,
                    k0=k0,
                    k1=k1,
                    durs=durs,
                    starts=starts,
                    ci_window=ci_window,
                    mc=eff_mc,
                    gpus=gpus,
                    runtime=runtime,
                    vc_order=vc_clean_order,
                    finite_capacity=cfg.finite_capacity,
                )
                if ok:
                    e_kwh = (t_gs / 3600.0) * kw_per_gpu
                    c_g = (c_wgs / 3600.0) * kw_per_gpu
                    cf_kwh = (cf_gs / 3600.0) * kw_per_gpu
                    if did_scale:
                        n_scaled_up += 1
                else:
                    n_spilled += 1
                    best_vc = eligible_vcs_clean[0]
                    best_comp = math.inf
                    for v in eligible_vcs_clean:
                        _, _, ct = _schedule_spill_vc(
                            v, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=False
                        )
                        if ct < best_comp - 1e-9:
                            best_comp = ct
                            best_vc = v
                    c_wgs, t_gs, comp_time = _schedule_spill_vc(
                        best_vc, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=True
                    )
                    e_kwh = (t_gs / 3600.0) * kw_per_gpu
                    c_g = (c_wgs / 3600.0) * kw_per_gpu
                    cf_kwh = e_kwh * float(env.factors[best_vc])
            else:
                # Sort (slot, scale) order ONCE per job (invariant to per-VC constant factor!)
                n_s = int(eff_mc.size)
                if n_s == 1:
                    order = np.argsort(ci_window, kind="stable")
                else:
                    scores = eff_mc[None, :] / ci_window[:, None]
                    order = np.argsort(-scores.ravel(), kind="stable")

                if cfg.spatial_vc == "earliest_finish":
                    # Vanilla CarbonScaler without VC spatial awareness: route to EF VC (index tie-break)
                    best_vc = eligible_vcs_idx[0]
                    best_ct = math.inf
                    for v in eligible_vcs_idx:
                        _, _, ct = _schedule_spill_vc(
                            v, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=False
                        )
                        if ct < best_ct - 1e-9:
                            best_ct = ct
                            best_vc = v
                    cand_vcs = [best_vc] + [v for v in eligible_vcs_idx if v != best_vc]
                else:
                    cand_vcs = eligible_vcs_clean

                min_unweighted = float(ci_window.min()) * float(gpus) * runtime
                best_sol = None
                best_vc = -1
                best_c_wgs = math.inf

                for c_idx, v in enumerate(cand_vcs):
                    ok, c_wgs, t_gs, comp_time, u_gs, did_scale = _solve_on_single_vc(
                        vc=v,
                        grid=grid,
                        k0=k0,
                        k1=k1,
                        durs=durs,
                        starts=starts,
                        ci_window=ci_window,
                        order=order,
                        mc=eff_mc,
                        gpus=gpus,
                        runtime=runtime,
                        finite_capacity=cfg.finite_capacity,
                        switching_overhead_s=cfg.switching_overhead_s,
                    )
                    if ok and c_wgs < best_c_wgs - 1e-9:
                        best_c_wgs = c_wgs
                        best_vc = v
                        best_sol = (c_wgs, t_gs, comp_time, u_gs, did_scale)
                        if cfg.spatial_vc == "earliest_finish" or not cfg.finite_capacity:
                            break
                        if c_idx + 1 >= len(cand_vcs) or (
                            best_c_wgs <= float(env.factors[cand_vcs[c_idx + 1]]) * min_unweighted + 1e-6
                        ):
                            break

                if best_sol is not None:
                    c_wgs, t_gs, comp_time, u_gs, did_scale = best_sol
                    if cfg.finite_capacity:
                        grid.rem_gpu_sec[best_vc, k0:k1] = np.maximum(
                            0.0, grid.rem_gpu_sec[best_vc, k0:k1] - u_gs
                        )
                    e_kwh = (t_gs / 3600.0) * kw_per_gpu
                    c_g = (c_wgs / 3600.0) * kw_per_gpu
                    cf_kwh = e_kwh * float(env.factors[best_vc])
                    if did_scale:
                        n_scaled_up += 1
                else:
                    # Congestion spillover past deadline T
                    n_spilled += 1
                    spill_list = eligible_vcs_idx if cfg.spatial_vc == "earliest_finish" else eligible_vcs_clean
                    spill_vc = spill_list[0]
                    best_comp = math.inf
                    for v in spill_list:
                        _, _, ct = _schedule_spill_vc(
                            v, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=False
                        )
                        if ct < best_comp - 1e-9:
                            best_comp = ct
                            spill_vc = v
                    c_wgs, t_gs, comp_time = _schedule_spill_vc(
                        spill_vc, grid, submit, k0, gpus, runtime, cfg.finite_capacity, commit=True
                    )
                    e_kwh = (t_gs / 3600.0) * kw_per_gpu
                    c_g = (c_wgs / 3600.0) * kw_per_gpu
                    cf_kwh = e_kwh * float(env.factors[spill_vc])

        turnaround = max(1e-9, comp_time - submit)
        wait_s = max(0.0, turnaround - runtime)
        if turnaround < runtime - 1e-3:
            n_speedup += 1
        qos = min(1.0, runtime / max(turnaround, runtime))

        if wait_s > 60.0 and has_flexibility:
            n_shifted += 1
            if runtime < 1800.0:
                n_short_shifted += 1

        waits[idx] = wait_s
        qos_sum += qos
        total_carbon_g += c_g
        total_energy_kwh += e_kwh
        weighted_cf_kwh += cf_kwh

    if verify and cfg.finite_capacity:
        min_rem = float(grid.rem_gpu_sec.min())
        if min_rem < -1e-5:
            raise AssertionError(f"VC capacity violated: min remaining GPU-sec = {min_rem}")

    cohort_carbon_kg = total_carbon_g / 1000.0
    avg_cf = weighted_cf_kwh / max(total_energy_kwh, 1e-9)
    avg_ci = (total_carbon_g / max(total_energy_kwh, 1e-9)) / max(avg_cf, 1e-9)
    energy_overhead_pct = 100.0 * (total_energy_kwh - total_baseline_kwh) / max(total_baseline_kwh, 1e-9)

    row = dict(
        jobs=n_jobs,
        cohort_carbon_kg=float(cohort_carbon_kg),
        cohort_energy_kwh=float(total_energy_kwh),
        baseline_energy_kwh=float(total_baseline_kwh),
        energy_overhead_pct=float(energy_overhead_pct),
        mean_qos=float(qos_sum / max(n_jobs, 1)),
        mean_wait_seconds=float(waits.mean()),
        p95_wait_seconds=float(np.percentile(waits, 95)),
        p99_wait_seconds=float(np.percentile(waits, 99)),
        max_wait_seconds=float(waits.max()),
        avg_cf=float(avg_cf),
        avg_ci=float(avg_ci),
        total_defers=int(n_shifted),
        short_defers=int(n_short_shifted),
        scaled_up_jobs=int(n_scaled_up),
        speedup_jobs=int(n_speedup),
        spilled_jobs=int(n_spilled),
    )
    return row, waits
