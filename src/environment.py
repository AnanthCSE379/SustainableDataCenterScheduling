"""Arrival-driven multi-VC GPU job scheduling environment."""

from __future__ import annotations

import bisect
import copy
import heapq
import numpy as np

from .data import Carbon, Job, PUESeries, gpu_branch_cost, profile_cost
from .rewards import (
    actual_running_time,
    additive_energy_weighted_reward_vector,
    additive_reward_vector,
    qos_reward,
    scaled_carbon_reward,
    scaled_qos_reward,
)

PROTOCOL = "edrl-paper-v1"


def virtual_topology(
    capacity_nodes: int,
    largest_job_gpus: int,
    count: int = 8,
    seed: int = 0,
    gpus_per_node: int = 4,
    node_labels: list[int] | None = None,
) -> dict:
    """Split cluster nodes into virtual clusters with carbon multipliers in [1.0, 1.2].

    Makes sure at least one VC fits the largest job, divides the remaining nodes
    evenly across the rest, and samples one multiplier per VC from Uniform[1.0, 1.2].
    """
    if count < 2:
        raise ValueError("virtual cluster count must be >= 2")
    if gpus_per_node < 1:
        raise ValueError("gpus_per_node must be >= 1")
    min_nodes_for_largest = max(1, int(np.ceil(largest_job_gpus / gpus_per_node)))
    if min_nodes_for_largest > capacity_nodes:
        raise ValueError(
            f"largest job ({largest_job_gpus} GPUs) exceeds cluster capacity "
            f"({capacity_nodes * gpus_per_node} GPUs)"
        )
    if capacity_nodes - min_nodes_for_largest < count - 1:
        raise ValueError("insufficient cluster capacity for requested VC count")

    # Keep all VCs even if the base split already fits the largest job
    base_even = capacity_nodes // count
    if base_even >= min_nodes_for_largest:
        node_counts = [
            base_even + (1 if i < capacity_nodes % count else 0) for i in range(count)
        ]
    else:
        remaining = capacity_nodes - min_nodes_for_largest
        node_counts = [min_nodes_for_largest] + [
            remaining // (count - 1) + (1 if i < remaining % (count - 1) else 0)
            for i in range(count - 1)
        ]

    rng = np.random.default_rng(seed)
    carbon_multipliers = rng.uniform(1.0, 1.2, size=count).tolist()

    top = dict(
        node_counts=node_counts,
        vc_gpus=[n * gpus_per_node for n in node_counts],
        carbon_multipliers=carbon_multipliers,
        gpus_per_node=int(gpus_per_node),
        seed=int(seed),
    )
    if node_labels is not None:
        top["node_labels"] = list(node_labels)
    return top


class SchedulingEnv:
    """Arrival-driven GPU cluster simulator with virtual clusters and optional job deferral.

    Each step routes one arriving job to a VC (or defers it by a chosen horizon)
    and returns a 2-objective vector reward [carbon_reward, qos_reward].
    """

    def __init__(
        self,
        jobs: list[Job],
        carbon: Carbon,
        capacity: int,
        start: float,
        arrivals_end: float | None = None,
        topology: dict | None = None,
        warm_jobs: list[Job] | tuple[Job, ...] = (),
        warm_bindings: dict[int, list[int]] | None = None,
        gpu_power_watts: float = 600.0,
        power_mode: str = "paper",
        state_mode: str = "paper",
        reward_mode: str = "paper",
        defer_horizons: tuple[float, ...] | list[float] = (),
        max_total_defer: float = 21600.0,
        min_defer_runtime: float = 3600.0,
        min_defer_gpu_hours: float = 0.0,
        allow_carbon_wrap: bool = True,
        pue: PUESeries | None = None,
        record_assignments: bool = True,
        vc_backfill: bool = False,
    ):
        self.jobs = sorted(jobs, key=lambda j: (j.request.submit, j.request.job_id))
        if not self.jobs:
            raise ValueError("SchedulingEnv requires at least one job")
        if len({j.request.job_id for j in self.jobs}) != len(self.jobs):
            raise ValueError("duplicate job IDs in cohort")

        self.carbon = carbon
        self.capacity = int(capacity)
        self.start = float(start)
        self.arrivals_end = (
            float(arrivals_end) if arrivals_end is not None else self.start + 86400.0
        )
        self.gpu_power_watts = float(gpu_power_watts)
        self.power_mode = str(power_mode)
        self.state_mode = str(state_mode)
        self.reward_mode = str(reward_mode)
        self.defer_horizons = tuple(float(h) for h in defer_horizons)
        self.max_total_defer = float(max_total_defer)
        self.min_defer_runtime = float(min_defer_runtime)
        self.min_defer_gpu_hours = float(min_defer_gpu_hours)
        self.allow_carbon_wrap = bool(allow_carbon_wrap)
        self.pue = pue
        self.record_assignments = bool(record_assignments)
        self.vc_backfill = bool(vc_backfill)

        if self.power_mode not in ("paper", "trace"):
            raise ValueError(f"unknown power_mode: {self.power_mode}")
        if self.state_mode not in (
            "paper",
            "paper_ci",
            "paper_ci_forecast",
            "paper_ci_window_forecast",
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ):
            raise ValueError(f"unknown state_mode: {self.state_mode}")
        if self.reward_mode not in ("paper", "additive_relative", "additive_energy_weighted"):
            raise ValueError(f"unknown reward_mode: {self.reward_mode}")
        if self.gpu_power_watts <= 0 or not np.isfinite(self.gpu_power_watts):
            raise ValueError("gpu_power_watts must be positive and finite")
        if any(not np.isfinite(h) or h <= 0 for h in self.defer_horizons):
            raise ValueError("defer_horizons must contain positive finite seconds")
        if self.max_total_defer < 0 or not np.isfinite(self.max_total_defer):
            raise ValueError("max_total_defer must be finite and >= 0")
        if self.min_defer_gpu_hours < 0 or not np.isfinite(self.min_defer_gpu_hours):
            raise ValueError("min_defer_gpu_hours must be finite and >= 0")
        self._forecast_horizons = (
            self.defer_horizons
            if self.defer_horizons
            else (900.0, 3600.0, 10800.0, 21600.0)
        )

        self.topology = copy.deepcopy(
            topology
            or dict(
                node_counts=[self.capacity],
                carbon_multipliers=[1.0],
                gpus_per_node=4,
            )
        )
        self.node_counts = tuple(int(n) for n in self.topology["node_counts"])
        self.gpus_per_node = int(self.topology["gpus_per_node"])
        self.factors = np.asarray(self.topology["carbon_multipliers"], dtype=np.float64)
        self.vc_capacities = np.asarray(self.node_counts, dtype=np.int64) * self.gpus_per_node
        self.num_vcs = len(self.node_counts)

        if (
            sum(self.node_counts) != self.capacity
            or any(n < 1 for n in self.node_counts)
            or self.gpus_per_node < 1
            or self.factors.shape != (self.num_vcs,)
            or not np.isfinite(self.factors).all()
            or (self.factors < 1.0).any()
            or (self.factors > 1.2 + 1e-12).any()
        ):
            raise ValueError("invalid VC topology or carbon intensity factors")

        max_vc_cap = int(self.vc_capacities.max())
        for job in self.jobs:
            if not (self.start <= job.request.submit < self.arrivals_end):
                raise ValueError(f"job {job.job_id} arrival outside [start, arrivals_end)")
            if job.runtime <= 0 or not np.isfinite(job.runtime):
                raise ValueError(f"job {job.job_id} has invalid runtime")
            if job.gpus < 1 or job.gpus > max_vc_cap:
                raise ValueError(
                    f"job {job.job_id} requires {job.gpus} GPUs > largest VC ({max_vc_cap})"
                )

        self.warm_jobs = list(warm_jobs)
        self.warm_bindings = dict(warm_bindings or {})

        # Precompute logical node mapping for VC slots
        offsets = np.r_[0, np.cumsum(self.node_counts)]
        self._node_offsets = offsets
        self.slot_nodes = [
            np.repeat(np.arange(offsets[v], offsets[v + 1]), self.gpus_per_node)
            for v in range(self.num_vcs)
        ]

        # Precompute warm occupancy and emissions once (reused on every reset)
        self.avg_vc_factor = float(
            np.sum(self.vc_capacities * self.factors) / max(float(np.sum(self.vc_capacities)), 1.0)
        )
        self._ref_carbon_g = self._build_ref_carbon_g()
        self._window_forecast = self._build_window_forecast_table()
        self._initial_releases, self._warm_busy, self._warm_energy_kwh, self._warm_carbon_kg = (
            self._build_warm_state()
        )
        # Precompute static VC lookups used on every step
        self._vc_caps_list = [int(c) for c in self.vc_capacities]
        self._vc_clean_order = sorted(
            range(self.num_vcs), key=lambda v: (float(self.factors[v]), v)
        )
        # Track the cleanest quarter of VCs (e.g. top 2 of 8) for clean-VC occupancy
        n_clean_vcs = max(1, self.num_vcs // 4)
        self._clean_vc_indices = tuple(self._vc_clean_order[:n_clean_vcs])
        self._is_clean_vc = tuple(v in self._clean_vc_indices for v in range(self.num_vcs))
        self._total_gpus = float(self.vc_capacities.sum())
        self._clean_vc_cap = float(sum(self.vc_capacities[v] for v in self._clean_vc_indices))
        self._track_future_occ = self.state_mode in (
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        )
        self._occ_bin_sec = 300.0  # 5-min exact GPU-second occupancy bins
        self._occ_inv_all = 1.0 / max(self._occ_bin_sec * self._total_gpus, 1.0)
        self._occ_inv_clean = 1.0 / max(self._occ_bin_sec * self._clean_vc_cap, 1.0)
        self._defer_mask_true = np.array(
            [bool(h <= self.max_total_defer + 1e-6) for h in self.defer_horizons],
            dtype=bool,
        )
        self._defer_mask_false = np.zeros(len(self.defer_horizons), dtype=bool)
        self._zero_mask = np.zeros(self.action_dim, dtype=bool)
        init_busy = [0] * self.num_vcs
        init_events: list[tuple[float, int, int]] = []
        for vc in range(self.num_vcs):
            for rel_end in self._initial_releases[vc]:
                if rel_end > self.start:
                    init_busy[vc] += 1
                    init_events.append((float(rel_end), -1, vc))
        heapq.heapify(init_events)
        self._initial_busy_gpus = init_busy
        self._initial_busy_events = init_events
        if self._track_future_occ:
            init_bins = int(round(168.0 * 3600.0 / self._occ_bin_sec))  # 7 days (16 KB)
            self._initial_occ_all = np.zeros(init_bins, dtype=np.float64)
            self._initial_occ_clean = np.zeros(init_bins, dtype=np.float64)
            for vc in range(self.num_vcs):
                rel = self._initial_releases[vc]
                busy_rel = rel[rel > self.start]
                if busy_rel.size:
                    u_ends, cnts = np.unique(busy_rel, return_counts=True)
                    is_clean = self._is_clean_vc[vc]
                    for end_t, cnt in zip(u_ends, cnts):
                        self._initial_occ_all, self._initial_occ_clean = self._add_occ_interval_arrays(
                            self._initial_occ_all,
                            self._initial_occ_clean,
                            self.start,
                            float(end_t),
                            int(cnt),
                            is_clean,
                        )
        else:
            self._initial_occ_all = None
            self._initial_occ_clean = None
        self.reset()

    def clone_empty(self, record_assignments: bool | None = None) -> "SchedulingEnv":
        """Create a reset sibling env sharing read-only precomputed tables (for Pareto sweeps)."""
        clone = object.__new__(SchedulingEnv)
        for attr in (
            "jobs",
            "carbon",
            "capacity",
            "start",
            "arrivals_end",
            "gpu_power_watts",
            "power_mode",
            "state_mode",
            "reward_mode",
            "defer_horizons",
            "max_total_defer",
            "min_defer_runtime",
            "min_defer_gpu_hours",
            "allow_carbon_wrap",
            "pue",
            "vc_backfill",
            "_forecast_horizons",
            "topology",
            "node_counts",
            "gpus_per_node",
            "factors",
            "vc_capacities",
            "num_vcs",
            "warm_jobs",
            "warm_bindings",
            "_node_offsets",
            "slot_nodes",
            "avg_vc_factor",
            "_ref_carbon_g",
            "_window_forecast",
            "_initial_releases",
            "_warm_busy",
            "_warm_energy_kwh",
            "_warm_carbon_kg",
            "_vc_caps_list",
            "_vc_clean_order",
            "_clean_vc_indices",
            "_is_clean_vc",
            "_total_gpus",
            "_clean_vc_cap",
            "_track_future_occ",
            "_occ_bin_sec",
            "_occ_inv_all",
            "_occ_inv_clean",
            "_defer_mask_true",
            "_defer_mask_false",
            "_zero_mask",
            "_initial_busy_gpus",
            "_initial_busy_events",
            "_initial_occ_all",
            "_initial_occ_clean",
        ):
            setattr(clone, attr, getattr(self, attr))
        clone.record_assignments = (
            self.record_assignments
            if record_assignments is None
            else bool(record_assignments)
        )
        clone.reset()
        return clone

    def _build_window_forecast_table(self) -> np.ndarray | None:
        """Precompute per-job [mean_ci_now, delta_win_h0, ...] for window-forecast state modes."""
        if self.state_mode not in (
            "paper_ci_window_forecast",
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ):
            return None
        n = len(self.jobs)
        starts = np.array([j.request.submit for j in self.jobs], dtype=np.float64)
        runtimes = np.array([j.runtime for j in self.jobs], dtype=np.float64)
        hours = runtimes / 3600.0
        base_mean = (
            self.carbon.integrate_hours(
                starts, starts + runtimes, allow_wrap=self.allow_carbon_wrap
            )
            / hours
        )
        denom = np.maximum(base_mean, 1.0)
        out = np.empty((n, 1 + len(self._forecast_horizons)), dtype=np.float32)
        out[:, 0] = base_mean.astype(np.float32)
        for idx, h in enumerate(self._forecast_horizons):
            fut_mean = (
                self.carbon.integrate_hours(
                    starts + h, starts + h + runtimes, allow_wrap=self.allow_carbon_wrap
                )
                / hours
            )
            out[:, 1 + idx] = ((fut_mean - base_mean) / denom).astype(np.float32)
        return out

    def _build_ref_carbon_g(self) -> np.ndarray | None:
        """Precompute immediate average-VC CO2 (g) per job for additive relative rewards."""
        if self.reward_mode not in ("additive_relative", "additive_energy_weighted"):
            return None
        n = len(self.jobs)
        if self.power_mode == "paper":
            ref_starts = np.array([j.request.submit for j in self.jobs], dtype=np.float64)
            ref_ends = ref_starts + np.array([j.runtime for j in self.jobs], dtype=np.float64)
            gpus = np.array([j.gpus for j in self.jobs], dtype=np.float64)
            ci_hours = self.carbon.integrate_hours(
                ref_starts, ref_ends, allow_wrap=self.allow_carbon_wrap
            )
            pue_mult = (
                self.pue.mean_over(ref_starts, ref_ends) if self.pue is not None else 1.0
            )
            kw_per_gpu = self.gpu_power_watts / 1000.0
            return ci_hours * pue_mult * kw_per_gpu * gpus * self.avg_vc_factor

        out_arr = np.empty(n, dtype=np.float64)
        for idx, job in enumerate(self.jobs):
            req, out = job.request, job.outcome
            if out.edges is not None and out.watts is not None:
                _, base_kg = profile_cost(
                    out,
                    self.carbon,
                    float(req.submit),
                    allow_wrap=self.allow_carbon_wrap,
                    pue=self.pue,
                )
                out_arr[idx] = base_kg * 1000.0 * self.avg_vc_factor
            else:
                st = np.full(job.gpus, req.submit, dtype=np.float64)
                _, base_g = gpu_branch_cost(
                    st,
                    st + job.runtime,
                    self.carbon,
                    self.gpu_power_watts,
                    allow_wrap=self.allow_carbon_wrap,
                    pue=self.pue,
                )
                out_arr[idx] = base_g * self.avg_vc_factor
        return out_arr

    def _build_warm_state(self):
        node_ends: dict[int, float] = {}
        labels = self.topology.get("node_labels")
        if labels is not None:
            logical = {node: idx for idx, node in enumerate(labels)}
        else:
            all_warm_nodes = sorted(
                {
                    n
                    for j in self.warm_jobs
                    for n in self.warm_bindings.get(j.job_id, range(j.request.nodes))
                }
            )
            logical = {node: idx for idx, node in enumerate(all_warm_nodes)}

        warm_energy = 0.0
        warm_kg = 0.0
        for job in self.warm_jobs:
            out, req = job.outcome, job.request
            if not (out.original_start < self.start < out.original_end):
                continue
            raw_nodes = self.warm_bindings.get(req.job_id, list(range(req.nodes)))
            mapped = [logical[n] for n in raw_nodes if n in logical]
            for ln in mapped:
                if 0 <= ln < self.capacity:
                    node_ends[ln] = max(node_ends.get(ln, self.start), out.original_end)

            if mapped:
                vc_ids = np.searchsorted(self._node_offsets[1:], mapped, side="right")
                vc_ids = np.clip(vc_ids, 0, self.num_vcs - 1)
                factor = float(np.mean(self.factors[vc_ids]))
            else:
                factor = float(np.mean(self.factors))

            if self.power_mode == "trace" and out.edges is not None and out.watts is not None:
                ekwh, ekg = profile_cost(
                    out,
                    self.carbon,
                    out.original_start,
                    left=self.start - out.original_start,
                    allow_wrap=self.allow_carbon_wrap,
                    pue=self.pue,
                )
                warm_energy += ekwh
                warm_kg += ekg * factor
            else:
                starts = np.full(req.gpus, self.start, dtype=np.float64)
                ends = np.full(req.gpus, out.original_end, dtype=np.float64)
                ekwh, eg = gpu_branch_cost(
                    starts,
                    ends,
                    self.carbon,
                    self.gpu_power_watts,
                    allow_wrap=self.allow_carbon_wrap,
                    pue=self.pue,
                )
                warm_energy += ekwh
                warm_kg += (eg * factor) / 1000.0

        initial_releases = [
            np.array(
                [node_ends.get(int(node), self.start) for node in nodes],
                dtype=np.float64,
            )
            for nodes in self.slot_nodes
        ]
        return initial_releases, node_ends, warm_energy, warm_kg

    def reset(self) -> np.ndarray:
        """Reset cluster GPUs to pre-day warm occupancy and return initial state S_0."""
        self.defer_counts: dict[int, int] = {}
        self.total_defer_actions = 0
        self.cursor = 0
        self.steps = 0
        self.time = float(self.jobs[0].request.submit)
        self.releases = [arr.copy() for arr in self._initial_releases]
        # Sparse per-slot sorted interval bookings [(start, end), ...] for slots with future gaps
        self.slot_bookings: list[dict[int, list[tuple[float, float]]]] = [
            {} for _ in range(self.num_vcs)
        ]
        # Vectorized fast-path mirrors: single-interval booking start (-inf otherwise) and >=2-interval dict
        self._b1_start: list[np.ndarray] = [
            np.full(c, -np.inf, dtype=np.float64) for c in self._vc_caps_list
        ]
        self._multi_bookings: list[dict[int, list[tuple[float, float]]]] = [
            {} for _ in range(self.num_vcs)
        ]
        self._cached_obs_key: tuple[int, float] | None = None
        self._cached_obs: np.ndarray | None = None
        self._busy_gpus: list[int] = list(self._initial_busy_gpus)
        self._busy_events: list[tuple[float, int, int]] = list(self._initial_busy_events)
        self._last_idle_time: float = self.start
        self._busy_heap_valid: bool = True
        if self._track_future_occ:
            assert self._initial_occ_all is not None and self._initial_occ_clean is not None
            self._occ_all: np.ndarray | None = self._initial_occ_all.copy()
            self._occ_clean: np.ndarray | None = self._initial_occ_clean.copy()
        else:
            self._occ_all = None
            self._occ_clean = None
        self.warm_busy = dict(self._warm_busy)
        self.warm_energy_kwh = self._warm_energy_kwh
        self.warm_carbon_kg = self._warm_carbon_kg

        self.routes: dict[int, int] = {}
        self.starts: dict[int, float] = {}
        self.ends: dict[int, float] = {}
        self.waits: dict[int, float] = {}
        self.assignments: dict[int, list[tuple[int, int, float, float]]] = {}
        self.vc_slot_assignments: dict[int, list[tuple[int, int, float, float]]] = {}
        self.job_energy_kwh: dict[int, float] = {}
        self.job_carbon_g: dict[int, float] = {}
        self.job_qos: dict[int, float] = {}
        self.job_vector_rewards: list[list[float]] = []

        self.cohort_energy_kwh = 0.0
        self.cohort_carbon_g = 0.0
        self.action_counts = np.zeros(self.action_dim, dtype=np.int64)
        self.carbon_extrapolated = False
        return self.observation()

    @property
    def action_dim(self) -> int:
        return self.num_vcs + len(self.defer_horizons)

    @property
    def state_dim(self) -> int:
        if self.state_mode == "paper_ci_window_forecast_occ":
            return (3 + self.num_vcs) + 1 + 3 * len(self._forecast_horizons)
        if self.state_mode in (
            "paper_ci_forecast",
            "paper_ci_window_forecast",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ):
            return (3 + self.num_vcs) + 1 + len(self._forecast_horizons)
        return (3 + self.num_vcs) + (1 if self.state_mode == "paper_ci" else 0)

    def observation_scale(self) -> tuple[float, ...]:
        """Fixed divisors to keep state features roughly O(1) for the neural network."""
        vc_scales = (
            [1.0] * self.num_vcs
            if self.state_mode == "paper_ci_window_effective_wait"
            else [float(c) for c in self.vc_capacities]
        )
        scales = [
            1.0,  # arrival time in days [0, 1)
            float(self.vc_capacities.max()),  # job GPU count
            1.0,  # runtime in days
            *vc_scales,  # per-VC idle GPUs or signed load in [-1, 1]
        ]
        if self.state_mode in (
            "paper_ci",
            "paper_ci_forecast",
            "paper_ci_window_forecast",
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ):
            scales.append(500.0)
        if self.state_mode in (
            "paper_ci_forecast",
            "paper_ci_window_forecast",
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ):
            scales.extend([0.25] * len(self._forecast_horizons))  # relative CI deltas / effective scores
        if self.state_mode == "paper_ci_window_forecast_occ":
            # Cluster-wide and clean-VC future occupancy fractions already bounded in [0, 1]
            scales.extend([1.0] * (2 * len(self._forecast_horizons)))
        return tuple(scales)

    def _add_occ_interval_arrays(
        self,
        occ_all: np.ndarray,
        occ_clean: np.ndarray,
        st: float,
        et: float,
        gpus: int,
        is_clean: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accumulate exact GPU-seconds of [st, et) into 5-min cluster & clean-VC bins."""
        rel_s = max(0.0, st - self.start)
        rel_e = max(0.0, et - self.start)
        if rel_e <= rel_s or gpus <= 0:
            return occ_all, occ_clean
        bin_sec = self._occ_bin_sec
        b0 = int(rel_s // bin_sec)
        b1 = int(rel_e // bin_sec)
        if b1 >= occ_all.size:
            new_len = max(b1 + 1, occ_all.size * 2)
            new_all = np.zeros(new_len, dtype=np.float64)
            new_all[: occ_all.size] = occ_all
            occ_all = new_all
            new_clean = np.zeros(new_len, dtype=np.float64)
            new_clean[: occ_clean.size] = occ_clean
            occ_clean = new_clean
        g_f = float(gpus)
        if b0 == b1:
            val = g_f * (rel_e - rel_s)
            occ_all[b0] += val
            if is_clean:
                occ_clean[b0] += val
        else:
            first_val = g_f * ((b0 + 1) * bin_sec - rel_s)
            occ_all[b0] += first_val
            if is_clean:
                occ_clean[b0] += first_val
            if b1 > b0 + 1:
                full_val = g_f * bin_sec
                occ_all[b0 + 1 : b1] += full_val
                if is_clean:
                    occ_clean[b0 + 1 : b1] += full_val
            rem = rel_e - b1 * bin_sec
            if rem > 0.0:
                last_val = g_f * rem
                occ_all[b1] += last_val
                if is_clean:
                    occ_clean[b1] += last_val
        return occ_all, occ_clean

    def _record_occ_commit(self, vc: int, starts: np.ndarray, ends: np.ndarray) -> None:
        """Update O(1) future occupancy bins for committed GPU branches on `vc`."""
        occ_all = self._occ_all
        occ_clean = self._occ_clean
        assert occ_all is not None and occ_clean is not None
        is_clean = self._is_clean_vc[vc]
        n_br = int(starts.size)
        if n_br == 0:
            return
        # Fast path (~99% of jobs): all GPU branches start & end together
        st0 = float(starts[0])
        et0 = float(ends[0])
        if n_br == 1 or (float(starts.min()) == st0 and float(starts.max()) == st0):
            occ_all, occ_clean = self._add_occ_interval_arrays(
                occ_all, occ_clean, st0, et0, n_br, is_clean
            )
        else:
            u_st, cnts = np.unique(starts, return_counts=True)
            runtime = et0 - st0
            for st_u, cnt in zip(u_st, cnts):
                st_f = float(st_u)
                occ_all, occ_clean = self._add_occ_interval_arrays(
                    occ_all, occ_clean, st_f, st_f + runtime, int(cnt), is_clean
                )
        self._occ_all = occ_all
        self._occ_clean = occ_clean

    def _future_occupancy_features(self, now: float) -> list[float]:
        """Return [cluster_occ(now+h)..., clean_vc_occ(now+h)...] in [0, 1] in O(1)."""
        occ_all = self._occ_all
        occ_clean = self._occ_clean
        assert occ_all is not None and occ_clean is not None
        occ_len = occ_all.size
        bin_sec = self._occ_bin_sec
        inv_all = self._occ_inv_all
        inv_clean = self._occ_inv_clean
        base = now - self.start
        clus_vals: list[float] = []
        clean_vals: list[float] = []
        for h in self._forecast_horizons:
            b = int((base + h) // bin_sec)
            if 0 <= b < occ_len:
                c_v = float(occ_all[b]) * inv_all
                cl_v = float(occ_clean[b]) * inv_clean
                clus_vals.append(1.0 if c_v > 1.0 else c_v)
                clean_vals.append(1.0 if cl_v > 1.0 else cl_v)
            else:
                clus_vals.append(0.0)
                clean_vals.append(0.0)
        return clus_vals + clean_vals

    def _idle_gpus_per_vc_bruteforce(self, now: float) -> list[float]:
        """Exact O(N_booked) fallback scan for arbitrary/non-monotonic timestamps."""
        idle_counts: list[float] = []
        for vc in range(self.num_vcs):
            rel = self.releases[vc]
            cnt = int(np.count_nonzero(rel <= now))
            bookings = self.slot_bookings[vc]
            if bookings:
                for s, ivs in bookings.items():
                    if rel[s] > now:
                        # Slot has a future booking; idle now iff no interval covers `now`
                        if not any(iv_s <= now < iv_e for iv_s, iv_e in ivs):
                            cnt += 1
            idle_counts.append(float(cnt))
        return idle_counts

    def _idle_gpus_per_vc(self, now: float) -> list[float]:
        """Count GPUs idle right now on each VC in amortized O(1) via event min-heap."""
        if not self._busy_heap_valid or now < self._last_idle_time:
            return self._idle_gpus_per_vc_bruteforce(now)
        events = self._busy_events
        busy = self._busy_gpus
        while events and events[0][0] <= now:
            _, delta, vc = heapq.heappop(events)
            busy[vc] += delta
        self._last_idle_time = now
        return [float(cap - b) for cap, b in zip(self._vc_caps_list, busy)]

    def _signed_vc_load(self, now: float, job: Job) -> list[float]:
        """Signed per-VC load in [-1, 1]: +free_frac when immediate, -wait/(wait+runtime) when queued."""
        earliest = max(job.request.submit, now)
        idle = self._idle_gpus_per_vc(earliest)
        demand = job.gpus
        runtime = job.runtime
        end_req = earliest + runtime
        denom_rt = max(runtime, 1e-9)
        out: list[float] = []
        for vc in range(self.num_vcs):
            cap = self._vc_caps_list[vc]
            if cap < demand:
                out.append(-1.0)
                continue
            bookings = self.slot_bookings[vc]
            idle_v = idle[vc]
            if not bookings:
                if idle_v >= demand:
                    out.append(idle_v / float(cap))
                    continue
                rel = self.releases[vc]
                kth = (
                    float(rel.min())
                    if demand == 1
                    else float(np.partition(rel, demand - 1)[demand - 1])
                )
                wait = kth - earliest
                out.append(idle_v / float(cap) if wait <= 1e-9 else -wait / (wait + denom_rt))
                continue

            rel = self.releases[vc]
            b1 = self._b1_start[vc]
            multi = self._multi_bookings[vc]
            if idle_v >= demand:
                free_fast = int(np.count_nonzero((rel <= earliest) | (end_req <= b1)))
                if free_fast >= demand:
                    out.append(idle_v / float(cap))
                    continue
                if multi:
                    need = demand - free_fast
                    for s, ivs in multi.items():
                        if rel[s] <= earliest:
                            continue
                        fits = True
                        for iv_s, iv_e in ivs:
                            if iv_e <= earliest:
                                continue
                            if end_req <= iv_s:
                                break
                            fits = False
                            break
                        if fits:
                            need -= 1
                            if need == 0:
                                break
                    if need == 0:
                        out.append(idle_v / float(cap))
                        continue

            starts_all = np.where(end_req <= b1, earliest, np.maximum(earliest, rel))
            if multi:
                for s, ivs in multi.items():
                    if rel[s] > earliest:
                        cand = earliest
                        for iv_s, iv_e in ivs:
                            if iv_e <= cand:
                                continue
                            if cand + runtime <= iv_s:
                                break
                            if iv_e > cand:
                                cand = iv_e
                        starts_all[s] = cand
            kth = (
                float(starts_all.min())
                if demand == 1
                else float(np.partition(starts_all, demand - 1)[demand - 1])
            )
            wait = kth - earliest
            out.append(idle_v / float(cap) if wait <= 1e-9 else -wait / (wait + denom_rt))
        return out

    def observation(self) -> np.ndarray:
        """Build the state vector for the current job."""
        if self.cursor >= len(self.jobs):
            return np.zeros(self.state_dim, dtype=np.float32)
        cache_key = (self.cursor, self.time)
        if self._cached_obs_key == cache_key and self._cached_obs is not None:
            return self._cached_obs.copy()
        job = self.jobs[self.cursor]
        now = self.time
        vc_feats = (
            self._signed_vc_load(now, job)
            if self.state_mode == "paper_ci_window_effective_wait"
            else self._idle_gpus_per_vc(now)
        )
        vec = [
            (job.request.submit - self.start) / 86400.0,
            float(job.gpus),
            job.runtime / 86400.0,
            *vc_feats,
        ]
        if self.state_mode in ("paper_ci", "paper_ci_forecast"):
            ci_now = self.carbon.at(now, allow_wrap=self.allow_carbon_wrap)
            vec.append(ci_now)
            if self.state_mode == "paper_ci_forecast":
                denom = max(ci_now, 1.0)
                for h in self._forecast_horizons:
                    ci_fut = self.carbon.at(now + h, allow_wrap=self.allow_carbon_wrap)
                    vec.append((ci_fut - ci_now) / denom)
        elif self.state_mode in (
            "paper_ci_window_forecast",
            "paper_ci_window_forecast_occ",
            "paper_ci_window_effective",
            "paper_ci_window_effective_wait",
        ):
            if (
                self._window_forecast is not None
                and abs(now - job.request.submit) <= 1e-6
            ):
                wf = self._window_forecast[self.cursor].tolist()
                base_mean = wf[0]
                d_wins = wf[1:]
            else:
                hours = job.runtime / 3600.0
                base_mean = (
                    float(
                        self.carbon.integrate_hours(
                            now, now + job.runtime, allow_wrap=self.allow_carbon_wrap
                        )
                    )
                    / hours
                )
                denom = max(base_mean, 1.0)
                d_wins = []
                for h in self._forecast_horizons:
                    fut_mean = (
                        float(
                            self.carbon.integrate_hours(
                                now + h,
                                now + h + job.runtime,
                                allow_wrap=self.allow_carbon_wrap,
                            )
                        )
                        / hours
                    )
                    d_wins.append((fut_mean - base_mean) / denom)
            vec.append(base_mean)
            if self.state_mode in (
                "paper_ci_window_effective",
                "paper_ci_window_effective_wait",
            ):
                occ_feats = self._future_occupancy_features(now)
                nh = len(self._forecast_horizons)
                for i in range(nh):
                    occ_i = 0.5 * (occ_feats[i] + occ_feats[nh + i])
                    vec.append(d_wins[i] + 0.20 * (occ_i * occ_i))
            else:
                vec.extend(d_wins)
                if self._track_future_occ:
                    vec.extend(self._future_occupancy_features(now))
        obs = np.asarray(vec, dtype=np.float32)
        self._cached_obs_key = cache_key
        self._cached_obs = obs
        return obs.copy()

    def mask(self) -> np.ndarray:
        """Feasibility action mask bool[action_dim].

        Slots 0..num_vcs-1: capacity-feasible VCs (busy VCs remain legal).
        Slots num_vcs..action_dim-1: single-step DEFER horizons legal when
        job.runtime >= min_defer_runtime and h <= max_total_defer.
        """
        if self.cursor >= len(self.jobs):
            return self._zero_mask.copy()
        job = self.jobs[self.cursor]
        vc_mask = self.vc_capacities >= job.gpus
        if not self.defer_horizons:
            return vc_mask
        can_defer = job.runtime >= self.min_defer_runtime
        if can_defer and self.min_defer_gpu_hours > 0.0:
            can_defer = (float(job.gpus) * (float(job.runtime) / 3600.0)) >= self.min_defer_gpu_hours
        defer_mask = self._defer_mask_true if can_defer else self._defer_mask_false
        return np.concatenate((vc_mask, defer_mask))

    @staticmethod
    def _earliest_gap_start(
        ivs: list[tuple[float, float]], earliest_allowed: float, runtime: float
    ) -> float:
        """Find earliest start >= earliest_allowed fitting [cand, cand + runtime] without overlap."""
        cand = earliest_allowed
        for iv_s, iv_e in ivs:
            if iv_e <= cand:
                continue
            if cand + runtime <= iv_s:
                break
            if iv_e > cand:
                cand = iv_e
        return cand

    def _preview_vc(
        self, vc: int, earliest_allowed: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (chosen_slots, branch_starts, branch_ends) on `vc` for start >= earliest_allowed."""
        job = self.jobs[self.cursor]
        demand = job.gpus
        runtime = job.runtime
        rel = self.releases[vc]
        bookings = self.slot_bookings[vc]

        def _slot_starts(cand_t: float) -> np.ndarray:
            if not bookings:
                return np.maximum(cand_t, rel)
            end_req = cand_t + runtime
            starts_arr = np.where(
                end_req <= self._b1_start[vc],
                cand_t,
                np.maximum(cand_t, rel),
            )
            multi = self._multi_bookings[vc]
            if multi:
                for s, ivs in multi.items():
                    if rel[s] > cand_t:
                        c = cand_t
                        for iv_s, iv_e in ivs:
                            if iv_e <= c:
                                continue
                            if c + runtime <= iv_s:
                                break
                            if iv_e > c:
                                c = iv_e
                        starts_arr[s] = c
            return starts_arr

        if self.vc_backfill and demand > 1:
            cand = earliest_allowed
            while True:
                starts_all = _slot_starts(cand)
                chosen = np.argsort(starts_all, kind="mergesort")[:demand]
                t_sync = float(starts_all[chosen].max())
                if t_sync <= cand + 1e-9 or not bookings:
                    starts = np.full(demand, t_sync, dtype=np.float64)
                    return chosen, starts, starts + runtime
                # Ensure every chosen slot is also clear across [t_sync, t_sync + runtime]
                end_sync = t_sync + runtime
                ok = True
                for s_raw in chosen:
                    s = int(s_raw)
                    if s in bookings:
                        for iv_s, iv_e in bookings[s]:
                            if iv_e <= t_sync + 1e-9:
                                continue
                            if iv_s < end_sync - 1e-9:
                                ok = False
                                break
                        if not ok:
                            break
                if ok:
                    starts = np.full(demand, t_sync, dtype=np.float64)
                    return chosen, starts, starts + runtime
                cand = t_sync

        starts_all = _slot_starts(earliest_allowed)
        if demand == 1:
            chosen = np.array([int(np.argmin(starts_all))], dtype=np.int64)
        else:
            chosen = np.argsort(starts_all, kind="mergesort")[:demand]
        starts = starts_all[chosen]
        return chosen, starts, starts + runtime

    def preview(self, action: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (chosen_slots, branch_starts, branch_ends) for a VC action without mutating state."""
        action = int(action)
        if not (0 <= action < self.num_vcs) or not self.mask()[action]:
            raise ValueError(
                f"illegal VC action {action} for job {self.jobs[self.cursor].job_id} "
                f"(demand={self.jobs[self.cursor].gpus}, cap={self.vc_capacities[action] if 0 <= action < self.num_vcs else 'OOB'})"
            )
        job = self.jobs[self.cursor]
        earliest_allowed = max(job.request.submit, self.time)
        return self._preview_vc(action, earliest_allowed)

    def preview_defer(self, action: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """Return (best_vc, chosen_slots, branch_starts, branch_ends) for a single-step DEFER action.

        Selects the capacity-feasible VC with earliest start >= submit + horizon,
        breaking ties by lowest VC carbon multiplier (Cleanest-Idle-at-(t + h)).
        """
        action = int(action)
        if not (self.num_vcs <= action < self.action_dim) or not self.mask()[action]:
            raise ValueError(f"illegal DEFER action {action} for job {self.jobs[self.cursor].job_id}")
        job = self.jobs[self.cursor]
        horizon = self.defer_horizons[action - self.num_vcs]
        earliest = max(job.request.submit, self.time) + horizon

        earliest_r = round(float(earliest), 6)
        best_key = None
        best_res = None
        for vc in self._vc_clean_order:
            if self.vc_capacities[vc] < job.gpus:
                continue
            chosen, starts, ends = self._preview_vc(vc, earliest)
            # Round start times to 1e-6 so floating-point noise never breaks clean-VC ties
            s_max_r = round(float(starts.max()), 6)
            if s_max_r <= earliest_r:
                # Starts right at target time on the cleanest feasible VC
                return (vc, chosen, starts, ends)
            key = (
                s_max_r,
                round(float(starts.mean()), 6),
                float(self.factors[vc]),
                vc,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_res = (vc, chosen, starts, ends)
        assert best_res is not None
        return best_res

    def _commit_slots(
        self,
        vc: int,
        chosen: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        now: float,
    ) -> None:
        """Commit non-overlapping [start, end] bookings onto `vc`, preserving usable gaps."""
        rel = self.releases[vc]
        bookings = self.slot_bookings[vc]
        b1 = self._b1_start[vc]
        multi = self._multi_bookings[vc]
        heap_valid = self._busy_heap_valid
        last_t = self._last_idle_time
        busy = self._busy_gpus
        events = self._busy_events
        heappush = heapq.heappush
        for s_raw, st_raw, et_raw in zip(chosen, starts, ends):
            s = int(s_raw)
            st = float(st_raw)
            et = float(et_raw)
            if heap_valid:
                if st <= last_t < et:
                    busy[vc] += 1
                    heappush(events, (et, -1, vc))
                elif st > last_t:
                    heappush(events, (st, 1, vc))
                    heappush(events, (et, -1, vc))
            if s in bookings:
                ivs = bookings[s]
                bisect.insort(ivs, (st, et))
                # Prune completed past intervals and merge touching intervals
                merged: list[tuple[float, float]] = []
                for iv_s, iv_e in ivs:
                    if iv_e <= now + 1e-9:
                        continue
                    if merged and merged[-1][1] >= iv_s - 1e-9:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], iv_e))
                    else:
                        merged.append((iv_s, iv_e))
                if not merged:
                    del bookings[s]
                    b1[s] = -np.inf
                    multi.pop(s, None)
                    rel[s] = max(float(rel[s]), et)
                elif len(merged) == 1 and merged[0][0] <= now + 1e-9:
                    del bookings[s]
                    b1[s] = -np.inf
                    multi.pop(s, None)
                    rel[s] = merged[0][1]
                else:
                    bookings[s] = merged
                    rel[s] = merged[-1][1]
                    if len(merged) == 1:
                        b1[s] = merged[0][0]
                        multi.pop(s, None)
                    else:
                        b1[s] = -np.inf
                        multi[s] = merged
            else:
                cur_rel = float(rel[s])
                if st > max(now, cur_rel) + 1e-9:
                    ivs = []
                    if cur_rel > now + 1e-9:
                        ivs.append((now, cur_rel))
                    ivs.append((st, et))
                    bookings[s] = ivs
                    rel[s] = et
                    if len(ivs) == 1:
                        b1[s] = ivs[0][0]
                        multi.pop(s, None)
                    else:
                        b1[s] = -np.inf
                        multi[s] = ivs
                else:
                    rel[s] = max(cur_rel, et)
        if self._track_future_occ:
            self._record_occ_commit(vc, starts, ends)
        self._cached_obs_key = None
        self._cached_obs = None

    def step(self, action: int):
        """Schedule the current job immediately on a VC or defer it by one horizon."""
        action = int(action)
        if not (0 <= action < self.action_dim) or not self.mask()[action]:
            raise ValueError(f"illegal action {action} for job {self.jobs[self.cursor].job_id}")

        job_idx = self.cursor
        job = self.jobs[job_idx]
        req, out = job.request, job.outcome
        now = self.time

        is_deferred = action >= self.num_vcs
        defer_horizon = 0.0
        if is_deferred:
            defer_horizon = self.defer_horizons[action - self.num_vcs]
            vc_id, chosen, starts, ends = self.preview_defer(action)
            self.defer_counts[req.job_id] = self.defer_counts.get(req.job_id, 0) + 1
            self.total_defer_actions += 1
        else:
            vc_id = action
            chosen, starts, ends = self.preview(action)

        # Commit non-preemptive GPU reservations (preserving earlier gaps when deferred)
        self._commit_slots(vc_id, chosen, starts, ends, now)
        if float(ends.max()) > self.carbon.end:
            self.carbon_extrapolated = True

        # Record per-GPU placements (wait is measured from original submit time)
        self.routes[req.job_id] = vc_id
        self.starts[req.job_id] = float(starts.min())
        self.ends[req.job_id] = float(ends.max())
        max_wait = float(starts.max() - req.submit)
        self.waits[req.job_id] = max_wait

        if self.record_assignments:
            slot_nodes_vc = self.slot_nodes[vc_id]
            self.assignments[req.job_id] = [
                (
                    int(slot_nodes_vc[s]),
                    int(s % self.gpus_per_node),
                    float(st),
                    float(et),
                )
                for s, st, et in zip(chosen, starts, ends)
            ]
            self.vc_slot_assignments[req.job_id] = [
                (vc_id, int(s), float(st), float(et))
                for s, st, et in zip(chosen, starts, ends)
            ]

        # Eq. (5)-(6): exact paper QoS (always tracked for evaluation)
        j_t = actual_running_time(max_wait, job.runtime)
        r_qos = qos_reward(job.runtime, j_t)

        # Eq. (8): exact carbon emission
        if self.power_mode == "trace" and out.edges is not None and out.watts is not None:
            unique_starts, counts = np.unique(starts, return_counts=True)
            energy_kwh = 0.0
            base_kg = 0.0
            n_branches = float(len(starts))
            for st, cnt in zip(unique_starts, counts):
                ekwh, ekg = profile_cost(
                    out,
                    self.carbon,
                    float(st),
                    allow_wrap=self.allow_carbon_wrap,
                    pue=self.pue,
                )
                frac = float(cnt) / n_branches
                energy_kwh += ekwh * frac
                base_kg += ekg * frac
            r_ce = base_kg * 1000.0 * float(self.factors[vc_id])
        else:
            energy_kwh, base_g = gpu_branch_cost(
                starts,
                ends,
                self.carbon,
                self.gpu_power_watts,
                allow_wrap=self.allow_carbon_wrap,
                pue=self.pue,
            )
            r_ce = base_g * float(self.factors[vc_id])

        # Compute 2-objective vector reward (paper Eq. 7/9, additive_relative, or additive_energy_weighted)
        if self.reward_mode == "additive_relative":
            assert self._ref_carbon_g is not None
            vec64 = additive_reward_vector(r_ce, float(self._ref_carbon_g[job_idx]), r_qos)
            r_c_out, r_q_out = float(vec64[0]), float(vec64[1])
            vec_r = vec64.astype(np.float32)
        elif self.reward_mode == "additive_energy_weighted":
            assert self._ref_carbon_g is not None
            gpu_hours = float(job.gpus) * (float(job.runtime) / 3600.0)
            vec64 = additive_energy_weighted_reward_vector(
                r_ce, float(self._ref_carbon_g[job_idx]), r_qos, gpu_hours
            )
            r_c_out, r_q_out = float(vec64[0]), float(vec64[1])
            vec_r = vec64.astype(np.float32)
        else:
            r_c_out = scaled_carbon_reward(r_ce)
            r_q_out = scaled_qos_reward(r_qos)
            vec_r = np.array([r_c_out, r_q_out], dtype=np.float32)

        self.job_energy_kwh[req.job_id] = energy_kwh
        self.job_carbon_g[req.job_id] = r_ce
        self.job_qos[req.job_id] = r_qos
        self.job_vector_rewards.append([r_c_out, r_q_out])
        self.cohort_energy_kwh += energy_kwh
        self.cohort_carbon_g += r_ce
        self.action_counts[action] += 1

        self.steps += 1
        self.cursor += 1
        done = self.cursor >= len(self.jobs)
        if done:
            max_end = max(
                [
                    self.arrivals_end,
                    *self.ends.values(),
                    *[j.outcome.original_end for j in self.warm_jobs],
                ]
            )
            self.time = float(max_end)
        else:
            self.time = float(self.jobs[self.cursor].request.submit)

        info = dict(
            job_id=req.job_id,
            deferred=is_deferred,
            defer_horizon=defer_horizon,
            defer_count=self.defer_counts.get(req.job_id, 0),
            virtual_cluster=vc_id,
            gpus=job.gpus,
            runtime_seconds=job.runtime,
            wait_seconds=max_wait,
            qos=r_qos,
            carbon_g=r_ce,
            carbon_kg=r_ce / 1000.0,
            energy_kwh=energy_kwh,
            carbon_reward=r_c_out,
            qos_reward=r_q_out,
            vector_reward=[r_c_out, r_q_out],
            action_mask=self.mask(),
        )
        return self.observation(), vec_r, done, False, info

    def verify_schedule(self, check_fifo: bool | None = None) -> bool:
        """Independently verify non-overlap, capacity, duration, and completeness."""
        if (
            self.cursor != len(self.jobs)
            or len(self.vc_slot_assignments) != len(self.jobs)
        ):
            raise ValueError("incomplete schedule: not all jobs scheduled")

        slot_intervals: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for vc in range(self.num_vcs):
            for slot, rel_end in enumerate(self._initial_releases[vc]):
                if rel_end > self.start:
                    slot_intervals[(vc, slot)] = [(self.start, float(rel_end))]

        for job in self.jobs:
            jid = job.job_id
            branches = self.vc_slot_assignments.get(jid)
            if not branches or len(branches) != job.gpus:
                raise ValueError(f"job {jid}: missing or wrong branch count")
            vc = self.routes[jid]
            used_slots = set()
            for b_vc, slot, st, et in branches:
                if b_vc != vc or not (0 <= slot < self.vc_capacities[vc]):
                    raise ValueError(f"job {jid}: invalid VC/slot assignment")
                if slot in used_slots:
                    raise ValueError(f"job {jid}: duplicate GPU slot in same job")
                used_slots.add(slot)
                if st < job.submit - 1e-9:
                    raise ValueError(f"job {jid}: started before submission")
                if abs((et - st) - job.runtime) > 1e-6:
                    raise ValueError(f"job {jid}: branch duration mismatch")
                slot_intervals.setdefault((vc, slot), []).append((st, et))

        enforce_fifo = (
            (not self.defer_horizons and not self.vc_backfill)
            if check_fifo is None
            else bool(check_fifo)
        )
        for key, intervals in slot_intervals.items():
            ordered = intervals if enforce_fifo else sorted(intervals)
            for (_, e1), (s2, _) in zip(ordered, ordered[1:]):
                if e1 > s2 + 1e-9:
                    raise ValueError(f"GPU overlap or FIFO violation on VC/slot {key}")
        return True

    def schedule_records(self) -> list[dict]:
        """Return concrete per-job scheduling table for export/inspection."""
        records = []
        for job in self.jobs:
            jid = job.job_id
            if jid not in self.routes:
                continue
            branches = self.vc_slot_assignments[jid]
            records.append(
                dict(
                    job_id=jid,
                    vc_id=self.routes[jid],
                    gpus=job.gpus,
                    submit_utc=job.submit,
                    submit_hour=(job.submit - self.start) / 3600.0,
                    start_min_utc=self.starts[jid],
                    start_max_utc=max(b[2] for b in branches),
                    end_max_utc=self.ends[jid],
                    wait_seconds=self.waits[jid],
                    runtime_seconds=job.runtime,
                    qos=self.job_qos[jid],
                    carbon_g=self.job_carbon_g[jid],
                    carbon_kg=self.job_carbon_g[jid] / 1000.0,
                    energy_kwh=self.job_energy_kwh[jid],
                )
            )
        return records

    def running_gpu_profile(
        self, hours: float = 36.0, bin_minutes: int = 30
    ) -> dict[str, np.ndarray]:
        """Compute running GPU count and carbon intensity over `hours` (for Fig. 5)."""
        step_s = bin_minutes * 60.0
        n_bins = int(round(hours * 3600.0 / step_s))
        edges = self.start + np.arange(n_bins + 1, dtype=np.float64) * step_s
        midpoints = edges[:-1] + 0.5 * step_s

        # Event sweep for exact time-averaged running GPUs per bin
        starts_list = []
        ends_list = []
        for vc in range(self.num_vcs):
            for rel_end in self._initial_releases[vc]:
                if rel_end > self.start:
                    starts_list.append(self.start)
                    ends_list.append(float(rel_end))
        for branches in self.vc_slot_assignments.values():
            for _, _, st, et in branches:
                starts_list.append(st)
                ends_list.append(et)

        if not starts_list:
            running = np.zeros(n_bins, dtype=np.float64)
        else:
            st_arr = np.asarray(starts_list, dtype=np.float64)
            et_arr = np.asarray(ends_list, dtype=np.float64)
            times, inv = np.unique(np.r_[st_arr, et_arr], return_inverse=True)
            weights = np.r_[np.ones(len(st_arr)), -np.ones(len(et_arr))]
            changes = np.bincount(inv, weights=weights)
            occ = np.cumsum(changes)
            integral = np.r_[0.0, np.cumsum(occ[:-1] * np.diff(times))]
            idx = np.searchsorted(times, edges, side="right") - 1
            safe = np.maximum(idx, 0)
            vals = np.where(idx < 0, 0.0, integral[safe] + occ[safe] * (edges - times[safe]))
            running = np.maximum(0.0, np.diff(vals) / step_s)

        ci = np.array(
            [self.carbon.at(t, allow_wrap=self.allow_carbon_wrap) for t in midpoints],
            dtype=np.float64,
        )
        return dict(
            hours=(midpoints - self.start) / 3600.0,
            timestamps=midpoints,
            running_gpus=running,
            carbon_intensity=ci,
        )

    def metrics(self, verify: bool | None = None) -> dict:
        """Verify the finished schedule (when enabled) and return summary metrics."""
        if self.record_assignments if verify is None else verify:
            self.verify_schedule()
        waits = np.array([self.waits[j.job_id] for j in self.jobs], dtype=np.float64)
        qoses = np.array([self.job_qos[j.job_id] for j in self.jobs], dtype=np.float64)
        carbons_g = np.array(
            [self.job_carbon_g[j.job_id] for j in self.jobs], dtype=np.float64
        )
        vec_rewards = np.asarray(self.job_vector_rewards, dtype=np.float64)
        cohort_carbon_kg = float(self.cohort_carbon_g / 1000.0)
        total_carbon_kg = cohort_carbon_kg + self.warm_carbon_kg
        horizon_s = max(self.time - self.start, 1.0)
        gpu_work_s = sum(j.gpus * j.runtime for j in self.jobs)

        return dict(
            protocol=PROTOCOL,
            jobs=len(self.jobs),
            completed=len(self.jobs),
            unfinished=0,
            cohort_carbon_kg=cohort_carbon_kg,
            warm_carbon_kg=float(self.warm_carbon_kg),
            total_carbon_kg=float(total_carbon_kg),
            mean_carbon_g=float(carbons_g.mean()),
            cohort_energy_kwh=float(self.cohort_energy_kwh),
            total_energy_kwh=float(self.cohort_energy_kwh + self.warm_energy_kwh),
            mean_qos=float(qoses.mean()),
            min_qos=float(qoses.min()),
            mean_wait_seconds=float(waits.mean()),
            p95_wait_seconds=float(np.quantile(waits, 0.95)),
            mean_carbon_reward=float(vec_rewards[:, 0].mean()),
            mean_qos_reward=float(vec_rewards[:, 1].mean()),
            action_counts=self.action_counts.tolist(),
            deferred_jobs=len(self.defer_counts),
            total_defer_actions=int(self.total_defer_actions),
            defer_horizons=list(self.defer_horizons),
            vc_gpus=self.vc_capacities.tolist(),
            carbon_multipliers=self.factors.tolist(),
            makespan_hours=float(horizon_s / 3600.0),
            gpu_utilization=float(gpu_work_s / (float(self.vc_capacities.sum()) * horizon_s)),
            carbon_extrapolated=self.carbon_extrapolated,
        )

    def state_dict(self) -> dict:
        """Compact snapshot of mutable episode state for checkpoint/resume."""
        return dict(
            protocol=PROTOCOL,
            defer_counts=dict(self.defer_counts),
            total_defer_actions=self.total_defer_actions,
            cursor=self.cursor,
            steps=self.steps,
            time=self.time,
            releases=[r.copy() for r in self.releases],
            slot_bookings=copy.deepcopy(self.slot_bookings),
            routes=dict(self.routes),
            starts=dict(self.starts),
            ends=dict(self.ends),
            waits=dict(self.waits),
            assignments=copy.deepcopy(self.assignments),
            vc_slot_assignments=copy.deepcopy(self.vc_slot_assignments),
            job_energy_kwh=dict(self.job_energy_kwh),
            job_carbon_g=dict(self.job_carbon_g),
            job_qos=dict(self.job_qos),
            job_vector_rewards=copy.deepcopy(self.job_vector_rewards),
            cohort_energy_kwh=self.cohort_energy_kwh,
            cohort_carbon_g=self.cohort_carbon_g,
            action_counts=self.action_counts.copy(),
            carbon_extrapolated=self.carbon_extrapolated,
            occ_all=self._occ_all.copy() if self._occ_all is not None else None,
            occ_clean=self._occ_clean.copy() if self._occ_clean is not None else None,
        )

    def load_state_dict(self, snap: dict) -> None:
        if snap.get("protocol") != PROTOCOL:
            raise ValueError("incompatible environment snapshot protocol")
        self.cursor = int(snap["cursor"])
        self.defer_counts = dict(snap.get("defer_counts", {}))
        self.total_defer_actions = int(snap.get("total_defer_actions", 0))
        self.steps = int(snap["steps"])
        self.time = float(snap["time"])
        self.releases = [np.array(r, dtype=np.float64) for r in snap["releases"]]
        self.slot_bookings = copy.deepcopy(
            snap.get("slot_bookings", [{} for _ in range(self.num_vcs)])
        )
        self._b1_start = [np.full(c, -np.inf, dtype=np.float64) for c in self._vc_caps_list]
        self._multi_bookings = [{} for _ in range(self.num_vcs)]
        for vc, bdict in enumerate(self.slot_bookings):
            for s, ivs in bdict.items():
                if len(ivs) == 1:
                    self._b1_start[vc][int(s)] = float(ivs[0][0])
                elif len(ivs) >= 2:
                    self._multi_bookings[vc][int(s)] = ivs
        self._cached_obs_key = None
        self._cached_obs = None
        self.routes = dict(snap["routes"])
        self.starts = dict(snap["starts"])
        self.ends = dict(snap["ends"])
        self.waits = dict(snap["waits"])
        self.assignments = copy.deepcopy(snap["assignments"])
        self.vc_slot_assignments = copy.deepcopy(snap["vc_slot_assignments"])
        self.job_energy_kwh = dict(snap["job_energy_kwh"])
        self.job_carbon_g = dict(snap["job_carbon_g"])
        self.job_qos = dict(snap["job_qos"])
        self.job_vector_rewards = copy.deepcopy(snap["job_vector_rewards"])
        self.cohort_energy_kwh = float(snap["cohort_energy_kwh"])
        self.cohort_carbon_g = float(snap["cohort_carbon_g"])
        self.action_counts = np.array(snap["action_counts"], dtype=np.int64)
        self.carbon_extrapolated = bool(snap["carbon_extrapolated"])
        self._busy_heap_valid = False
        if self._track_future_occ:
            if snap.get("occ_all") is not None and snap.get("occ_clean") is not None:
                self._occ_all = np.array(snap["occ_all"], dtype=np.float64)
                self._occ_clean = np.array(snap["occ_clean"], dtype=np.float64)
            else:
                assert self._initial_occ_all is not None and self._initial_occ_clean is not None
                occ_all = self._initial_occ_all.copy()
                occ_clean = self._initial_occ_clean.copy()
                for branches in self.vc_slot_assignments.values():
                    for b_vc, _, b_st, b_et in branches:
                        occ_all, occ_clean = self._add_occ_interval_arrays(
                            occ_all, occ_clean, b_st, b_et, 1, self._is_clean_vc[b_vc]
                        )
                self._occ_all = occ_all
                self._occ_clean = occ_clean
