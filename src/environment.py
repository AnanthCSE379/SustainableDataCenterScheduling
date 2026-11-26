"""Arrival-driven Virtual Cluster (VC) job scheduling environment.

Implements Section II (Eqs. 1-9) of Wang et al., "Multi-Objective Low-Carbon
Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning"
(IEEE Transactions on Smart Grid, Vol. 17, No. 1, Jan. 2026):

- Eq. (1): Job_i = (J_i^{id}, J_i^{at}, J_i^{gpu}, J_i^{L})
- Eq. (2): VC_j  = (VC_j^{id}, VC_j^{num}, VC_j^{CI}), VC_j^{CI} ~ U[1.0, 1.2]
- Eq. (3): S_i   = [J_i^{at}, J_i^{gpu}, J_i^{L}, N_t^{VC_1}, ..., N_t^{VC_J}]
- Eq. (4): A     = {VC_1^{id}, ..., VC_J^{id}} (capacity-feasible VCs; busy VCs
           remain legal and queue jobs in non-preemptive FIFO order)
- Eq. (5)-(7): QoS reward F(R_i^{QoS}) = 1 + J_i^L / (max_k T_{i,k}^{wait} + J_i^L)
- Eq. (8)-(9): Carbon emission R_i^{CE} and G(R_i^{CE}) = 1 / (1 + ln(e + R_i^{CE}))
- Eq. (13): step() returns vector reward (G(R_i^{CE}), F(R_i^{QoS}))
"""

from __future__ import annotations

import copy
import numpy as np

from .data import Carbon, Job, PUESeries, gpu_branch_cost, profile_cost
from .rewards import (
    actual_running_time,
    qos_reward,
    reward_vector,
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
    """Partition cluster nodes into `count` virtual clusters (Eq. 2).

    Ensures at least one VC has enough GPUs for the largest job in the workload,
    splits remaining nodes evenly across the other VCs, and assigns each VC a
    reproducible scaled carbon intensity factor VC_j^{CI} ~ Uniform[1.0, 1.2].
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

    # If even split already fits the largest job, keep all VCs balanced!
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
    """Paper-faithful arrival-driven multi-VC GPU job scheduling simulator.

    Each step assigns one arriving job to a capacity-feasible virtual cluster.
    Inside the chosen VC, the job claims the J_i^{gpu} earliest-available
    distinct GPUs in non-preemptive FIFO order.

    Returns the 2-objective vector reward [G(R_i^{CE}), F(R_i^{QoS})] (Eq. 13).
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
        allow_carbon_wrap: bool = True,
        pue: PUESeries | None = None,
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
        self.allow_carbon_wrap = bool(allow_carbon_wrap)
        self.pue = pue

        if self.power_mode not in ("paper", "trace"):
            raise ValueError(f"unknown power_mode: {self.power_mode}")
        if self.state_mode not in ("paper", "paper_ci"):
            raise ValueError(f"unknown state_mode: {self.state_mode}")
        if self.gpu_power_watts <= 0 or not np.isfinite(self.gpu_power_watts):
            raise ValueError("gpu_power_watts must be positive and finite")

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

        # Precompute initial warm-job occupancy & emissions (identical across resets!)
        self._initial_releases, self._warm_busy, self._warm_energy_kwh, self._warm_carbon_kg = (
            self._build_warm_state()
        )
        self.reset()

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
        self.cursor = 0
        self.steps = 0
        self.time = self.jobs[0].request.submit
        self.releases = [arr.copy() for arr in self._initial_releases]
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
        self.action_counts = np.zeros(self.num_vcs, dtype=np.int64)
        self.carbon_extrapolated = False
        return self.observation()

    @property
    def state_dim(self) -> int:
        return (3 + self.num_vcs) + (1 if self.state_mode == "paper_ci" else 0)

    def observation_scale(self) -> tuple[float, ...]:
        """Static physical scale divisors so neural inputs stay O(1) without altering Eq. (3)."""
        scales = [
            1.0,  # J_i^{at} in days [0, 1)
            float(self.vc_capacities.max()),  # J_i^{gpu}
            1.0,  # J_i^{L} in days
            *[float(c) for c in self.vc_capacities],  # N_t^{VC_j}
        ]
        if self.state_mode == "paper_ci":
            scales.append(500.0)
        return tuple(scales)

    def observation(self) -> np.ndarray:
        """Eq. (3): S_i = [J_i^{at}, J_i^{gpu}, J_i^{L}, N_t^{VC_1}, ..., N_t^{VC_J}]."""
        if self.cursor >= len(self.jobs):
            return np.zeros(self.state_dim, dtype=np.float32)
        job = self.jobs[self.cursor]
        now = self.time
        idle = [float(np.count_nonzero(rel <= now)) for rel in self.releases]
        vec = [
            (job.request.submit - self.start) / 86400.0,
            float(job.gpus),
            job.runtime / 86400.0,
            *idle,
        ]
        if self.state_mode == "paper_ci":
            vec.append(self.carbon.at(now, allow_wrap=self.allow_carbon_wrap))
        return np.asarray(vec, dtype=np.float32)

    def mask(self) -> np.ndarray:
        """Capacity-feasibility action mask bool[J] (Eq. 4).

        Busy VCs remain legal so the agent can queue jobs for lower carbon intensity.
        """
        if self.cursor >= len(self.jobs):
            return np.zeros(self.num_vcs, dtype=bool)
        demand = self.jobs[self.cursor].gpus
        return self.vc_capacities >= demand

    def preview(self, action: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (chosen_slots, branch_starts, branch_ends) without mutating state."""
        action = int(action)
        if not (0 <= action < self.num_vcs) or not self.mask()[action]:
            raise ValueError(
                f"illegal action {action} for job {self.jobs[self.cursor].job_id} "
                f"(demand={self.jobs[self.cursor].gpus}, cap={self.vc_capacities[action] if 0 <= action < self.num_vcs else 'OOB'})"
            )
        job = self.jobs[self.cursor]
        demand = job.gpus
        rel = self.releases[action]
        if demand == 1:
            chosen = np.array([int(np.argmin(rel))], dtype=np.int64)
        else:
            # Stable mergesort preserves exact (release_time, slot_index) FIFO order
            chosen = np.argsort(rel, kind="mergesort")[:demand]
        starts = np.maximum(job.request.submit, rel[chosen])
        ends = starts + job.runtime
        return chosen, starts, ends

    def step(self, action: int):
        """Assign arriving job to virtual cluster `action` (Eq. 4-9, 13).

        Returns:
            next_obs: float32[state_dim]
            vec_reward: float32[2] = [G(R_i^{CE}), F(R_i^{QoS})] (Eq. 13)
            done: bool (True after all jobs on the day are scheduled)
            truncated: bool (always False; full tails are always accounted)
            info: dict with per-job physical metrics and next action_mask
        """
        action = int(action)
        chosen, starts, ends = self.preview(action)
        job = self.jobs[self.cursor]
        req, out = job.request, job.outcome

        # Commit non-preemptive FIFO GPU reservations
        self.releases[action][chosen] = ends
        if float(ends.max()) > self.carbon.end:
            self.carbon_extrapolated = True

        # Record concrete per-GPU placements
        self.routes[req.job_id] = action
        self.starts[req.job_id] = float(starts.min())
        self.ends[req.job_id] = float(ends.max())
        max_wait = float(starts.max() - req.submit)
        self.waits[req.job_id] = max_wait

        slot_nodes_vc = self.slot_nodes[action]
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
            (action, int(s), float(st), float(et))
            for s, st, et in zip(chosen, starts, ends)
        ]

        # Eq. (5)-(7): QoS reward
        j_t = actual_running_time(max_wait, job.runtime)
        r_qos = qos_reward(job.runtime, j_t)
        f_qos = scaled_qos_reward(r_qos)

        # Eq. (8)-(9): Carbon emission & scaled carbon reward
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
            r_ce = base_kg * 1000.0 * float(self.factors[action])
        else:
            energy_kwh, base_g = gpu_branch_cost(
                starts,
                ends,
                self.carbon,
                self.gpu_power_watts,
                allow_wrap=self.allow_carbon_wrap,
                pue=self.pue,
            )
            r_ce = base_g * float(self.factors[action])

        g_ce = scaled_carbon_reward(r_ce)
        vec_r = np.array([g_ce, f_qos], dtype=np.float32)

        self.job_energy_kwh[req.job_id] = energy_kwh
        self.job_carbon_g[req.job_id] = r_ce
        self.job_qos[req.job_id] = r_qos
        self.job_vector_rewards.append([g_ce, f_qos])
        self.cohort_energy_kwh += energy_kwh
        self.cohort_carbon_g += r_ce
        self.action_counts[action] += 1

        self.cursor += 1
        self.steps += 1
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
            self.time = self.jobs[self.cursor].request.submit

        info = dict(
            job_id=req.job_id,
            virtual_cluster=action,
            gpus=job.gpus,
            runtime_seconds=job.runtime,
            wait_seconds=max_wait,
            qos=r_qos,
            carbon_g=r_ce,
            carbon_kg=r_ce / 1000.0,
            energy_kwh=energy_kwh,
            carbon_reward=g_ce,
            qos_reward=f_qos,
            vector_reward=[g_ce, f_qos],
            action_mask=self.mask(),
        )
        return self.observation(), vec_r, done, False, info

    def verify_schedule(self) -> bool:
        """Independently verify non-overlap, capacity, duration, and completeness."""
        if self.cursor != len(self.jobs) or len(self.vc_slot_assignments) != len(self.jobs):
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

        for key, intervals in slot_intervals.items():
            for (s1, e1), (s2, e2) in zip(intervals, intervals[1:]):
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

    def metrics(self) -> dict:
        """Verify completed schedule and return comprehensive metrics."""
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
            cursor=self.cursor,
            steps=self.steps,
            time=self.time,
            releases=[r.copy() for r in self.releases],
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
        )

    def load_state_dict(self, snap: dict) -> None:
        if snap.get("protocol") != PROTOCOL:
            raise ValueError("incompatible environment snapshot protocol")
        self.cursor = int(snap["cursor"])
        self.steps = int(snap["steps"])
        self.time = float(snap["time"])
        self.releases = [np.array(r, dtype=np.float64) for r in snap["releases"]]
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
