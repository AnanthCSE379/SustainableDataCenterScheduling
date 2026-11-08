"""Arrival-driven VC routing with FIFO GPU reservations.

Recorded duration is a KNOWN-LENGTH simulation input. Future power and carbon
settle per-job rewards but never enter observations. There is no minute clock.
V4 retains additive rewards/service masks and adds centered learning feedback
plus a reservation-pressure potential. The original paper reward is legacy-only.

One action is a zero-based virtual-cluster (VC) index. Every legal action routes
exactly one arrival; it cannot hold, reject or reorder jobs. Absolute timestamps
are UTC Unix seconds; observation durations are converted to days before the
network applies the static scales. See docs/code_guide.md for all indices/keys.
"""

import copy
import heapq
import numpy as np
from .data import profile_cost
from .rewards import (
    components as reward_components,
    scalarize,
    learning_components,
    reservation_potential,
    potential_difference,
)

PROTOCOL = "paper-vc-v4"


# CORE: scheduling environment
class SchedulingEnv:
    """Arrival-driven, known-length simulation with deterministic FIFO reservations.

    Constructor inputs:
        jobs: this submitted cohort; sorted by (submission, job_id).
        carbon: Carbon series covering execution and permitted draining.
        capacity: physical-node count, NOT GPU count.
        start/arrivals_end/deadline: UTC seconds. Arrivals lie in [start, arrivals_end);
            every simulated branch must finish by deadline.
        topology: VC sizes, GPU slots per node, factors and frozen reward settings.
        warm_jobs/warm_bindings: already-running historical work and original nodes.
        weights: [carbon_weight, qos_weight] for reported scalar rewards.

    Important mutable records (kept stable for checkpoint compatibility):
        slots[vc]: min-heap of (release_utc_seconds, vc_local_slot_index).
        slot_nodes[vc][slot]: corresponding zero-based logical node index.
        assignments[job_id]: [(logical_node, node_local_gpu, start, end), ...].
        routes[job_id]: selected VC index; starts/ends are first/last branch times.
        reward_components: raw business [carbon, QoS] components, one row per job.
        learning_reward_components: separately centered components for replay.
        shaping_rewards: shared scalar potential-difference terms for replay.

    Branches of one job may start separately, as in the paper mechanism. This
    is not a validated gang/MPI execution model for real M100 deployment.
    """

    # CORE: apply one routing decision and return its reward
    def step(self, action):
        """Route one job and return (next_state, learning_reward, done, truncated, info).

        done means every cohort job is reserved and its FULL tail is accounted.
        truncated means a branch would exceed coverage; that job is not committed
        and metrics() must reject the case.

        info includes raw/centered reward components, shaping and reference cost,
        actual carbon/QoS, service status, job/VC IDs and the NEXT action mask.
        """
        # 1. Check legality and complete-tail coverage BEFORE changing reservations.
        plan = self.preview(action)
        potential_before = self.potential()
        decision = self.service_decision() if self.service_enabled else None
        job = self.jobs[self.cursor]
        request, outcome = job.request, job.outcome
        if max(end for _, _, end in plan) > self.deadline:
            self.truncated = True
            return (
                self.observation(),
                0.0,
                False,
                True,
                dict(
                    action_mask=self.mask(),
                    job_id=request.job_id,
                    reason="complete execution tail lacks allowed carbon coverage",
                ),
            )
        for _ in plan:
            heapq.heappop(self.slots[action])
        # 2. Commit the selected branch reservations and concrete node/GPU mapping.
        for slot, _, end in plan:
            heapq.heappush(self.slots[action], (end, slot))
        self.routes[request.job_id] = int(action)
        self.assignments[request.job_id] = [
            (int(self.slot_nodes[action][slot]), slot % self.gpus_per_node, start, end)
            for slot, start, end in plan
        ]
        self.starts[request.job_id] = min(start for _, start, _ in plan)
        self.ends[request.job_id] = max(end for _, _, end in plan)
        # Keep the identified job-power profile. Divide it equally among GPU
        # branches when their start times differ; total execution energy stays fixed.
        counts = {}
        for _, start, _ in plan:
            counts[start] = counts.get(start, 0) + 1
        energy_kwh = emissions_kg = 0.0
        for start, count in counts.items():
            branch_energy_kwh, branch_emissions_kg = profile_cost(
                outcome, self.carbon, start
            )
            energy_kwh += branch_energy_kwh * count / len(plan)
            emissions_kg += (
                branch_emissions_kg * count / len(plan) * self.factors[action]
            )
        self._account(energy_kwh, emissions_kg, outcome.quality)
        # 3. Keep physical/business utility separate from all learning adjustments.

        # IMPORTANT
        qos = outcome.runtime / (self.ends[request.job_id] - request.submit)
        paper_components = reward_components(emissions_kg, qos, "paper")
        objective_components = reward_components(
            emissions_kg, qos, self.reward_mode, self.carbon_scale_kg
        )
        reference_kg = (
            profile_cost(outcome, self.carbon, request.submit)[1]
            * float(np.mean(self.factors))
            if self.reward_centering
            else 0.0
        )
        centered_components = learning_components(
            objective_components,
            reference_kg,
            self.carbon_scale_kg,
            self.reward_centering,
        )
        (
            self.job_energy[request.job_id],
            self.job_emissions[request.job_id],
            self.job_qos[request.job_id],
        ) = (energy_kwh, emissions_kg, qos)
        self.reward_components.append(objective_components.tolist())
        self.paper_reward_components.append(paper_components.tolist())
        self.learning_reward_components.append(centered_components.tolist())
        self.reference_carbon_kg.append(reference_kg)
        service = dict(
            enabled=self.service_enabled,
            fallback=False,
            violation=False,
            wait_seconds=self.ends[request.job_id] - request.submit - outcome.runtime,
            allowed_wait_seconds=None,
            excess_wait_seconds=0.0,
        )
        if decision is not None:
            # Fallback is an explicit observed limitation, not a fabricated SLA pass.
            excess = max(0.0, service["wait_seconds"] - decision["allowed_wait"])
            if excess <= 1e-9:
                excess = 0.0
            service.update(
                fallback=decision["fallback"],
                violation=excess > 0,
                allowed_wait_seconds=decision["allowed_wait"],
                excess_wait_seconds=excess,
            )
            if excess:
                self.service_violation_excess[request.job_id] = excess
            if decision["fallback"]:
                self.service_fallback_job_ids.append(request.job_id)
            self.service_restricted_decisions += int(
                np.count_nonzero(decision["mask"])
                < np.count_nonzero(decision["capacity"])
            )
        self.action_counts[action] += 1
        self.cursor += 1
        self.steps += 1
        self._decision_cache = None
        done = self.cursor == len(self.jobs)
        # 4. Advance to the next arrival, or drain all recorded tails on completion.
        self.time = (
            max(
                [
                    self.arrivals_end,
                    *self.ends.values(),
                    *[j.outcome.original_end for j in self.warm_jobs],
                ]
            )
            if done
            else self.jobs[self.cursor].request.submit
        )
        potential_after = 0.0 if done else self.potential()
        # 5. The same gamma as D3QN makes shaping telescope across complete cases.
        shaping_reward = potential_difference(
            potential_before, potential_after, self.shaping_gamma, terminal=done
        )
        self.shaping_rewards.append(shaping_reward)
        objective_reward = scalarize(
            objective_components, self.weights, self.reward_mode
        )
        reward = (
            scalarize(centered_components, self.weights, self.reward_mode)
            + shaping_reward
        )
        info = dict(
            job_id=request.job_id,
            virtual_cluster=int(action),
            carbon_kg=emissions_kg,
            carbon_grams=emissions_kg * 1000,
            qos=qos,
            carbon_reward=float(paper_components[0]),
            qos_reward=float(paper_components[1]),
            reward_components=objective_components.tolist(),
            discount_steps=1.0,
            action_mask=self.mask(),
            paper_reward_components=paper_components.tolist(),
            reward_mode=self.reward_mode,
            service=service,
            learning_reward_components=centered_components.tolist(),
            objective_reward=objective_reward,
            reference_carbon_kg=reference_kg,
            shaping_reward=shaping_reward,
            potential_before=potential_before,
            potential_after=potential_after,
            gpu_demand_source=self.demand_sources[request.job_id],
        )
        return self.observation(), reward, done, False, info

    # CORE: observation, legal routes, and GPU reservation plan
    def observation(self):
        """Build the policy vector, float32, without outcome power or future CI.

        With J VCs, the ordered blocks are:
        [arrival_day, GPU_demand, known_runtime_days, J idle_GPU_counts]
        + [J maximum_branch_wait_days, last_completed_CI] for queue modes
        + [J reservation_pressure_days] for queue_pressure mode.

        Sizes are 3+J (paper), 4+2J (queue_carbon), 4+3J (queue_pressure).
        Thus eight-VC v4 returns 28 values. Terminal/truncated vectors are zero.
        observation_scale() gives the separate network divisors for each field.
        """
        if self.cursor == len(self.jobs) or self.truncated:
            return np.zeros(len(self.observation_scale()), np.float32)
        job = self.jobs[self.cursor]
        idle = [sum(end <= self.time for end, _ in slots) for slots in self.slots]
        state = [
            (job.request.submit - self.start) / 86400,
            self.demands[job.request.job_id],
            job.outcome.runtime / 86400,
            *idle,
        ]
        if self.observation_mode in ("queue_carbon", "queue_pressure"):
            # Known-length reservation calendar, not future arrivals/carbon.
            # Max branch wait is exactly the wait entering this job's QoS.
            state += (self.service_decision()["waits"] / 86400).tolist()
            # Historical bin values are not assumed published at bin start.
            # Use only the last completely elapsed bin (API latency beyond a
            # full bin is still an explicit deployment assumption).
            state.append(self.carbon.at(self.time - self.carbon.step))
        if self.observation_mode == "queue_pressure":
            state += (self.reservation_pressure() / 86400).tolist()
        return np.asarray(state, np.float32)

    def mask(self):
        """Return bool[J] for exploration/inference/direct step legality."""
        return (
            self.service_decision()["mask"].copy()
            if self.service_enabled
            else self.capacity_mask()
        )

    def preview(self, action):
        """Return [(vc_local_slot, start_utc, end_utc), ...] without mutation.

        Reserve distinct earliest-available slots; break equal-release ties by
        slot index. Validation calls mask(), so a caller cannot bypass service
        constraints by choosing a capacity-legal but service-illegal action.
        """
        if not 0 <= action < len(self.slots) or not self.mask()[action]:
            raise ValueError("invalid/masked virtual-cluster action")
        job = self.jobs[self.cursor]
        chosen = heapq.nsmallest(self.demands[job.request.job_id], self.slots[action])
        return [
            (
                slot,
                max(job.request.submit, available),
                max(job.request.submit, available) + job.outcome.runtime,
            )
            for available, slot in chosen
        ]

    def capacity_mask(self):
        """Return bool[J]: can each VC fit this job at some time, ignoring service?

        J is the number of VCs. Busy VCs may still fit by queuing. Terminal or
        truncated states return all False because no further action is legal.
        """
        if self.cursor == len(self.jobs) or self.truncated:
            return np.zeros(len(self.node_counts), bool)
        return self.vc_capacities >= self.demands[self.jobs[self.cursor].request.job_id]

    def service_decision(self):
        """Return the current job's capacity/service decision, cached until step.

        mask/capacity: bool[J], final legal mask and size-only mask respectively.
        waits: float[J], maximum branch wait in seconds for capacity-legal VCs.
        fallback: True if no capacity-legal VC meets the requested service bound.
        allowed_wait: seconds, or None when no bound/action exists.

        QoS >= q_min implies wait <= runtime × (1/q_min - 1). If no VC meets
        the bound, retain minimum-wait ties rather than dropping the job. The
        computation uses only reservations already made, not later arrivals.
        """
        capacity = self.capacity_mask()
        waits = np.zeros(len(capacity))
        if not capacity.any():
            return dict(
                mask=capacity,
                capacity=capacity,
                waits=waits,
                fallback=False,
                allowed_wait=None,
            )
        if self._decision_cache is not None:
            return self._decision_cache
        job = self.jobs[self.cursor]
        demand = self.demands[job.request.job_id]
        for action in np.flatnonzero(capacity):
            available = max(
                end for end, _ in heapq.nsmallest(demand, self.slots[action])
            )
            waits[action] = max(0.0, available - self.time)
        allowed_wait = (
            job.outcome.runtime * (1 / self.service_min_qos - 1)
            if self.service_min_qos
            else np.inf
        )
        if self.service_max_wait is not None:
            allowed_wait = min(allowed_wait, self.service_max_wait)
        allowed = capacity & (waits <= allowed_wait + 1e-9)
        fallback = not allowed.any()
        if fallback:
            best = min(waits[capacity])
            allowed = capacity & np.isclose(waits, best, rtol=0, atol=1e-9)
        self._decision_cache = dict(
            mask=allowed,
            capacity=capacity,
            waits=waits,
            fallback=fallback,
            allowed_wait=float(allowed_wait) if np.isfinite(allowed_wait) else None,
        )
        return self._decision_cache

    # CORE: congestion feedback
    def potential(self):
        """Return bounded congestion potential Phi, or zero for unshaped runs."""
        if self.reward_shaping == "none":
            return 0.0
        return reservation_potential(
            self.reservation_pressure(), self.shaping_strength, self.shaping_time_scale
        )

    def reservation_pressure(self):
        """Release horizon per GPU, including reservations of queued branches.

        This is a congestion proxy, not measured utilization or remaining energy.
        Independent branch starts can leave gaps before a reservation.
        """
        return np.asarray(
            [
                sum(max(0.0, end - self.time) for end, _ in slots) / len(slots)
                for slots in self.slots
            ]
        )

    # SETUP: initialise the episode and reserve already-running jobs
    def __init__(
        self,
        jobs,
        carbon,
        capacity,
        start,
        arrivals_end,
        deadline,
        topology=None,
        warm_jobs=(),
        warm_bindings=None,
        weights=(1.0, 1.0),
    ):
        self.jobs = sorted(jobs, key=lambda j: (j.request.submit, j.request.job_id))
        self.carbon, self.capacity = carbon, int(capacity)
        self.start, self.arrivals_end, self.deadline = (
            float(start),
            float(arrivals_end),
            float(deadline),
        )
        self.weights = np.asarray(weights, float)
        self.topology = copy.deepcopy(
            topology
            or dict(node_counts=[capacity], carbon_multipliers=[1.0], gpus_per_node=4)
        )
        self.node_counts = tuple(self.topology["node_counts"])
        self.factors = np.asarray(self.topology["carbon_multipliers"], float)
        self.gpus_per_node = int(self.topology["gpus_per_node"])
        self.vc_capacities = np.asarray(self.node_counts, int) * self.gpus_per_node
        self.observation_mode = self.topology.get("observation_mode", "paper")
        self.reward_mode = self.topology.get("reward_mode", "paper")
        self.carbon_scale_kg = self.topology.get("reward_scale", {}).get(
            "carbon_scale_kg"
        )
        if self.reward_mode not in ("paper", "additive"):
            raise ValueError("unknown reward mode")
        if self.reward_mode == "additive":
            reward_components(0.0, 1.0, self.reward_mode, self.carbon_scale_kg)
        self.reward_centering = self.topology.get("reward_centering", False)
        self.reward_shaping = self.topology.get("reward_shaping", "none")
        self.shaping_strength = self.topology.get("shaping_strength", 0.1)
        self.shaping_time_scale = self.topology.get(
            "shaping_time_scale_seconds", 3600.0
        )
        self.shaping_gamma = self.topology.get("shaping_gamma", 0.99)
        if (
            type(self.reward_centering) is not bool
            or self.reward_shaping not in ("none", "reservation_potential")
            or (
                (self.reward_centering or self.reward_shaping != "none")
                and self.reward_mode != "additive"
            )
        ):
            raise ValueError("reward centering/shaping requires additive rewards")
        reservation_potential([0.0], self.shaping_strength, self.shaping_time_scale)
        potential_difference(0.0, 0.0, self.shaping_gamma)
        self.service_min_qos = float(self.topology.get("service_min_qos", 0.0))
        self.service_max_wait = self.topology.get("service_max_wait_seconds")
        if (
            not np.isfinite(self.service_min_qos)
            or not 0 <= self.service_min_qos <= 1
            or (
                self.service_max_wait is not None
                and (
                    not np.isfinite(self.service_max_wait) or self.service_max_wait < 0
                )
            )
        ):
            raise ValueError("invalid per-job service limits")
        self.service_enabled = (
            self.service_min_qos > 0 or self.service_max_wait is not None
        )
        if self.observation_mode not in ("paper", "queue_carbon", "queue_pressure"):
            raise ValueError("unknown observation mode")
        if self.reward_shaping != "none" and self.observation_mode != "queue_pressure":
            raise ValueError("reservation shaping requires observed queue_pressure")
        if (
            not self.jobs
            or len({j.request.job_id for j in self.jobs}) != len(self.jobs)
            or not carbon.start <= start < arrivals_end <= deadline <= carbon.end
        ):
            raise ValueError("invalid jobs/window/carbon coverage")
        if (
            sum(self.node_counts) != capacity
            or any(int(n) != n or n < 1 for n in self.node_counts)
            or self.gpus_per_node < 1
            or self.factors.shape != (len(self.node_counts),)
            or not np.isfinite(self.factors).all()
            or (self.factors < 1).any()
            or (self.factors > 1.2).any()
            or self.weights.shape != (2,)
            or not np.isfinite(self.weights).all()
            or (self.weights < 0).any()
        ):
            raise ValueError("invalid topology/preferences")
        self.demands, self.demand_sources = {}, {}
        for job in self.jobs:
            request, outcome = job.request, job.outcome
            if (
                not start <= request.submit < arrivals_end
                or not np.isfinite(outcome.runtime)
                or outcome.runtime <= 0
            ):
                raise ValueError("invalid arrival or known job length")
            validate_profile(job)
            demand, source = gpu_demand(job, self.gpus_per_node)
            if demand > max(self.vc_capacities):
                raise ValueError(f"job {request.job_id} fits no virtual cluster")
            self.demands[request.job_id], self.demand_sources[request.job_id] = (
                demand,
                source,
            )
        self.warm_jobs = list(warm_jobs)
        if len({j.request.job_id for j in self.jobs + self.warm_jobs}) != len(
            self.jobs
        ) + len(self.warm_jobs):
            raise ValueError("duplicate cohort/warm job IDs")
        for job in self.warm_jobs:
            validate_profile(job)
        self.warm_bindings = warm_bindings or {}
        self.reset()

    def reset(self):
        """Rebuild warm reservations and clear this case's mutable accounting.

        A node with any historical warm allocation is conservatively occupied
        on every GPU until its latest known warm end. Original labels are mapped
        to logical node indices; policy-controlled jobs ignore original placement.
        """
        self._decision_cache = None
        self.cursor = self.steps = 0
        self.time = self.jobs[0].request.submit
        offsets = np.r_[0, np.cumsum(self.node_counts)]
        self.slot_nodes = [
            np.repeat(np.arange(offsets[v], offsets[v + 1]), self.gpus_per_node)
            for v in range(len(self.node_counts))
        ]
        node_ends = {}
        for job in self.warm_jobs:
            outcome, request = job.outcome, job.request
            if (
                not request.submit
                <= outcome.original_start
                < self.start
                < outcome.original_end
                or outcome.original_end > self.deadline
                or outcome.original_end - outcome.original_start != outcome.runtime
            ):
                raise ValueError("warm execution outside window/tail coverage")
            nodes = self.warm_bindings.get(request.job_id, tuple(range(request.nodes)))
            if len(set(nodes)) != request.nodes:
                raise ValueError("warm allocation does not match node demand")
            for node in nodes:
                node_ends[node] = max(
                    node_ends.get(node, self.start), outcome.original_end
                )
        if len(node_ends) > self.capacity:
            raise ValueError("warm node union exceeds capacity")
        labels = self.topology.get("node_labels", sorted(node_ends))
        logical = {node: i for i, node in enumerate(labels)}
        if len(labels) > self.capacity or not set(node_ends).issubset(logical):
            raise ValueError("warm nodes absent from frozen May topology")
        busy = {logical[node]: end for node, end in node_ends.items()}
        self.warm_busy = busy
        self.slots = [
            [(busy.get(int(node), self.start), slot) for slot, node in enumerate(nodes)]
            for nodes in self.slot_nodes
        ]
        for slots in self.slots:
            heapq.heapify(slots)
        self.warm_reserved = len(node_ends)
        self.starts, self.ends, self.routes, self.assignments = {}, {}, {}, {}
        self.job_emissions, self.job_energy, self.job_qos = {}, {}, {}
        self.total_energy = self.total_kg = self.measured_kg = self.estimated_kg = 0.0
        self.warm_kg = self.warm_energy = 0.0
        for job in self.warm_jobs:
            nodes = self.warm_bindings.get(
                job.request.job_id, tuple(range(job.request.nodes))
            )
            virtual_cluster_indices = np.searchsorted(
                offsets[1:], [logical[n] for n in nodes], side="right"
            )
            factor = float(np.mean(self.factors[virtual_cluster_indices]))
            energy, kg = profile_cost(
                job.outcome,
                self.carbon,
                job.outcome.original_start,
                self.start - job.outcome.original_start,
            )
            self._account(energy, kg * factor, job.outcome.quality)
            self.warm_energy += energy
            self.warm_kg += kg * factor
        self.action_counts = np.zeros(len(self.node_counts), np.int64)
        self.reward_components = []
        self.paper_reward_components = []
        self.learning_reward_components = []
        self.shaping_rewards = []
        self.reference_carbon_kg = []
        self.initial_potential = self.potential()
        self.service_violation_excess = {}
        self.service_fallback_job_ids = []
        self.service_restricted_decisions = 0
        self.truncated = False
        return self.observation()

    # MISCELLANEOUS: feature scaling and accounting totals
    def observation_scale(self):
        """Static resource/unit scales; no data fitting or June statistics."""
        # Durations/waits arrive in days; express them in hours for the network.
        scale = [
            1.0,
            float(max(self.vc_capacities)),
            1 / 24.0,
            *self.vc_capacities.astype(float),
        ]
        if self.observation_mode in ("queue_carbon", "queue_pressure"):
            scale += [1 / 24.0] * len(self.node_counts) + [1000.0]
        if self.observation_mode == "queue_pressure":
            scale += [1 / 24.0] * len(self.node_counts)
        return tuple(float(value) for value in scale)

    def _account(self, energy, kg, quality):
        """Accumulate kWh/kg; legacy measured_kg means trace-provisional, not verified."""
        self.total_energy += energy
        self.total_kg += kg
        if quality == "estimated":
            self.estimated_kg += kg
        else:
            self.measured_kg += kg

    # MISCELLANEOUS: checkpoint and resume
    def state_dict(self):
        """Return {protocol, job_ids, topology, state} for exact mid-case resume.

        Only mutable reservation/accounting fields are copied. Immutable datasets,
        carbon profiles and predictors are not duplicated into every checkpoint.
        """
        # Compact mutable state: never pickle job traces/carbon/predictors here.
        keys = (
            "cursor",
            "steps",
            "time",
            "slots",
            "starts",
            "ends",
            "routes",
            "assignments",
            "job_emissions",
            "job_energy",
            "job_qos",
            "total_energy",
            "total_kg",
            "measured_kg",
            "estimated_kg",
            "warm_kg",
            "warm_energy",
            "action_counts",
            "reward_components",
            "truncated",
            "paper_reward_components",
            "service_violation_excess",
            "service_fallback_job_ids",
            "service_restricted_decisions",
        )
        keys += (
            "learning_reward_components",
            "shaping_rewards",
            "reference_carbon_kg",
            "initial_potential",
        )
        return dict(
            protocol=PROTOCOL,
            job_ids=[j.request.job_id for j in self.jobs],
            topology=self.topology,
            state=copy.deepcopy({k: getattr(self, k) for k in keys}),
        )

    def load_state_dict(self, snapshot):
        """Restore matching job order/topology/reward settings; discard derived caches."""
        if (
            snapshot.get("protocol") != PROTOCOL
            or snapshot["topology"] != self.topology
            or snapshot["job_ids"] != [j.request.job_id for j in self.jobs]
        ):
            raise ValueError(
                "incompatible environment checkpoint; admission checkpoints cannot resume VC routing"
            )
        self.__dict__.update(copy.deepcopy(snapshot["state"]))
        self._decision_cache = None

    # MISCELLANEOUS: episode verification and reporting
    def verify_assignments(self):
        """Independent resource sweep: no two branches overlap a GPU."""
        intervals = {}
        for node, end in self.warm_busy.items():
            for gpu in range(self.gpus_per_node):
                intervals[(node, gpu)] = [(self.start, end)]
        for job in self.jobs:
            job_id = job.request.job_id
            if (
                job_id not in self.assignments
                or len(self.assignments[job_id]) != self.demands[job_id]
            ):
                raise ValueError("missing/incorrect branch accounting")
            allowed = set(self.slot_nodes[self.routes[job_id]].tolist())
            if (
                len({(n, g) for n, g, _, _ in self.assignments[job_id]})
                != self.demands[job_id]
            ):
                raise ValueError("job must use distinct GPU branches")
            for node, gpu, start, end in self.assignments[job_id]:
                if (
                    node not in allowed
                    or not 0 <= gpu < self.gpus_per_node
                    or start < job.request.submit
                ):
                    raise ValueError("invalid node/GPU assignment")
                if end - start != job.outcome.runtime or end > self.deadline:
                    raise ValueError("invalid branch execution length/tail")
                intervals.setdefault((node, gpu), []).append((start, end))
        for branches in intervals.values():
            if any(a[1] > b[0] for a, b in zip(branches, branches[1:])):
                raise ValueError("GPU resource overlap or FIFO reordering")
        return True

    def metrics(self):
        """Verify a COMPLETE case and return its JSON-compatible metric mapping.

        Physical totals include warm work except cohort_emissions_kg_provisional.
        Business utility, centered feedback and shaping are separate fields;
        only unshaped business utility can rank v4 training checkpoints.
        mean/p95 bounded slowdown use a 60-second runtime denominator floor.
        The full key/type/unit table is in docs/code_guide.md.
        """
        if (
            self.cursor != len(self.jobs)
            or self.truncated
            or len(self.ends) != len(self.jobs)
        ):
            raise ValueError("incomplete accounting: no carbon savings may be reported")
        self.verify_assignments()
        runtime = np.asarray([j.outcome.runtime for j in self.jobs])
        wait = np.asarray(
            [
                self.ends[j.request.job_id] - j.request.submit - j.outcome.runtime
                for j in self.jobs
            ]
        )
        slowdown = np.maximum(1.0, (runtime + wait) / np.maximum(runtime, 60.0))
        job_count = len(self.jobs)
        objective_components = np.asarray(self.reward_components)
        centered_components = np.asarray(self.learning_reward_components)
        paper_components = np.asarray(self.paper_reward_components)
        objective_rewards = (
            objective_components @ self.weights
            if self.reward_mode == "additive"
            else np.prod(objective_components**self.weights, axis=1)
        )
        training_rewards = (
            centered_components @ self.weights
            if self.reward_mode == "additive"
            else np.prod(centered_components**self.weights, axis=1)
        )
        shaping_rewards = np.asarray(self.shaping_rewards)
        centering_offsets = training_rewards - objective_rewards
        training_rewards = training_rewards + shaping_rewards
        discounts = self.shaping_gamma ** np.arange(job_count)
        return dict(
            protocol=PROTOCOL,
            jobs=job_count,
            completed=job_count,
            unfinished=0,
            decision_steps=self.steps,
            reward_mode=self.reward_mode,
            carbon_scale_kg=self.carbon_scale_kg,
            objective_reward_mean=float(objective_rewards.mean()),
            objective_reward_sum=float(objective_rewards.sum()),
            training_reward_mean=float(training_rewards.mean()),
            training_reward_sum=float(training_rewards.sum()),
            mean_objective_components=objective_components.mean(axis=0).tolist(),
            mean_learning_components=centered_components.mean(axis=0).tolist(),
            reward_centering=self.reward_centering,
            reward_shaping=self.reward_shaping,
            reference_carbon_kg_sum=float(sum(self.reference_carbon_kg)),
            centering_reward_sum=float(centering_offsets.sum()),
            shaping_reward_sum=float(shaping_rewards.sum()),
            discounted_objective_return=float(discounts @ objective_rewards),
            discounted_training_return=float(discounts @ training_rewards),
            discounted_centering_offset=float(discounts @ centering_offsets),
            discounted_shaping_return=float(discounts @ shaping_rewards),
            initial_potential=self.initial_potential,
            service_guard_enabled=self.service_enabled,
            service_min_qos=self.service_min_qos,
            service_max_wait_seconds=self.service_max_wait,
            service_violations=len(self.service_violation_excess),
            service_fallbacks=len(self.service_fallback_job_ids),
            service_violation_job_ids=sorted(self.service_violation_excess),
            service_excess_wait_by_job={
                str(k): v for k, v in self.service_violation_excess.items()
            },
            service_excess_wait_seconds=float(
                sum(self.service_violation_excess.values())
            ),
            service_restricted_decisions=self.service_restricted_decisions,
            gpu_branches=sum(self.demands.values()),
            energy_kwh=self.total_energy,
            emissions_kg_provisional=self.total_kg,
            cohort_emissions_kg_provisional=sum(self.job_emissions.values()),
            warm_emissions_kg_provisional=self.warm_kg,
            trace_emissions_kg_provisional=self.measured_kg,
            estimated_emissions_kg_provisional=self.estimated_kg,
            trace_jobs=sum(j.outcome.quality != "estimated" for j in self.jobs),
            estimated_jobs=sum(j.outcome.quality == "estimated" for j in self.jobs),
            gpu_demand_sources={
                s: list(self.demand_sources.values()).count(s)
                for s in set(self.demand_sources.values())
            },
            recorded_job_states={
                s: sum(j.outcome.state == s for j in self.jobs)
                for s in {j.outcome.state for j in self.jobs}
            },
            paper_mean_qos=float(np.mean(list(self.job_qos.values()))),
            mean_bsd=float(slowdown.mean()),
            p95_bsd=float(np.quantile(slowdown, 0.95)),
            mean_wait_seconds=float(wait.mean()),
            p95_wait_seconds=float(np.quantile(wait, 0.95)),
            action_counts=self.action_counts.tolist(),
            capacity=self.capacity,
            virtual_cluster_nodes=list(self.node_counts),
            carbon_multipliers=self.factors.tolist(),
            warm_reserved_nodes=self.warm_reserved,
            throughput_jobs_per_hour=job_count / ((self.time - self.start) / 3600),
            gpu_utilization=float(
                sum(
                    self.demands[j.request.job_id] * j.outcome.runtime
                    for j in self.jobs
                )
                / (sum(self.vc_capacities) * (self.time - self.start))
            ),
            mean_carbon_reward=float(paper_components[:, 0].mean()),
            mean_qos_reward=float(paper_components[:, 1].mean()),
            paper_multiplicative_mean=float(
                np.mean(np.prod(paper_components**self.weights, axis=1))
            ),
        )


# MISCELLANEOUS: topology, GPU demand, and power profile checks
def virtual_topology(capacity, largest_job_nodes, count=8, seed=0, gpus_per_node=4):
    """Partition May capacity; largest job fits, remaining nodes split evenly."""
    if (
        count < 2
        or not 1 <= largest_job_nodes <= capacity
        or capacity - largest_job_nodes < count - 1
    ):
        raise ValueError("insufficient capacity for requested virtual topology")
    remaining = capacity - largest_job_nodes
    sizes = [largest_job_nodes] + [
        remaining // (count - 1) + (i < remaining % (count - 1))
        for i in range(count - 1)
    ]
    return dict(
        node_counts=sizes,
        carbon_multipliers=np.random.default_rng(seed)
        .uniform(1.0, 1.2, count)
        .tolist(),
        gpus_per_node=gpus_per_node,
        seed=seed,
    )


def gpu_demand(job, gpus_per_node=4):
    """Valid GPU requests; explicit allocated-node proxy for missing/CPU jobs."""
    value = job.request.gpus
    if not np.isfinite(value):
        raise ValueError(f"nonfinite GPU request: job {job.request.job_id}")
    if np.isfinite(value) and value > 0:
        if value != int(value) or value > job.request.nodes * gpus_per_node:
            raise ValueError(f"inconsistent GPU request: job {job.request.job_id}")
        return int(value), "requested"
    return job.request.nodes * gpus_per_node, (
        "missing_gpu_proxy" if value < 0 else "cpu_only_proxy"
    )


def validate_profile(job):
    """Reject malformed N-interval power profiles before any reservations change."""
    outcome = job.outcome
    edges, watts = np.asarray(outcome.edges), np.asarray(outcome.watts)
    if (
        edges.ndim != 1
        or watts.ndim != 1
        or len(edges) != len(watts) + 1
        or len(watts) == 0
        or edges[0] != 0
        or edges[-1] != outcome.runtime
        or not (np.diff(edges) > 0).all()
        or not np.isfinite(edges).all()
        or not np.isfinite(watts).all()
        or (watts < 0).any()
    ):
        raise ValueError(f"invalid power profile: job {job.request.job_id}")
