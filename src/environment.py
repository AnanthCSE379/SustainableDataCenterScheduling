"""Paper Eqs. 1-9: arrival-driven VC routing with FIFO GPU reservations.

Recorded duration is a KNOWN-LENGTH simulation input. Future power and carbon
settle per-job rewards but never enter the Eq. 3 observation. No minute clock.
"""
import copy
import heapq
import numpy as np
from .data import profile_cost

PROTOCOL = 'paper-vc-v1'


def validate_profile(job):
    o=job.outcome
    edges,watts=np.asarray(o.edges),np.asarray(o.watts)
    if (edges.ndim!=1 or watts.ndim!=1 or len(edges)!=len(watts)+1 or len(watts)==0
            or edges[0]!=0 or edges[-1]!=o.runtime or not (np.diff(edges)>0).all()
            or not np.isfinite(edges).all() or not np.isfinite(watts).all() or (watts<0).any()):
        raise ValueError(f'invalid power profile: job {job.request.job_id}')


def gpu_demand(job, gpus_per_node=4):
    """Valid GPU requests; explicit allocated-node proxy for missing/CPU jobs."""
    value = job.request.gpus
    if not np.isfinite(value):
        raise ValueError(f'nonfinite GPU request: job {job.request.job_id}')
    if np.isfinite(value) and value > 0:
        if value != int(value) or value > job.request.nodes*gpus_per_node:
            raise ValueError(f'inconsistent GPU request: job {job.request.job_id}')
        return int(value), 'requested'
    return job.request.nodes*gpus_per_node, 'missing_gpu_proxy' if value < 0 else 'cpu_only_proxy'


def virtual_topology(capacity, largest_job_nodes, count=8, seed=0, gpus_per_node=4):
    """Partition May capacity; largest job fits, remaining nodes split evenly."""
    if count < 2 or not 1 <= largest_job_nodes <= capacity or capacity-largest_job_nodes < count-1:
        raise ValueError('insufficient capacity for requested virtual topology')
    remaining = capacity-largest_job_nodes
    sizes = [largest_job_nodes]+[remaining//(count-1)+(i < remaining%(count-1)) for i in range(count-1)]
    return dict(node_counts=sizes, carbon_multipliers=np.random.default_rng(seed).uniform(1., 1.2, count).tolist(),
                gpus_per_node=gpus_per_node, seed=seed)


class SchedulingEnv:
    def __init__(self, jobs, carbon, capacity, start, arrivals_end, deadline,
                 topology=None, warm_jobs=(), warm_bindings=None, weights=(1., 1.)):
        self.jobs = sorted(jobs, key=lambda j: (j.request.submit, j.request.job_id))
        self.carbon, self.capacity = carbon, int(capacity)
        self.start, self.arrivals_end, self.deadline = float(start), float(arrivals_end), float(deadline)
        self.weights = np.asarray(weights, float)
        self.topology = copy.deepcopy(topology or dict(node_counts=[capacity], carbon_multipliers=[1.], gpus_per_node=4))
        self.node_counts = tuple(self.topology['node_counts'])
        self.factors = np.asarray(self.topology['carbon_multipliers'], float)
        self.gpus_per_node = int(self.topology['gpus_per_node'])
        self.vc_capacities = np.asarray(self.node_counts, int)*self.gpus_per_node
        if (not self.jobs or len({j.request.job_id for j in self.jobs}) != len(self.jobs)
                or not carbon.start <= start < arrivals_end <= deadline <= carbon.end):
            raise ValueError('invalid jobs/window/carbon coverage')
        if (sum(self.node_counts) != capacity or any(int(n) != n or n < 1 for n in self.node_counts)
                or self.gpus_per_node < 1 or self.factors.shape != (len(self.node_counts),)
                or not np.isfinite(self.factors).all() or (self.factors < 1).any() or (self.factors > 1.2).any()
                or self.weights.shape != (2,) or not np.isfinite(self.weights).all() or (self.weights < 0).any()):
            raise ValueError('invalid topology/preferences')
        self.demands, self.demand_sources = {}, {}
        for job in self.jobs:
            r, o = job.request, job.outcome
            if not start <= r.submit < arrivals_end or not np.isfinite(o.runtime) or o.runtime <= 0:
                raise ValueError('invalid arrival or known job length')
            validate_profile(job)
            demand, source = gpu_demand(job, self.gpus_per_node)
            if demand > max(self.vc_capacities):
                raise ValueError(f'job {r.job_id} fits no virtual cluster')
            self.demands[r.job_id], self.demand_sources[r.job_id] = demand, source
        self.warm_jobs = list(warm_jobs)
        if len({j.request.job_id for j in self.jobs+self.warm_jobs})!=len(self.jobs)+len(self.warm_jobs):
            raise ValueError('duplicate cohort/warm job IDs')
        for job in self.warm_jobs:
            validate_profile(job)
        self.warm_bindings = warm_bindings or {}
        self.reset()

    def reset(self):
        self.cursor = self.steps = 0
        self.time = self.jobs[0].request.submit
        offsets = np.r_[0, np.cumsum(self.node_counts)]
        self.slot_nodes = [np.repeat(np.arange(offsets[v], offsets[v+1]), self.gpus_per_node)
                           for v in range(len(self.node_counts))]
        node_ends = {}
        for job in self.warm_jobs:
            o, r = job.outcome, job.request
            if (not r.submit <= o.original_start < self.start < o.original_end
                    or o.original_end > self.deadline or o.original_end-o.original_start!=o.runtime):
                raise ValueError('warm execution outside window/tail coverage')
            nodes = self.warm_bindings.get(r.job_id, tuple(range(r.nodes)))
            if len(set(nodes)) != r.nodes:
                raise ValueError('warm allocation does not match node demand')
            for node in nodes:
                node_ends[node] = max(node_ends.get(node, self.start), o.original_end)
        if len(node_ends) > self.capacity:
            raise ValueError('warm node union exceeds capacity')
        labels = self.topology.get('node_labels', sorted(node_ends))
        logical = {node: i for i, node in enumerate(labels)}
        if len(labels) > self.capacity or not set(node_ends).issubset(logical):
            raise ValueError('warm nodes absent from frozen May topology')
        busy = {logical[node]: end for node, end in node_ends.items()}
        self.warm_busy = busy
        self.slots = [[(busy.get(int(node), self.start), slot) for slot, node in enumerate(nodes)]
                      for nodes in self.slot_nodes]
        for slots in self.slots:
            heapq.heapify(slots)
        self.warm_reserved = len(node_ends)
        self.starts, self.ends, self.routes, self.assignments = {}, {}, {}, {}
        self.job_emissions, self.job_energy, self.job_qos = {}, {}, {}
        self.total_energy = self.total_kg = self.measured_kg = self.estimated_kg = 0.
        self.warm_kg = self.warm_energy = 0.
        for job in self.warm_jobs:
            nodes = self.warm_bindings.get(job.request.job_id, tuple(range(job.request.nodes)))
            vcs = np.searchsorted(offsets[1:], [logical[n] for n in nodes], side='right')
            factor = float(np.mean(self.factors[vcs]))
            energy, kg = profile_cost(job.outcome, self.carbon, job.outcome.original_start,
                                      self.start-job.outcome.original_start)
            self._account(energy, kg*factor, job.outcome.quality)
            self.warm_energy += energy
            self.warm_kg += kg*factor
        self.action_counts = np.zeros(len(self.node_counts), np.int64)
        self.reward_components = []
        self.truncated = False
        return self.observation()

    def _account(self, energy, kg, quality):
        self.total_energy += energy
        self.total_kg += kg
        if quality == 'estimated':
            self.estimated_kg += kg
        else:
            self.measured_kg += kg

    def mask(self):
        if self.cursor == len(self.jobs) or self.truncated:
            return np.zeros(len(self.node_counts), bool)
        return self.vc_capacities >= self.demands[self.jobs[self.cursor].request.job_id]

    def observation(self):
        if self.cursor == len(self.jobs) or self.truncated:
            return np.zeros(3+len(self.node_counts), np.float32)
        job = self.jobs[self.cursor]
        idle = [sum(end <= self.time for end, _ in slots) for slots in self.slots]
        return np.asarray([(job.request.submit-self.start)/86400,
                           self.demands[job.request.job_id], job.outcome.runtime/86400, *idle], np.float32)

    def preview(self, action):
        """FIFO reservation on distinct earliest-available GPU slots."""
        if not 0 <= action < len(self.slots) or not self.mask()[action]:
            raise ValueError('invalid/masked virtual-cluster action')
        job = self.jobs[self.cursor]
        chosen = heapq.nsmallest(self.demands[job.request.job_id], self.slots[action])
        return [(slot, max(job.request.submit, available), max(job.request.submit, available)+job.outcome.runtime)
                for available, slot in chosen]

    def step(self, action):
        plan = self.preview(action)
        job = self.jobs[self.cursor]
        r, o = job.request, job.outcome
        if max(end for _, _, end in plan) > self.deadline:
            self.truncated = True
            return self.observation(), 0., False, True, dict(action_mask=self.mask(), job_id=r.job_id,
                                                            reason='complete execution tail lacks allowed carbon coverage')
        for _ in plan:
            heapq.heappop(self.slots[action])
        for slot, _, end in plan:
            heapq.heappush(self.slots[action], (end, slot))
        self.routes[r.job_id] = int(action)
        self.assignments[r.job_id] = [(int(self.slot_nodes[action][slot]), slot % self.gpus_per_node, start, end)
                                      for slot, start, end in plan]
        self.starts[r.job_id] = min(start for _, start, _ in plan)
        self.ends[r.job_id] = max(end for _, _, end in plan)
        # Keep the identified job-power profile. Divide it equally among GPU
        # branches when their start times differ; total execution energy stays fixed.
        counts = {}
        for _, start, _ in plan:
            counts[start] = counts.get(start, 0)+1
        energy = kg = 0.
        for start, count in counts.items():
            ee, cc = profile_cost(o, self.carbon, start)
            energy += ee*count/len(plan)
            kg += cc*count/len(plan)*self.factors[action]
        self._account(energy, kg, o.quality)
        qos = o.runtime/(self.ends[r.job_id]-r.submit)
        components = np.asarray([1/(1+np.log(np.e+kg*1000)), 1+qos])
        reward = float(np.prod(components**self.weights))
        self.job_energy[r.job_id], self.job_emissions[r.job_id], self.job_qos[r.job_id] = energy, kg, qos
        self.reward_components.append(components.tolist())
        self.action_counts[action] += 1
        self.cursor += 1
        self.steps += 1
        done = self.cursor == len(self.jobs)
        self.time = (max([self.arrivals_end, *self.ends.values(),
                          *[j.outcome.original_end for j in self.warm_jobs]]) if done
                     else self.jobs[self.cursor].request.submit)
        info = dict(job_id=r.job_id, virtual_cluster=int(action), carbon_kg=kg, carbon_grams=kg*1000,
                    qos=qos, carbon_reward=float(components[0]), qos_reward=float(components[1]),
                    reward_components=components.tolist(), discount_steps=1., action_mask=self.mask(),
                    gpu_demand_source=self.demand_sources[r.job_id])
        return self.observation(), reward, done, False, info

    def state_dict(self):
        # Compact mutable state: never pickle job traces/carbon/predictors here.
        keys = ('cursor', 'steps', 'time', 'slots', 'starts', 'ends', 'routes', 'assignments',
                'job_emissions', 'job_energy', 'job_qos', 'total_energy', 'total_kg', 'measured_kg',
                'estimated_kg', 'warm_kg', 'warm_energy', 'action_counts', 'reward_components', 'truncated')
        return dict(protocol=PROTOCOL, job_ids=[j.request.job_id for j in self.jobs], topology=self.topology,
                    state=copy.deepcopy({k: getattr(self, k) for k in keys}))

    def load_state_dict(self, snapshot):
        if (snapshot.get('protocol') != PROTOCOL or snapshot['topology'] != self.topology
                or snapshot['job_ids'] != [j.request.job_id for j in self.jobs]):
            raise ValueError('incompatible environment checkpoint; admission checkpoints cannot resume VC routing')
        self.__dict__.update(copy.deepcopy(snapshot['state']))

    def verify_assignments(self):
        """Independent resource sweep: no two branches overlap a GPU."""
        intervals = {}
        for node, end in self.warm_busy.items():
            for gpu in range(self.gpus_per_node):
                intervals[(node, gpu)] = [(self.start, end)]
        for job in self.jobs:
            job_id = job.request.job_id
            if job_id not in self.assignments or len(self.assignments[job_id]) != self.demands[job_id]:
                raise ValueError('missing/incorrect branch accounting')
            allowed = set(self.slot_nodes[self.routes[job_id]].tolist())
            if len({(n,g) for n,g,_,_ in self.assignments[job_id]})!=self.demands[job_id]:
                raise ValueError('job must use distinct GPU branches')
            for node, gpu, start, end in self.assignments[job_id]:
                if node not in allowed or not 0 <= gpu < self.gpus_per_node or start < job.request.submit:
                    raise ValueError('invalid node/GPU assignment')
                if end-start != job.outcome.runtime or end > self.deadline:
                    raise ValueError('invalid branch execution length/tail')
                intervals.setdefault((node, gpu), []).append((start, end))
        for branches in intervals.values():
            if any(a[1] > b[0] for a, b in zip(branches, branches[1:])):
                raise ValueError('GPU resource overlap or FIFO reordering')
        return True

    def metrics(self):
        if self.cursor != len(self.jobs) or self.truncated or len(self.ends) != len(self.jobs):
            raise ValueError('incomplete accounting: no carbon savings may be reported')
        self.verify_assignments()
        runtime = np.asarray([j.outcome.runtime for j in self.jobs])
        wait = np.asarray([self.ends[j.request.job_id]-j.request.submit-j.outcome.runtime for j in self.jobs])
        slowdown = np.maximum(1., (runtime+wait)/np.maximum(runtime, 60.))
        n = len(self.jobs)
        return dict(protocol=PROTOCOL, jobs=n, completed=n, unfinished=0, decision_steps=self.steps,
                    gpu_branches=sum(self.demands.values()), energy_kwh=self.total_energy,
                    emissions_kg_provisional=self.total_kg, cohort_emissions_kg_provisional=sum(self.job_emissions.values()),
                    warm_emissions_kg_provisional=self.warm_kg, trace_emissions_kg_provisional=self.measured_kg,
                    estimated_emissions_kg_provisional=self.estimated_kg,
                    trace_jobs=sum(j.outcome.quality != 'estimated' for j in self.jobs),
                    estimated_jobs=sum(j.outcome.quality == 'estimated' for j in self.jobs),
                    gpu_demand_sources={s: list(self.demand_sources.values()).count(s) for s in set(self.demand_sources.values())},
                    recorded_job_states={s: sum(j.outcome.state==s for j in self.jobs)
                                         for s in {j.outcome.state for j in self.jobs}},
                    paper_mean_qos=float(np.mean(list(self.job_qos.values()))), mean_bsd=float(slowdown.mean()),
                    p95_bsd=float(np.quantile(slowdown, .95)), mean_wait_seconds=float(wait.mean()),
                    p95_wait_seconds=float(np.quantile(wait, .95)), action_counts=self.action_counts.tolist(),
                    capacity=self.capacity, virtual_cluster_nodes=list(self.node_counts), carbon_multipliers=self.factors.tolist(),
                    warm_reserved_nodes=self.warm_reserved, throughput_jobs_per_hour=n/((self.time-self.start)/3600),
                    gpu_utilization=float(sum(self.demands[j.request.job_id]*j.outcome.runtime for j in self.jobs)/
                                          (sum(self.vc_capacities)*(self.time-self.start))),
                    mean_carbon_reward=float(np.mean(np.asarray(self.reward_components)[:, 0])),
                    mean_qos_reward=float(np.mean(np.asarray(self.reward_components)[:, 1])),
                    paper_multiplicative_mean=float(np.mean(np.prod(np.asarray(self.reward_components)**self.weights, axis=1))))
