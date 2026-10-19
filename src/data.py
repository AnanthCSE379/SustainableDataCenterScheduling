"""Immutable request/outcome boundary and exact piecewise integration."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Request:
    job_id: int
    submit: float
    nodes: int
    cores: int
    gpus: float
    walltime: float
    predicted_runtime: float
    predicted_power_w: float


@dataclass(frozen=True)
class Outcome:
    runtime: float
    # Power sample edges are seconds since simulated execution starts.
    edges: np.ndarray
    watts: np.ndarray
    quality: str
    original_start: float
    original_end: float
    state: str


@dataclass(frozen=True)
class Job:
    request: Request
    outcome: Outcome


class Carbon:
    def __init__(self, times, values):
        self.times = np.asarray(times, float)
        self.values = np.asarray(values, float)
        if len(self.times) < 2 or len(self.times) != len(self.values):
            raise ValueError('invalid carbon series')
        if (not np.isfinite(self.times).all() or not np.all(np.diff(self.times) == self.step)
                or self.step not in (300, 900, 1800) or not np.isfinite(self.values).all() or (self.values < 0).any()):
            raise ValueError('carbon series requires complete, finite 5/15/30-minute records')
        self.start, self.end = self.times[0], self.times[-1] + self.step
        self.prefix = np.r_[0., np.cumsum(self.values * self.step)]

    @property
    def step(self):
        # Also works for old local pickles without changing their bin width.
        return float(self.times[1]-self.times[0])

    def at(self, time):
        if not self.start <= time < self.end:
            raise ValueError('carbon timestamp outside coverage')
        return float(self.values[int((time-self.start)//self.step)])

    def primitive(self, times):
        times = np.asarray(times)
        if (times < self.start).any() or (times > self.end).any():
            raise ValueError('carbon integration outside coverage')
        indices = np.minimum(((times-self.start)//self.step).astype(int), len(self.values)-1)
        return self.prefix[indices] + self.values[indices]*(times-self.times[indices])

    def integral(self, start, end):
        return float(self.primitive(end)-self.primitive(start))

    def forecast(self, time, horizon=None):
        # Kept for legacy diagnostics; the paper Eq. 3 state has no forecast.
        bins = int(86400/self.step)
        horizon = bins if horizon is None else horizon
        indices = int((time-self.start)//self.step)
        prior = indices - bins + np.arange(horizon)
        if prior.min() < 0 or prior.max() >= indices:
            raise ValueError('insufficient causal forecast history')
        return self.values[prior].copy()


def profile_cost(outcome, carbon, start, left=0., right=None):
    """Return job IT kWh and kgCO2 using exact sample/bin intersections."""
    right = outcome.runtime if right is None else min(right, outcome.runtime)
    left = max(0., left)
    if right <= left:
        return 0., 0.
    lo = np.maximum(outcome.edges[:-1], left)
    hi = np.minimum(outcome.edges[1:], right)
    valid = hi > lo
    watts = outcome.watts[valid]
    energy = np.dot(watts, hi[valid]-lo[valid]) / 3_600_000
    ci_seconds = carbon.primitive(start+hi[valid])-carbon.primitive(start+lo[valid])
    kg = np.dot(watts, ci_seconds) / 3_600_000_000
    return float(energy), float(kg)


def cumulative_profile(outcome, carbon, start):
    """Precompute job integrals once; interval queries then use binary search."""
    end=start+outcome.runtime
    if start < carbon.start or end > carbon.end:
        raise ValueError('execution tail outside carbon coverage')
    carbon_edges=carbon.times[(carbon.times>start)&(carbon.times<end)]-start
    edges=np.unique(np.r_[outcome.edges,carbon_edges])
    power_indices=np.minimum(np.searchsorted(outcome.edges,edges[:-1],side='right')-1,len(outcome.watts)-1)
    watts=outcome.watts[power_indices]
    ci=carbon.values[np.minimum(((start+edges[:-1]-carbon.start)//carbon.step).astype(int),len(carbon.values)-1)]
    energy=np.r_[0.,np.cumsum(watts*np.diff(edges)/3_600_000)]
    emissions=np.r_[0.,np.cumsum(watts*ci*np.diff(edges)/3_600_000_000)]
    return edges,energy,emissions


# Dataset preparation and training-only predictors.
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor


def timestamp(value):
    return pd.Timestamp(value, tz='UTC').timestamp()


def features(request):
    hour = (request.submit % 86400)/86400*2*np.pi
    return [np.log1p(request.nodes), np.log1p(request.cores), np.log1p(max(0, request.gpus)),
            float(request.gpus < 0), np.log1p(request.walltime), np.sin(hour), np.cos(hour)]


def derive_profile(values, start, runtime):
    """Provisional 20s grid, honoring UTC sample alignment, not stretching arrays."""
    values = np.array([np.nan if v is None else v for v in (values or [])], dtype=float)
    first = np.ceil(start/20)*20-start
    expected = max(0, int(np.floor((runtime-first)/20))+1)
    if len(values) != expected or not len(values) or np.isfinite(values).mean() < .9 or (values < 0).any():
        return None
    valid = np.isfinite(values)
    values = np.interp(np.arange(len(values)), np.flatnonzero(valid), values[valid])
    # Samples denote power at their timestamps. Extend first/last to actual
    # execution boundaries, retaining each interior UTC offset.
    edges = np.r_[0., first+np.arange(1, len(values))*20, runtime]
    # A reading exactly at completion has zero duration, not an extra 20s
    # interval. Drop that zero-width interval rather than rejecting the trace.
    positive=np.diff(edges)>0
    return np.r_[0.,edges[1:][positive]], values[positive].astype(np.float32)


def input_fingerprints(root):
    root = Path(root)
    paths = sorted((root/'data/processed').glob('*/jobs*.parquet'))
    paths += [root/'data/external/carbon_emissions_data_15m.csv']
    records = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8*1024*1024), b''):
                digest.update(chunk)
        records.append(dict(path=str(path.relative_to(root)), sha256=digest.hexdigest()))
    return records


def read_carbon(root):
    frame = pd.read_csv(Path(root)/'data/external/carbon_emissions_data_15m.csv')
    if frame.zone.nunique() != 1 or frame.zone.iloc[0] != 'IT-NO':
        raise ValueError('expected IT-NO carbon only')
    return Carbon(pd.to_datetime(frame.datetime, utc=True).astype('int64').to_numpy()/1e9,
                  frame.carbonIntensity.to_numpy())


def prepare(root, final=False):
    root = Path(root)
    cache = root/'results/cache'; cache.mkdir(parents=True, exist_ok=True)
    tag = 'final' if final else 'selection'
    output = cache/f'{tag}_vc_v3.pkl'
    fingerprints = input_fingerprints(root)
    if output.exists():
        with output.open('rb') as handle:
            result=pickle.load(handle)
        if result['manifest']['files'] != fingerprints:
            raise ValueError('job/carbon inputs changed: use a new preparation cache; old results were not modified')
        return result
    carbon = read_carbon(root)
    paths = sorted((root/'data/processed').glob('*/jobs*.parquet'))
    metadata = []; requests = []; outcomes = []; used_ids = set(); nodes = set();allocations={}
    quality = dict(records=0, preempted=0, malformed=0, missing_gpu=0,
                   profile_grid_usable=0, estimated_power=0, unknown_requested_nodes=True)
    for path in paths:
        print('Preparing',path.name,flush=True)
        sha = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8*1024*1024), b''):
                sha.update(chunk)
        metadata.append(dict(path=str(path.relative_to(root)), sha256=sha.hexdigest()))
        cols = ['job_id','submit_time','start_time','end_time','run_time','time_limit',
                'num_nodes_alloc','num_cores_alloc','num_gpus_req','nodes','job_state','node_power_consumption']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=cols):
            for row in batch.to_pylist():
                quality['records'] += 1
                if row['job_id'] in used_ids:
                    raise ValueError('duplicate job_id across input files')
                used_ids.add(row['job_id'])
                allocations[row['job_id']]=row['nodes']
                if row['job_state'] == 'PREEMPTED':
                    quality['preempted'] += 1; continue
                submit, start, end = (row[k].timestamp() for k in ('submit_time','start_time','end_time'))
                runtime = row['run_time']; demand = row['num_nodes_alloc']
                if not (submit <= start < end and runtime == end-start and demand > 0 and row['time_limit'] > 0):
                    quality['malformed'] += 1; continue
                if start < timestamp('2021-06-01'):
                    nodes.update(row['nodes'])
                gpu = row['num_gpus_req']
                if gpu is None:
                    quality['missing_gpu'] += 1
                request = Request(row['job_id'], submit, demand, row['num_cores_alloc'],
                                  -1. if gpu is None else float(gpu), row['time_limit']*60., 0., 0.)
                profile = derive_profile(row['node_power_consumption'], start, runtime)
                if profile is None:
                    outcome = Outcome(runtime, np.array([0., runtime]), np.array([np.nan]),
                                      'estimated', start, end, row['job_state'])
                else:
                    quality['profile_grid_usable'] += 1
                    outcome = Outcome(runtime, *profile, 'trace_provisional', start, end, row['job_state'])
                requests.append(request); outcomes.append(outcome)
    capacity = len(nodes)
    print('Fitting May power predictor',tag,'records',len(requests),flush=True)
    # Outcomes finishing beyond the fitting cutoff are purged, even if submitted
    # earlier. The final predictor uses May outcomes only.
    cutoff = timestamp('2021-06-01' if final else '2021-05-22')
    fit = np.array([timestamp('2021-05-01') <= r.submit < cutoff and o.original_end < cutoff
                    for r,o in zip(requests,outcomes)])
    x = np.array([features(r) for r in requests], np.float32)
    durations = np.array([o.runtime for o in outcomes])
    # Eq. 3 supplies JL: this reference experiment explicitly assumes known
    # recorded duration. It does NOT claim that duration is known in production.
    prediction = durations
    mean_power = np.array([float(np.dot(o.watts,np.diff(o.edges))/o.runtime)
                           if o.quality != 'estimated' else np.nan for o in outcomes])
    power_fit = fit & np.isfinite(mean_power) & (mean_power > 0)
    if power_fit.sum() < 100:
        raise ValueError('insufficient usable training power traces')
    power_model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, l2_regularization=1., random_state=0)
    power_model.fit(x[power_fit], np.log1p(mean_power[power_fit]))
    predicted_power = np.maximum(1., np.expm1(power_model.predict(x)))
    jobs = []
    for r,o,d,p in zip(requests,outcomes,prediction,predicted_power):
        if o.quality == 'estimated':
            quality['estimated_power'] += 1
            o = replace(o, watts=np.array([p],np.float32))
        jobs.append(Job(replace(r,predicted_runtime=float(d),predicted_power_w=float(p)),o))
    jobs.sort(key=lambda j: (j.request.submit,j.request.job_id))
    metrics = dict(runtime='recorded run_time; known-length/oracle simulation assumption; no runtime predictor',
                   carbon_bin_seconds=carbon.step)
    manifest = dict(quality=quality, capacity=capacity, fitting_jobs=int(fit.sum()),
                    fitting_end_utc=pd.Timestamp(cutoff,unit='s',tz='UTC').isoformat(), final=final,
                    metrics=metrics, files=fingerprints, preparation_version='vc_v3',
                    energy_status='PROVISIONAL: W extraction/sums checked; shared-node attribution and sample alignment remain unresolved',
                    energy_assumptions=dict(unit='W', sampling_seconds=20, aggregate='sum of allocated node input power',
                                            grid_alignment='UTC multiples of 20 seconds', cooling=False),
                    resource_model='FIFO GPU branches in virtual clusters; GPU requests or flagged node*4 proxies; warm shared-node union',
                    data_censoring='only jobs present in supplied execution-partitioned files are modeled; initial historical queued jobs outside the arrival cohort are omitted',
                    predictor_metrics_are_holdout=not final)
    model_path = root/f'models/trained/{tag}_vc_power.pkl'; model_path.parent.mkdir(parents=True,exist_ok=True)
    with model_path.open('wb') as handle:
        pickle.dump(dict(power=power_model,manifest=manifest),handle)
    result = dict(jobs=jobs, carbon=carbon, capacity=capacity, manifest=manifest,allocations=allocations,
                  node_labels=sorted(nodes))
    with output.open('wb') as handle:
        pickle.dump(result,handle,protocol=5)
    (cache/f'{tag}_vc_v3_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return result
