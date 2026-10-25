"""Load M100 jobs and integrate their provisional energy/carbon costs.

Read this module in three parts:
1. Request/Outcome/Job describe the saved data records.
2. Carbon and the integration functions work in explicit physical units.
3. prepare() loads tables and fits the May-only missing-power predictor.

All absolute times are UTC Unix seconds. Durations are seconds, power is watts,
energy is kWh, and emissions are kgCO2eq. No dataset preparation runs on import.
See docs/code_guide.md for source columns, cache keys and limitations.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Request:
    """Job inputs and stored estimates; not all fields are policy observations.

    Allocated nodes/cores come from the historical trace. They are resource
    proxies, not proof of the original submission request. Keeping this record
    separate from Outcome helps audit what the policy may see.
    """

    # Stable identifier: used for joins/accounting, never as a network feature.
    job_id: int
    # Submission instant, UTC Unix seconds.
    submit: float
    # Historical allocated-node and allocated-core counts.
    nodes: int
    cores: int
    # Requested GPU count; -1 means missing, 0 means a recorded CPU-only request.
    gpus: float
    # Requested time limit in seconds (the source column is in minutes).
    walltime: float
    # Stored for compatibility. Current experiments use recorded known runtime.
    predicted_runtime: float
    # May-fitted missing-power estimate in watts; not a current state feature.
    predicted_power_w: float


@dataclass(frozen=True)
class Outcome:
    """Execution evidence used by simulation/rewards, not a policy input row.

    For N power intervals, edges has shape (N+1,) and watts has shape (N,).
    watts[i] applies on [edges[i], edges[i+1]) relative to execution start.
    Frozen dataclass fields preserve the record layout; NumPy arrays themselves
    are still mutable, so callers must not modify shared cached profiles.
    """

    # Recorded run_time, in seconds; explicitly assumed known in this simulator.
    runtime: float
    # Power sample edges are seconds since simulated execution starts.
    edges: np.ndarray
    watts: np.ndarray
    # 'trace_provisional' or 'estimated'; neither establishes physical provenance.
    quality: str
    # Original trace timestamps, UTC Unix seconds (not the new simulated times).
    original_start: float
    original_end: float
    # Historical job_state such as COMPLETED. Not an observation or action mask.
    state: str


@dataclass(frozen=True)
class Job:
    """One request linked to one outcome; retain field names for old pickles."""

    request: Request
    outcome: Outcome


class Carbon:
    """A complete, regularly sampled carbon-intensity series.

    times[k]: UTC Unix seconds at the start of bin k, shape (number_of_bins,).
    values[k]: gCO2eq/kWh held constant over that bin.
    prefix[k]: accumulated intensity-seconds before bin k, starting at zero.
    Coverage is [start, end); the primitive also accepts the exact end boundary.
    """

    def __init__(self, times, values):
        self.times = np.asarray(times, float)
        self.values = np.asarray(values, float)
        if len(self.times) < 2 or len(self.times) != len(self.values):
            raise ValueError("invalid carbon series")
        if (
            not np.isfinite(self.times).all()
            or not np.all(np.diff(self.times) == self.step)
            or self.step not in (300, 900, 1800)
            or not np.isfinite(self.values).all()
            or (self.values < 0).any()
        ):
            raise ValueError(
                "carbon series requires complete, finite 5/15/30-minute records"
            )
        self.start, self.end = self.times[0], self.times[-1] + self.step
        self.prefix = np.r_[0.0, np.cumsum(self.values * self.step)]

    @property
    def step(self):
        """Bin duration in seconds, including for older cached Carbon objects."""
        # Also works for old local pickles without changing their bin width.
        return float(self.times[1] - self.times[0])

    def at(self, time):
        """Return the bin's intensity in gCO2eq/kWh at a covered UTC instant."""
        if not self.start <= time < self.end:
            raise ValueError("carbon timestamp outside coverage")
        return float(self.values[int((time - self.start) // self.step)])

    def primitive(self, times):
        """Integrate intensity from coverage start to each UTC timestamp.

        Result units are (gCO2eq/kWh) × seconds, not emissions. Multiplication
        by job power and the conversion in profile_cost() produces kilograms.
        """
        times = np.asarray(times)
        if (times < self.start).any() or (times > self.end).any():
            raise ValueError("carbon integration outside coverage")
        indices = np.minimum(
            ((times - self.start) // self.step).astype(int), len(self.values) - 1
        )
        return self.prefix[indices] + self.values[indices] * (
            times - self.times[indices]
        )

    def integral(self, start, end):
        """Return integrated intensity-seconds over [start, end]."""
        return float(self.primitive(end) - self.primitive(start))

    def forecast(self, time, horizon=None):
        """Legacy previous-day forecast; horizon counts carbon bins, not seconds.

        Uses only bins strictly before time. Current v4 observations do not call
        this function; they use the last fully completed actual carbon bin.
        """
        # Kept for legacy diagnostics; the paper Eq. 3 state has no forecast.
        bins = int(86400 / self.step)
        horizon = bins if horizon is None else horizon
        indices = int((time - self.start) // self.step)
        prior = indices - bins + np.arange(horizon)
        if prior.min() < 0 or prior.max() >= indices:
            raise ValueError("insufficient causal forecast history")
        return self.values[prior].copy()


def profile_cost(outcome, carbon, start, left=0.0, right=None) -> tuple[float, float]:
    """Return (energy_kwh, provisional_emissions_kg) for an execution slice.

    start is the simulated UTC execution start. left/right are offsets in
    seconds since that start; None means the full runtime. Power is constant
    on each profile interval, while Carbon.primitive handles carbon-bin edges.
    No CPU/memory power is added to the supplied node-total profile.
    """
    right = outcome.runtime if right is None else min(right, outcome.runtime)
    left = max(0.0, left)
    if right <= left:
        return 0.0, 0.0
    interval_starts = np.maximum(outcome.edges[:-1], left)
    interval_ends = np.minimum(outcome.edges[1:], right)
    nonempty_intervals = interval_ends > interval_starts
    watts = outcome.watts[nonempty_intervals]
    # W × seconds / (1000 W/kW × 3600 seconds/hour) = kWh.
    energy_kwh = (
        np.dot(
            watts,
            interval_ends[nonempty_intervals] - interval_starts[nonempty_intervals],
        )
        / 3_600_000
    )
    intensity_seconds = carbon.primitive(
        start + interval_ends[nonempty_intervals]
    ) - carbon.primitive(start + interval_starts[nonempty_intervals])
    # The additional factor 1000 converts carbon's grams into kilograms.
    emissions_kg = np.dot(watts, intensity_seconds) / 3_600_000_000
    return float(energy_kwh), float(emissions_kg)


def cumulative_profile(outcome, carbon, start):
    """Return (relative_edges_seconds, cumulative_kwh, cumulative_kg).

    All three arrays have equal length and cumulative arrays begin at zero.
    Splitting at BOTH power-sample and carbon-bin edges gives an independent
    integration route for the accounting tests and real-May diagnostics.
    """
    end = start + outcome.runtime
    if start < carbon.start or end > carbon.end:
        raise ValueError("execution tail outside carbon coverage")
    carbon_edges = carbon.times[(carbon.times > start) & (carbon.times < end)] - start
    edges = np.unique(np.r_[outcome.edges, carbon_edges])
    power_indices = np.minimum(
        np.searchsorted(outcome.edges, edges[:-1], side="right") - 1,
        len(outcome.watts) - 1,
    )
    watts = outcome.watts[power_indices]
    carbon_intensity = carbon.values[
        np.minimum(
            ((start + edges[:-1] - carbon.start) // carbon.step).astype(int),
            len(carbon.values) - 1,
        )
    ]
    cumulative_energy_kwh = np.r_[0.0, np.cumsum(watts * np.diff(edges) / 3_600_000)]
    cumulative_emissions_kg = np.r_[
        0.0, np.cumsum(watts * carbon_intensity * np.diff(edges) / 3_600_000_000)
    ]
    return edges, cumulative_energy_kwh, cumulative_emissions_kg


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
    """Convert a UTC date string such as '2021-05-01' into Unix seconds."""
    return pd.Timestamp(value, tz="UTC").timestamp()


def features(request):
    """Return the seven features used only by the missing-power predictor.

    Order: log1p(nodes), log1p(cores), log1p(nonnegative GPUs), missing-GPU flag,
    log1p(time limit in seconds), sin(arrival time), cos(arrival time).
    This vector is NOT the D3QN observation; the environment builds that separately.
    """
    arrival_angle_radians = (request.submit % 86400) / 86400 * 2 * np.pi
    return [
        np.log1p(request.nodes),
        np.log1p(request.cores),
        np.log1p(max(0, request.gpus)),
        float(request.gpus < 0),
        np.log1p(request.walltime),
        np.sin(arrival_angle_radians),
        np.cos(arrival_angle_radians),
    ]


def derive_profile(values, start, runtime):
    """Provisional 20s grid, honoring UTC sample alignment, not stretching arrays."""
    values = np.array([np.nan if v is None else v for v in (values or [])], dtype=float)
    first_sample_offset = np.ceil(start / 20) * 20 - start
    expected_sample_count = max(
        0, int(np.floor((runtime - first_sample_offset) / 20)) + 1
    )
    if (
        len(values) != expected_sample_count
        or not len(values)
        or np.isfinite(values).mean() < 0.9
        or (values < 0).any()
    ):
        return None
    finite_samples = np.isfinite(values)
    values = np.interp(
        np.arange(len(values)), np.flatnonzero(finite_samples), values[finite_samples]
    )
    # Samples denote power at their timestamps. Extend first/last to actual
    # execution boundaries, retaining each interior UTC offset.
    edges = np.r_[0.0, first_sample_offset + np.arange(1, len(values)) * 20, runtime]
    # A reading exactly at completion has zero duration, not an extra 20s
    # interval. Drop that zero-width interval rather than rejecting the trace.
    positive_intervals = np.diff(edges) > 0
    return np.r_[0.0, edges[1:][positive_intervals]], values[positive_intervals].astype(
        np.float32
    )


def input_fingerprints(root):
    """List {path, sha256} for each input table and the carbon file.

    Paths are relative to the project root. These hashes protect cache/resume
    reproducibility; a changed source must not silently reuse old experiments.
    """
    root = Path(root)
    paths = sorted((root / "data/processed").glob("*/jobs*.parquet"))
    paths += [root / "data/external/carbon_emissions_data_15m.csv"]
    records = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        records.append(
            dict(path=str(path.relative_to(root)), sha256=digest.hexdigest())
        )
    return records


def read_carbon(root):
    """Read datetime/carbonIntensity/zone from the external IT-NO carbon file.

    The historical filename contains '15m', but actual cadence is validated
    from timestamps and can be five minutes. Never infer cadence from the name.
    """
    frame = pd.read_csv(Path(root) / "data/external/carbon_emissions_data_15m.csv")
    if frame.zone.nunique() != 1 or frame.zone.iloc[0] != "IT-NO":
        raise ValueError("expected IT-NO carbon only")
    return Carbon(
        pd.to_datetime(frame.datetime, utc=True).astype("int64").to_numpy() / 1e9,
        frame.carbonIntensity.to_numpy(),
    )


def prepare(root, final=False):
    """Load a saved prepared-data bundle, or build it from the source tables.

    Return mapping:
        jobs: sorted list[Job], ordered by (submission time, job_id).
        carbon: Carbon intensity series, including execution-tail coverage.
        capacity: count of distinct nodes seen in executions starting before June.
        allocations: {job_id: original_node_labels}, for warm work/history only.
        node_labels: sorted original labels backing the logical node inventory.
        manifest: input hashes, filtering counts, fit cutoff and assumptions.

    final=False fits usable May outcomes finishing before May 22. final=True
    fits eligible May outcomes finishing before June 1. June/July may be present
    in the shared bundle but never fit the predictor. Only missing power is
    predicted: duration remains the explicitly known recorded run_time.

    Cache format stays vc_v3 for backward compatibility; training protocol v4
    does not duplicate or rename these immutable data files.
    """
    root = Path(root)
    cache = root / "results/cache"
    cache.mkdir(parents=True, exist_ok=True)
    tag = "final" if final else "selection"
    output = cache / f"{tag}_vc_v3.pkl"
    fingerprints = input_fingerprints(root)
    if output.exists():
        with output.open("rb") as handle:
            result = pickle.load(handle)
        if result["manifest"]["files"] != fingerprints:
            raise ValueError(
                "job/carbon inputs changed: use a new preparation cache; old results were not modified"
            )
        return result
    carbon = read_carbon(root)
    paths = sorted((root / "data/processed").glob("*/jobs*.parquet"))
    metadata = []
    requests = []
    outcomes = []
    used_ids = set()
    nodes = set()
    allocations = {}
    quality = dict(
        records=0,
        preempted=0,
        malformed=0,
        missing_gpu=0,
        profile_grid_usable=0,
        estimated_power=0,
        unknown_requested_nodes=True,
    )
    for path in paths:
        print("Preparing", path.name, flush=True)
        sha = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                sha.update(chunk)
        metadata.append(dict(path=str(path.relative_to(root)), sha256=sha.hexdigest()))
        source_columns = [
            "job_id",
            "submit_time",
            "start_time",
            "end_time",
            "run_time",
            "time_limit",
            "num_nodes_alloc",
            "num_cores_alloc",
            "num_gpus_req",
            "nodes",
            "job_state",
            "node_power_consumption",
        ]
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=source_columns
        ):
            for row in batch.to_pylist():
                quality["records"] += 1
                if row["job_id"] in used_ids:
                    raise ValueError("duplicate job_id across input files")
                used_ids.add(row["job_id"])
                allocations[row["job_id"]] = row["nodes"]
                if row["job_state"] == "PREEMPTED":
                    quality["preempted"] += 1
                    continue
                submit, start, end = (
                    row[k].timestamp()
                    for k in ("submit_time", "start_time", "end_time")
                )
                runtime = row["run_time"]
                demand = row["num_nodes_alloc"]
                if not (
                    submit <= start < end
                    and runtime == end - start
                    and demand > 0
                    and row["time_limit"] > 0
                ):
                    quality["malformed"] += 1
                    continue
                if start < timestamp("2021-06-01"):
                    nodes.update(row["nodes"])
                gpu = row["num_gpus_req"]
                if gpu is None:
                    quality["missing_gpu"] += 1
                request = Request(
                    row["job_id"],
                    submit,
                    demand,
                    row["num_cores_alloc"],
                    -1.0 if gpu is None else float(gpu),
                    row["time_limit"] * 60.0,
                    0.0,
                    0.0,
                )
                profile = derive_profile(row["node_power_consumption"], start, runtime)
                if profile is None:
                    outcome = Outcome(
                        runtime,
                        np.array([0.0, runtime]),
                        np.array([np.nan]),
                        "estimated",
                        start,
                        end,
                        row["job_state"],
                    )
                else:
                    quality["profile_grid_usable"] += 1
                    outcome = Outcome(
                        runtime,
                        *profile,
                        "trace_provisional",
                        start,
                        end,
                        row["job_state"],
                    )
                requests.append(request)
                outcomes.append(outcome)
    capacity = len(nodes)
    print("Fitting May power predictor", tag, "records", len(requests), flush=True)
    # Outcomes finishing beyond the fitting cutoff are purged, even if submitted
    # earlier. The final predictor uses May outcomes only.
    cutoff = timestamp("2021-06-01" if final else "2021-05-22")
    fitting_mask = np.array(
        [
            timestamp("2021-05-01") <= job_request.submit < cutoff
            and job_outcome.original_end < cutoff
            for job_request, job_outcome in zip(requests, outcomes)
        ]
    )
    predictor_features = np.array(
        [features(job_request) for job_request in requests], np.float32
    )
    durations = np.array([job_outcome.runtime for job_outcome in outcomes])
    # Eq. 3 supplies JL: this reference experiment explicitly assumes known
    # recorded duration. It does NOT claim that duration is known in production.
    known_durations = durations
    mean_power = np.array(
        [
            (
                float(
                    np.dot(job_outcome.watts, np.diff(job_outcome.edges))
                    / job_outcome.runtime
                )
                if job_outcome.quality != "estimated"
                else np.nan
            )
            for job_outcome in outcomes
        ]
    )
    usable_power_mask = fitting_mask & np.isfinite(mean_power) & (mean_power > 0)
    if usable_power_mask.sum() < 100:
        raise ValueError("insufficient usable training power traces")
    power_model = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=15, l2_regularization=1.0, random_state=0
    )
    power_model.fit(
        predictor_features[usable_power_mask], np.log1p(mean_power[usable_power_mask])
    )
    predicted_power = np.maximum(1.0, np.expm1(power_model.predict(predictor_features)))
    jobs = []
    for job_request, job_outcome, known_duration, power_estimate in zip(
        requests, outcomes, known_durations, predicted_power
    ):
        if job_outcome.quality == "estimated":
            quality["estimated_power"] += 1
            job_outcome = replace(
                job_outcome, watts=np.array([power_estimate], np.float32)
            )
        jobs.append(
            Job(
                replace(
                    job_request,
                    predicted_runtime=float(known_duration),
                    predicted_power_w=float(power_estimate),
                ),
                job_outcome,
            )
        )
    jobs.sort(key=lambda j: (j.request.submit, j.request.job_id))
    metrics = dict(
        runtime="recorded run_time; known-length/oracle simulation assumption; no runtime predictor",
        carbon_bin_seconds=carbon.step,
    )
    manifest = dict(
        quality=quality,
        capacity=capacity,
        fitting_jobs=int(fitting_mask.sum()),
        fitting_end_utc=pd.Timestamp(cutoff, unit="s", tz="UTC").isoformat(),
        final=final,
        metrics=metrics,
        files=fingerprints,
        preparation_version="vc_v3",
        energy_status="PROVISIONAL: W extraction/sums checked; shared-node attribution and sample alignment remain unresolved",
        energy_assumptions=dict(
            unit="W",
            sampling_seconds=20,
            aggregate="sum of allocated node input power",
            grid_alignment="UTC multiples of 20 seconds",
            cooling=False,
        ),
        resource_model="FIFO GPU branches in virtual clusters; GPU requests or flagged node*4 proxies; warm shared-node union",
        data_censoring="only jobs present in supplied execution-partitioned files are modeled; initial historical queued jobs outside the arrival cohort are omitted",
        predictor_metrics_are_holdout=not final,
    )
    model_path = root / f"models/trained/{tag}_vc_power.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as handle:
        pickle.dump(dict(power=power_model, manifest=manifest), handle)
    result = dict(
        jobs=jobs,
        carbon=carbon,
        capacity=capacity,
        manifest=manifest,
        allocations=allocations,
        node_labels=sorted(nodes),
    )
    with output.open("wb") as handle:
        pickle.dump(result, handle, protocol=5)
    (cache / f"{tag}_vc_v3_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return result
