"""Data loading, strict dataset validation, and exact carbon/PUE integration.

Implements workload tuples (Eq. 1) and carbon-intensity integration (Eq. 8)
for Wang et al., "Multi-Objective Low-Carbon Scheduling Method for Data Centers
Based on Ensemble Reinforcement Learning" (IEEE Trans. Smart Grid, Jan. 2026).

Dataset audit & cleaning safeguards for CINECA Marconi100 + IT-NO carbon data:
- Rejects PREEMPTED jobs (non-preemptive model), malformed timestamps/runtimes,
  node-list mismatches, and inconsistent GPU requests (e.g., num_gpus_req > 4 * nodes).
- Supports explicit GPU-request filtering (`requested_only`, `proxy_missing`,
  `all_with_proxy`) so CPU-only (0-GPU) or missing-GPU rows are never silently
  conflated with verified GPU requests.
- Validates the IT-NO carbon CSV (single zone, zero nulls/duplicates, monotonic
  5/15/30-min cadence) and wraps the final 24h diurnal cycle on extreme tails.
- Supports optional trace power (`node_power_consumption` with empirical median
  W/GPU fallback for missing short-job traces) and optional real 1-minute
  facility PUE from `facility_power_*.parquet`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Core data structures (Eq. 1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Request:
    """Job submission attributes (Eq. 1: J_id, J_at, J_gpu, plus trace metadata)."""

    job_id: int
    submit: float  # J_at: submission timestamp, UTC Unix seconds
    nodes: int  # allocated node count from trace
    cores: int  # allocated core count from trace
    gpus: int  # J_gpu: positive integer GPU count required
    walltime: float  # requested time limit in seconds
    gpu_source: str = "requested"  # "requested", "missing_gpu_proxy", "cpu_only_proxy"


@dataclass(frozen=True)
class Outcome:
    """Job execution properties (Eq. 1: J_L, plus historical trace timestamps)."""

    runtime: float  # J_L: job length in seconds
    original_start: float  # historical start time (UTC Unix seconds)
    original_end: float  # historical end time (UTC Unix seconds)
    state: str = "COMPLETED"
    edges: np.ndarray | None = None  # optional trace power edges (seconds from start)
    watts: np.ndarray | None = None  # optional trace power readings (W)
    quality: str = "paper_600w"  # "paper_600w", "trace_provisional", "empirical_fallback"


@dataclass(frozen=True)
class Job:
    """One computational job tuple Job_i = (J_id, J_at, J_gpu, J_L) (Eq. 1)."""

    request: Request
    outcome: Outcome

    @property
    def job_id(self) -> int:
        return self.request.job_id

    @property
    def submit(self) -> float:
        return self.request.submit

    @property
    def gpus(self) -> int:
        return self.request.gpus

    @property
    def runtime(self) -> float:
        return self.outcome.runtime


# ---------------------------------------------------------------------------
# Carbon intensity curve Gamma(t) and optional PUE series
# ---------------------------------------------------------------------------


class Carbon:
    """Regularly sampled grid carbon-intensity curve Gamma(t) in gCO2/kWh.

    Uses exact piecewise-constant prefix-sum integration over the reporting
    bins (5/15/30-minute intervals, matching Section IV-A's discrete summation
    approximation of Eq. 8).
    """

    def __init__(self, times, values):
        self.times = np.asarray(times, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        if len(self.times) < 2 or len(self.times) != len(self.values):
            raise ValueError("invalid carbon series: need at least 2 matching samples")
        step = float(self.times[1] - self.times[0])
        if (
            not np.isfinite(self.times).all()
            or not np.all(np.diff(self.times) == step)
            or step not in (300.0, 900.0, 1800.0)
            or not np.isfinite(self.values).all()
            or (self.values < 0).any()
        ):
            raise ValueError(
                "carbon series requires complete, finite 5/15/30-minute records"
            )
        self._step = step
        self.start = float(self.times[0])
        self.end = float(self.times[-1] + step)
        self.prefix = np.r_[0.0, np.cumsum(self.values * step)]

        bins_per_day = int(round(86400.0 / step))
        self._wrap_bins = min(bins_per_day, len(self.values))
        self._wrap_duration = self._wrap_bins * step
        self._wrap_start_idx = len(self.values) - self._wrap_bins
        self._wrap_start_time = float(self.times[self._wrap_start_idx])
        self._wrap_day_integral = float(
            self.prefix[-1] - self.prefix[self._wrap_start_idx]
        )

    @property
    def step(self) -> float:
        return self._step

    def at(self, t: float, allow_wrap: bool = True) -> float:
        """Return Gamma(t) in gCO2/kWh at UTC timestamp t."""
        if t < self.start:
            raise ValueError(f"carbon timestamp {t} precedes coverage start {self.start}")
        if t < self.end:
            idx = int((t - self.start) // self._step)
            return float(self.values[idx])
        if not allow_wrap:
            raise ValueError(f"carbon timestamp {t} exceeds coverage end {self.end}")
        offset = (t - self.end) % self._wrap_duration
        idx = min(self._wrap_start_idx + int(offset // self._step), len(self.values) - 1)
        return float(self.values[idx])

    def primitive(self, times, allow_wrap: bool = True) -> np.ndarray:
        """Integral of Gamma(tau) from self.start to each t in (gCO2/kWh)*seconds."""
        arr = np.asarray(times, dtype=np.float64)
        scalar = arr.ndim == 0
        flat = np.atleast_1d(arr)
        if (flat < self.start).any():
            raise ValueError("carbon integration precedes coverage start")
        if not allow_wrap and (flat > self.end).any():
            raise ValueError("carbon integration exceeds coverage end")

        out = np.empty_like(flat, dtype=np.float64)
        in_range = flat <= self.end
        if in_range.any():
            t_in = flat[in_range]
            idx = np.minimum(
                ((t_in - self.start) // self._step).astype(np.int64),
                len(self.values) - 1,
            )
            out[in_range] = self.prefix[idx] + self.values[idx] * (
                t_in - self.times[idx]
            )
        if (~in_range).any():
            t_over = flat[~in_range]
            excess = t_over - self.end
            full_cycles = np.floor(excess / self._wrap_duration)
            rem = excess - full_cycles * self._wrap_duration
            mapped_t = self._wrap_start_time + rem
            idx = np.minimum(
                ((mapped_t - self.start) // self._step).astype(np.int64),
                len(self.values) - 1,
            )
            partial = (
                self.prefix[idx]
                + self.values[idx] * (mapped_t - self.times[idx])
                - self.prefix[self._wrap_start_idx]
            )
            out[~in_range] = (
                self.prefix[-1] + full_cycles * self._wrap_day_integral + partial
            )
        return float(out[0]) if scalar else out

    def integrate_hours(self, starts, ends, allow_wrap: bool = True) -> np.ndarray:
        """Compute integral_{st_k}^{et_k} Gamma(t) dt in (gCO2/kWh)*hours."""
        starts = np.asarray(starts, dtype=np.float64)
        ends = np.asarray(ends, dtype=np.float64)
        if (ends < starts).any():
            raise ValueError("integration end precedes start")
        return (
            self.primitive(ends, allow_wrap=allow_wrap)
            - self.primitive(starts, allow_wrap=allow_wrap)
        ) / 3600.0


class PUESeries:
    """1-minute facility PUE series loaded from facility_power_*.parquet."""

    def __init__(self, times, values):
        self.times = np.asarray(times, dtype=np.float64)
        self.values = np.asarray(values, dtype=np.float64)
        if len(self.times) < 2 or len(self.times) != len(self.values):
            raise ValueError("invalid PUE series")
        if not np.all(np.diff(self.times) > 0) or not np.isfinite(self.values).all():
            raise ValueError("PUE series must be strictly increasing and finite")
        self.start = float(self.times[0])
        self.end = float(self.times[-1])
        self.mean_pue = float(self.values.mean())

    def mean_over(self, starts, ends) -> np.ndarray:
        """Return midpoint PUE value for each [start, end] interval (clamped at bounds)."""
        mids = 0.5 * (np.asarray(starts, dtype=np.float64) + np.asarray(ends, dtype=np.float64))
        idx = np.clip(np.searchsorted(self.times, mids, side="right") - 1, 0, len(self.values) - 1)
        return self.values[idx]


def gpu_branch_cost(
    starts,
    ends,
    carbon: Carbon,
    gpu_power_watts: float = 600.0,
    allow_wrap: bool = True,
    pue: PUESeries | None = None,
) -> tuple[float, float]:
    """Compute (energy_kwh, emissions_g) across GPU branches using fixed GPU power.

    Implements Eq. (8) & Section IV-C (600W = 0.6 kW per GPU) before multiplying
    by VC_j^{CI}. Optionally scales by facility PUE when `pue` is provided.
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    kw_per_gpu = float(gpu_power_watts) / 1000.0
    durations_h = (ends - starts) / 3600.0
    ci_hours = carbon.integrate_hours(starts, ends, allow_wrap=allow_wrap)
    pue_mult = pue.mean_over(starts, ends) if pue is not None else 1.0
    energy_kwh = float(np.sum(durations_h * pue_mult) * kw_per_gpu)
    emissions_g = float(np.sum(ci_hours * pue_mult) * kw_per_gpu)
    return energy_kwh, emissions_g


def profile_cost(
    outcome: Outcome,
    carbon: Carbon,
    start: float,
    left: float = 0.0,
    right: float | None = None,
    allow_wrap: bool = True,
    pue: PUESeries | None = None,
) -> tuple[float, float]:
    """Return (energy_kwh, emissions_kg) for an optional trace power profile slice."""
    if outcome.edges is None or outcome.watts is None:
        raise ValueError("outcome does not contain a trace power profile")
    right = outcome.runtime if right is None else min(right, outcome.runtime)
    left = max(0.0, left)
    if right <= left:
        return 0.0, 0.0
    interval_starts = np.maximum(outcome.edges[:-1], left)
    interval_ends = np.minimum(outcome.edges[1:], right)
    nonempty = interval_ends > interval_starts
    watts = outcome.watts[nonempty]
    t0 = start + interval_starts[nonempty]
    t1 = start + interval_ends[nonempty]
    pue_mult = pue.mean_over(t0, t1) if pue is not None else 1.0
    energy_kwh = (
        np.dot(watts * pue_mult, interval_ends[nonempty] - interval_starts[nonempty])
        / 3_600_000.0
    )
    intensity_seconds = carbon.primitive(t1, allow_wrap=allow_wrap) - carbon.primitive(
        t0, allow_wrap=allow_wrap
    )
    emissions_kg = np.dot(watts * pue_mult, intensity_seconds) / 3_600_000_000.0
    return float(energy_kwh), float(emissions_kg)


def derive_profile(values, start: float, runtime: float):
    """Extract 20s-aligned trace power profile when valid, else return None."""
    values = np.array([np.nan if v is None else v for v in (values or [])], dtype=float)
    first_offset = math.ceil(start / 20.0) * 20.0 - start
    expected = max(0, int(math.floor((runtime - first_offset) / 20.0)) + 1)
    if (
        len(values) != expected
        or not len(values)
        or np.isfinite(values).mean() < 0.9
        or (values < 0).any()
    ):
        return None
    finite = np.isfinite(values)
    values = np.interp(np.arange(len(values)), np.flatnonzero(finite), values[finite])
    edges = np.r_[0.0, first_offset + np.arange(1, len(values)) * 20.0, runtime]
    positive = np.diff(edges) > 0
    return (
        np.r_[0.0, edges[1:][positive]],
        values[positive].astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Dataset loading from M100 parquet tables + IT-NO carbon CSV
# ---------------------------------------------------------------------------


def timestamp(value: str) -> float:
    """Convert a UTC date/datetime string such as '2021-05-01' into Unix seconds."""
    return float(pd.Timestamp(value, tz="UTC").timestamp())


def read_carbon(root: str | Path) -> Carbon:
    """Load and validate grid carbon intensity from data/external/carbon_emissions_data_15m.csv."""
    path = Path(root) / "data/external/carbon_emissions_data_15m.csv"
    frame = pd.read_csv(path, usecols=["datetime", "carbonIntensity", "zone"])
    if frame.empty or frame["zone"].isna().any() or frame["zone"].nunique() != 1:
        raise ValueError("carbon CSV must contain one complete nonempty zone series")
    if frame["carbonIntensity"].isna().any() or frame["datetime"].isna().any():
        raise ValueError("carbon CSV contains null timestamps or intensity values")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True)
    if frame["datetime"].duplicated().any():
        raise ValueError("carbon CSV contains duplicate timestamps")
    frame = frame.sort_values("datetime")
    times = frame["datetime"].astype("int64").to_numpy() / 1e9
    values = frame["carbonIntensity"].to_numpy(dtype=np.float64)
    return Carbon(times, values)


def read_pue(root: str | Path) -> PUESeries | None:
    """Load 1-minute facility PUE from data/processed/*/facility_power_*.parquet."""
    paths = sorted((Path(root) / "data/processed").glob("*/facility_power_*.parquet"))
    if not paths:
        return None
    frames = [pd.read_parquet(p, columns=["timestamp", "pue"]) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    # Physically valid PUE lies in [1.0, 3.0]; interpolate the ~0.2% missing readings
    pue_vals = pd.to_numeric(df["pue"], errors="coerce")
    pue_vals = pue_vals.where((pue_vals >= 1.0) & (pue_vals <= 3.0))
    pue_vals = pue_vals.interpolate(method="linear").bfill().ffill()
    if pue_vals.isna().any():
        return None
    times = df["timestamp"].astype("int64").to_numpy() / 1e9
    return PUESeries(times, pue_vals.to_numpy(dtype=np.float64))


def resolve_gpu_demand(
    num_gpus_req,
    num_nodes_alloc: int,
    gpus_per_node: int = 4,
    gpu_filter: str = "requested_only",
) -> tuple[int | None, str]:
    """Validate and resolve a job's GPU demand J_i^{gpu}.

    Returns (gpu_count_or_None, category):
    - Inconsistent requests (< 0, non-integer, or > num_nodes_alloc * gpus_per_node)
      are ALWAYS rejected as (None, "inconsistent_gpu").
    - `gpu_filter == "requested_only"`: keeps only verified positive GPU requests.
    - `gpu_filter == "proxy_missing"`: keeps verified positive requests and proxies
      missing (NaN) requests as num_nodes_alloc * gpus_per_node, skipping CPU-only (0).
    - `gpu_filter == "all_with_proxy"`: proxies both missing and 0-GPU requests.
    """
    if gpu_filter not in ("requested_only", "proxy_missing", "all_with_proxy"):
        raise ValueError(f"unknown gpu_filter: {gpu_filter}")
    max_gpus = int(num_nodes_alloc) * int(gpus_per_node)

    if num_gpus_req is not None and not pd.isna(num_gpus_req):
        val = float(num_gpus_req)
        if not np.isfinite(val) or val < 0 or val != int(val) or int(val) > max_gpus:
            return None, "inconsistent_gpu"
        if val > 0:
            return int(val), "requested"
        # Explicit CPU-only request (num_gpus_req == 0)
        if gpu_filter == "all_with_proxy":
            return max_gpus, "cpu_only_proxy"
        return None, "cpu_only_skipped"

    # Missing GPU request (NaN)
    if gpu_filter in ("proxy_missing", "all_with_proxy"):
        return max_gpus, "missing_gpu_proxy"
    return None, "missing_gpu_skipped"


def input_fingerprints(root: str | Path) -> list[dict[str, str]]:
    """Return SHA-256 digests of the input parquet tables and carbon CSV."""
    root = Path(root)
    paths = sorted((root / "data/processed").glob("*/jobs*.parquet"))
    paths += sorted((root / "data/processed").glob("*/facility_power_*.parquet"))
    carbon_path = root / "data/external/carbon_emissions_data_15m.csv"
    if carbon_path.exists():
        paths.append(carbon_path)
    records = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        records.append(
            {"path": str(path.relative_to(root)), "sha256": digest.hexdigest()}
        )
    return records


def load_dataset(
    root: str | Path,
    gpus_per_node: int = 4,
    load_power_profiles: bool = False,
    gpu_filter: str = "requested_only",
    completed_only: bool = False,
    load_pue: bool = False,
    use_cache: bool = True,
) -> dict:
    """Load validated jobs, carbon series, and optional PUE into a reusable bundle."""
    root = Path(root)
    cache_dir = root / "results/cache"
    tag = (
        f"edrl_v2_{'trace' if load_power_profiles else 'paper'}"
        f"_g{gpus_per_node}_{gpu_filter}"
        f"{'_comp' if completed_only else ''}"
        f"{'_pue' if load_pue else ''}"
    )
    cache_path = cache_dir / f"{tag}.pkl"
    fingerprints = input_fingerprints(root)

    if use_cache and cache_path.exists():
        with cache_path.open("rb") as handle:
            cached = pickle.load(handle)
        if cached.get("manifest", {}).get("files") == fingerprints:
            return cached

    carbon = read_carbon(root)
    pue = read_pue(root) if load_pue else None
    paths = sorted((root / "data/processed").glob("*/jobs*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No job parquet files found under {root}/data/processed")

    columns = [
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
    ]
    if load_power_profiles:
        columns.append("node_power_consumption")

    jobs: list[Job] = []
    allocations: dict[int, list[int]] = {}
    all_nodes: set[int] = set()
    seen_ids: set[int] = set()
    watts_per_gpu_samples: list[float] = []
    counts = dict(
        records=0,
        duplicate_id=0,
        preempted=0,
        non_completed_skipped=0,
        malformed=0,
        inconsistent_gpu=0,
        cpu_only_skipped=0,
        missing_gpu_skipped=0,
        requested=0,
        missing_gpu_proxy=0,
        cpu_only_proxy=0,
        trace_power=0,
        empirical_fallback_power=0,
    )

    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                counts["records"] += 1
                jid = int(row["job_id"])
                if jid in seen_ids:
                    counts["duplicate_id"] += 1
                    continue
                seen_ids.add(jid)

                state = str(row["job_state"])
                if state == "PREEMPTED":
                    counts["preempted"] += 1
                    continue
                if completed_only and state != "COMPLETED":
                    counts["non_completed_skipped"] += 1
                    continue

                submit_dt = row["submit_time"]
                start_dt = row["start_time"]
                end_dt = row["end_time"]
                if submit_dt is None or start_dt is None or end_dt is None:
                    counts["malformed"] += 1
                    continue
                submit = submit_dt.timestamp()
                start = start_dt.timestamp()
                end = end_dt.timestamp()
                runtime = float(row["run_time"]) if row["run_time"] is not None else -1.0
                nodes_alloc = int(row["num_nodes_alloc"] or 0)
                node_list = list(row["nodes"] or [])

                if not (
                    submit <= start < end
                    and runtime > 0
                    and abs(runtime - (end - start)) < 1e-6
                    and nodes_alloc > 0
                    and len(node_list) == nodes_alloc
                ):
                    counts["malformed"] += 1
                    continue

                # Record full physical cluster node inventory across valid rows
                all_nodes.update(node_list)

                gpus, gpu_source = resolve_gpu_demand(
                    row["num_gpus_req"], nodes_alloc, gpus_per_node, gpu_filter=gpu_filter
                )
                counts[gpu_source] += 1
                if gpus is None:
                    continue

                allocations[jid] = node_list
                walltime = float(row["time_limit"] or 0.0) * 60.0
                cores = int(row["num_cores_alloc"] or 0)

                edges = watts = None
                quality = "paper_600w"
                if load_power_profiles:
                    prof = derive_profile(
                        row.get("node_power_consumption"), start, runtime
                    )
                    if prof is not None:
                        edges, watts = prof
                        quality = "trace_provisional"
                        counts["trace_power"] += 1
                        mean_w = float(np.dot(watts, np.diff(edges)) / runtime)
                        if mean_w > 0:
                            watts_per_gpu_samples.append(mean_w / gpus)
                    else:
                        quality = "empirical_fallback"
                        counts["empirical_fallback_power"] += 1

                req = Request(
                    job_id=jid,
                    submit=submit,
                    nodes=nodes_alloc,
                    cores=cores,
                    gpus=gpus,
                    walltime=walltime,
                    gpu_source=gpu_source,
                )
                out = Outcome(
                    runtime=runtime,
                    original_start=start,
                    original_end=end,
                    state=state,
                    edges=edges,
                    watts=watts,
                    quality=quality,
                )
                jobs.append(Job(req, out))

    # Populate missing trace power profiles with empirical median W/GPU (no sklearn needed)
    empirical_watts_per_gpu = (
        float(np.median(watts_per_gpu_samples)) if watts_per_gpu_samples else 300.0
    )
    if load_power_profiles and counts["empirical_fallback_power"] > 0:
        for idx, job in enumerate(jobs):
            if job.outcome.quality == "empirical_fallback":
                est_w = max(1.0, empirical_watts_per_gpu * job.gpus)
                out = Outcome(
                    runtime=job.outcome.runtime,
                    original_start=job.outcome.original_start,
                    original_end=job.outcome.original_end,
                    state=job.outcome.state,
                    edges=np.array([0.0, job.outcome.runtime], dtype=np.float64),
                    watts=np.array([est_w], dtype=np.float32),
                    quality="empirical_fallback",
                )
                jobs[idx] = Job(job.request, out)

    jobs.sort(key=lambda j: (j.request.submit, j.request.job_id))
    node_labels = sorted(all_nodes)
    capacity = len(node_labels)
    manifest = dict(
        counts=counts,
        valid_jobs=len(jobs),
        capacity_nodes=capacity,
        capacity_gpus=capacity * gpus_per_node,
        gpus_per_node=gpus_per_node,
        gpu_filter=gpu_filter,
        completed_only=completed_only,
        carbon_step_seconds=carbon.step,
        load_power_profiles=load_power_profiles,
        empirical_watts_per_gpu=empirical_watts_per_gpu if load_power_profiles else None,
        mean_pue=pue.mean_pue if pue is not None else None,
        files=fingerprints,
    )
    bundle = dict(
        jobs=jobs,
        carbon=carbon,
        pue=pue,
        capacity=capacity,
        total_gpus=capacity * gpus_per_node,
        allocations=allocations,
        node_labels=node_labels,
        manifest=manifest,
    )
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as handle:
            pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return bundle


def case_jobs(bundle: dict, day: str) -> tuple[list[Job], list[Job]]:
    """Return (day_arrival_jobs, pre_day_warm_jobs) for a UTC date string.

    Matches Section II-B & IV-A:
    - day_arrival_jobs: jobs arriving during [day 00:00 UTC, day+1 00:00 UTC).
    - pre_day_warm_jobs: jobs that started before day 00:00 UTC and finish after it.
    """
    start = timestamp(day)
    end = start + 86400.0
    arrivals = [j for j in bundle["jobs"] if start <= j.request.submit < end]
    warm = [
        j
        for j in bundle["jobs"]
        if j.outcome.original_start < start < j.outcome.original_end
    ]
    return arrivals, warm
