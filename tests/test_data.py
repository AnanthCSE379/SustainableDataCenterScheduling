"""Data preparation, physical integration and existing-cache compatibility."""

from datetime import datetime, timezone, timedelta
import importlib
import pickle
import numpy as np
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
from src.data import (
    Carbon,
    Outcome,
    Request,
    Job,
    profile_cost,
    derive_profile,
    prepare,
)


def cumulative_profile(outcome, carbon, start):
    """Independent test oracle: split at both boundaries and sample midpoints."""
    end = start + outcome.runtime
    carbon_edges = carbon.times[(carbon.times > start) & (carbon.times < end)] - start
    edges = np.unique(np.r_[outcome.edges, carbon_edges])
    midpoints = (edges[:-1] + edges[1:]) / 2
    power_indices = np.searchsorted(outcome.edges, midpoints, side="right") - 1
    energy = outcome.watts[power_indices] * np.diff(edges) / 3_600_000
    intensity = np.array([carbon.at(start + time) for time in midpoints])
    return (
        edges,
        np.r_[0.0, np.cumsum(energy)],
        np.r_[0.0, np.cumsum(energy * intensity / 1000)],
    )


def test_cached_integrals_match_independent_integration():
    rng = np.random.default_rng(27)
    c = Carbon(np.arange(0, 86400, 900), rng.uniform(100, 400, 96))
    edges = np.r_[0, np.arange(17, 4000, 20), 4000]
    o = Outcome(
        4000,
        edges,
        rng.uniform(100, 5000, len(edges) - 1),
        "trace_provisional",
        0,
        4000,
        "COMPLETED",
    )
    xx, ee, cc = cumulative_profile(o, c, 101)
    for _ in range(100):
        lo, hi = np.sort(rng.uniform(0, 4000, 2))
        energy, kg = profile_cost(o, c, 101, lo, hi)
        cached = (
            np.interp(hi, xx, ee) - np.interp(lo, xx, ee),
            np.interp(hi, xx, cc) - np.interp(lo, xx, cc),
        )
        assert cached == pytest.approx((energy, kg), rel=1e-10, abs=1e-10)


def test_power_arrays_are_not_stretched_or_zero_filled():
    assert derive_profile([], 0, 60) is None
    assert derive_profile([1000], 0, 600) is None
    assert derive_profile([1000, None, 1000, 1000], 0, 60) is None
    edges, values = derive_profile([1000, 2000, 3000], 2, 58)
    assert np.array_equal(edges, [0, 38, 58])
    assert np.array_equal(values, [1000, 2000])


@pytest.mark.parametrize("step", [300, 900, 1800])
def test_carbon_resolution_and_boundary_integrals(step):
    c = Carbon(np.arange(0, 86400, step), np.full(86400 // step, 200.0))
    assert c.step == step and c.end == 86400
    assert c.primitive(86399) - c.primitive(1) == pytest.approx(200 * 86398)
    o = Outcome(
        4000,
        np.array([0.0, 17.0, 4000.0]),
        np.array([1000.0, 2000.0]),
        "estimated",
        0,
        4000,
        "COMPLETED",
    )
    edges, ee, cc = cumulative_profile(o, c, 101)
    assert (ee[-1], cc[-1]) == pytest.approx(profile_cost(o, c, 101))


def test_carbon_rejects_gaps_duplicates_and_nonfinite():
    for times, values in [
        ([0, 300, 900], [1, 2, 3]),
        ([0, 300, 300], [1, 2, 3]),
        ([0, 300], [1, np.nan]),
    ]:
        with pytest.raises(ValueError):
            Carbon(times, values)


def test_raw_preparation_fits_only_may_power_and_supplies_known_length(tmp_path):
    folder = tmp_path / "data/processed/21_05"
    folder.mkdir(parents=True)
    may = datetime(2021, 5, 1, tzinfo=timezone.utc)
    june = datetime(2021, 6, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(123):
        start = (may if i < 120 else june) + timedelta(seconds=i * 80)
        rows.append(
            dict(
                job_id=i,
                submit_time=start,
                start_time=start,
                end_time=start + timedelta(seconds=60),
                run_time=60,
                time_limit=10,
                num_nodes_alloc=1,
                num_cores_alloc=4,
                num_gpus_req=4,
                nodes=[10],
                job_state="COMPLETED",
                node_power_consumption=(
                    [] if i == 122 else [1000.0 if i < 120 else 1.0e9] * 4
                ),
            )
        )
    pq.write_table(pa.Table.from_pylist(rows), folder / "jobs_fixture.parquet")
    external = tmp_path / "data/external"
    external.mkdir(parents=True)
    (external / "carbon_emissions_data_15m.csv").write_text(
        "zone,datetime,carbonIntensity\nIT-NO,2021-05-01T00:00:00Z,100\nIT-NO,2021-05-01T00:05:00Z,200\n"
    )
    bundle = prepare(tmp_path)
    assert bundle["manifest"]["fitting_jobs"] == 120
    assert bundle["carbon"].step == 300
    assert len(bundle["manifest"]["files"]) == 2
    assert all(j.outcome.runtime == 60 for j in bundle["jobs"])
    # June's 1e9-W examples cannot move the constant 1000-W May prediction.
    assert bundle["jobs"][-1].outcome.quality == "estimated"
    assert bundle["jobs"][-1].outcome.watts == pytest.approx([1000])
    with (tmp_path / "models/trained/selection_vc_power.pkl").open("rb") as handle:
        models = pickle.load(handle)
    assert "runtime" not in models and "power" in models
    assert prepare(tmp_path)["manifest"] == bundle["manifest"]


def test_legacy_cache_module_names_still_load():
    legacy = "sustainable_data_center_scheduling.data.contracts"
    assert importlib.import_module(legacy).Request is Request
    request = Request(1, 86400, 1, 4, 1, 600)
    outcome = Outcome(
        60,
        np.array([0.0, 60.0]),
        np.array([1000.0]),
        "estimated",
        86400,
        86460,
        "COMPLETED",
    )
    job = Job(request, outcome)
    classes = (Request, Outcome, Job)
    old = [cls.__module__ for cls in classes]
    try:
        for cls in classes:
            cls.__module__ = legacy
        serialized = pickle.dumps(job)
    finally:
        for cls, name in zip(classes, old):
            cls.__module__ = name
    restored = pickle.loads(serialized)
    assert isinstance(restored, Job) and restored.request == request
    assert np.array_equal(restored.outcome.watts, outcome.watts)
