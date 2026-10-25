import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from eda import (
    load_carbon,
    daily_jobs,
    hourly_power,
    generate,
    interval_hourly,
    scheduling_features,
    cohort_summary,
)


def test_carbon_detects_five_minutes_and_breaks_missing_bins(tmp_path):
    path = tmp_path / "carbon.csv"
    pd.DataFrame(
        dict(
            zone=["IT-NO"] * 3,
            datetime=[
                "2021-05-01T00:00:00Z",
                "2021-05-01T00:05:00Z",
                "2021-05-01T00:15:00Z",
            ],
            carbonIntensity=[100, 200, 400],
        )
    ).to_csv(path, index=False)
    values, metadata = load_carbon(path)
    assert metadata["cadence_seconds"] == 300
    assert metadata["missing_bins_in_plot"] == 1
    assert np.isnan(values.iloc[2]) and values.iloc[0] == 100
    values, _ = load_carbon(path, "2021-05-01T00:05:00Z", "2021-05-01T00:15:00Z")
    assert len(values) == 2 and values.iloc[0] == 200
    df = pd.read_csv(path)
    pd.concat([df, df.iloc[:1]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_carbon(path)


def jobs_fixture(path):
    t = pd.Timestamp("2021-05-01T00:00:00Z")
    frame = pd.DataFrame(
        dict(
            job_id=[1, 2, 3],
            submit_time=[t, t + pd.Timedelta(hours=1), t + pd.Timedelta(days=2)],
            start_time=[t, t + pd.Timedelta(hours=3), t + pd.Timedelta(days=2)],
            end_time=[
                t + pd.Timedelta(hours=1),
                t + pd.Timedelta(hours=6),
                t + pd.Timedelta(days=2, hours=2),
            ],
            run_time=[3600, 10800, 7200],
            num_gpus_req=[0, np.nan, 8],
            num_nodes_alloc=[1, 2, 4],
        )
    )
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    return frame


def test_job_time_trends_preserve_zero_missing_and_empty_day(tmp_path):
    path = tmp_path / "jobs.parquet"
    jobs_fixture(path)
    daily, metadata = daily_jobs([path])
    assert daily.recorded_arrivals.tolist() == [2, 0, 1]
    assert daily.iloc[0].runtime_mean_hours == 2
    assert daily.iloc[0].wait_mean_hours == 1
    assert daily.iloc[0].requested_gpus_mean == 0
    assert daily.iloc[0].gpu_requests_missing == 1
    assert np.isnan(daily.iloc[1].runtime_mean_hours)
    assert metadata["plotted_jobs"] == 3 and metadata["missing_gpu_requests"] == 1
    subset, metadata = daily_jobs([path], "2021-05-03", "2021-05-04")
    assert subset.recorded_arrivals.sum() == 1 and metadata["outside_plot_range"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        daily_jobs([path, path])


def test_power_mean_is_not_energy_and_missing_hours_stay_missing(tmp_path):
    path = tmp_path / "power.parquet"
    t = pd.Timestamp("2021-05-01T00:00:00Z")
    frame = pd.DataFrame(
        dict(
            timestamp=[t, t + pd.Timedelta(minutes=1), t + pd.Timedelta(hours=2)],
            it_power_kw=[100.0, 300.0, np.nan],
            cdz_power_kw=[np.nan, np.nan, 50.0],
        )
    )
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    hourly, _ = hourly_power([path])
    assert (
        hourly.iloc[0].it_power_kw == 200 and hourly.iloc[0].it_valid_minute_values == 2
    )
    assert np.isnan(hourly.iloc[1].it_power_kw)
    assert hourly.iloc[1].it_valid_minute_values == 0
    assert np.isnan(hourly.iloc[0].cdz_power_kw)


def test_one_command_outputs_eight_plain_plots_without_training_imports(tmp_path):
    external = tmp_path / "data/external"
    external.mkdir(parents=True)
    pd.DataFrame(
        dict(
            zone=["IT-NO"] * 2,
            datetime=["2021-05-01T00:00:00Z", "2021-05-01T00:05:00Z"],
            carbonIntensity=[100, 200],
        )
    ).to_csv(external / "carbon_emissions_data_15m.csv", index=False)
    processed = tmp_path / "data/processed/21_05"
    processed.mkdir(parents=True)
    jobs_fixture(processed / "jobs_fixture.parquet")
    pq.write_table(
        pa.Table.from_pydict(
            dict(
                timestamp=pd.date_range("2021-05-01", periods=2, freq="min", tz="UTC"),
                it_power_kw=[100.0, 200.0],
                cdz_power_kw=[10.0, 20.0],
            )
        ),
        processed / "facility_fixture.parquet",
    )
    output = tmp_path / "results/eda"
    before = set(sys.modules)
    summary, charts = generate(tmp_path, output)
    assert len(charts) == 8 and len(list(output.glob("*.png"))) == 8
    assert summary["jobs"]["plotted_jobs"] == 3
    assert (output / "daily_jobs.csv").exists() and (
        output / "hourly_meter_power.csv"
    ).exists()
    assert all(
        (output / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for name, _ in charts
    )
    assert "src.train" not in set(sys.modules) - before
    with pytest.raises(ValueError):
        generate(tmp_path, tmp_path / "data/eda")
    with pytest.raises(ValueError):
        generate(tmp_path, output, start="2021-05-04", end="2021-05-01")


def test_interval_integral_boundaries_carry_in_and_zero_wait():
    # Half an hour of carry-in at weight 2, plus a crossing weight 4 interval.
    values = interval_hourly(
        [-1800, 1800, 3600], [1800, 5400, 3600], [2, 4, 9], [0, 3600, 7200]
    )
    np.testing.assert_allclose(values, [3, 2])
    np.testing.assert_allclose(interval_hourly([], [], [], [0, 3600]), [0])
    with pytest.raises(ValueError):
        interval_hourly([2], [1], [1], [0, 3600])


def test_interval_integral_matches_independent_overlap_matrix():
    rng = np.random.default_rng(41)
    starts = rng.uniform(-7200, 14400, 500)
    ends = starts + rng.uniform(0, 7200, 500)
    weights = rng.integers(1, 20, 500)
    boundaries = np.arange(0, 14401, 3600)
    direct = [
        np.sum(np.maximum(0, np.minimum(ends, b) - np.maximum(starts, a)) * weights)
        / (b - a)
        for a, b in zip(boundaries[:-1], boundaries[1:])
    ]
    np.testing.assert_allclose(
        interval_hourly(starts, ends, weights, boundaries), direct, rtol=1e-12
    )


def test_scheduling_features_keep_missing_zero_and_invalid_distinct(tmp_path):
    frame = jobs_fixture(tmp_path / "jobs.parquet")
    frame["job_state"] = "COMPLETED"
    frame["time_limit"] = 1000
    frame.loc[2, "num_gpus_req"] = 20  # >4*4 allocated nodes
    result = scheduling_features(frame)
    assert result.gpu_zero.tolist() == [True, False, False]
    assert result.gpu_missing.tolist() == [False, True, False]
    assert result.gpu_inconsistent.tolist() == [False, False, True]
    assert result.requested_gpu_hours.isna().all()
    assert result.iloc[0].qos_after_extra_minute == 3600 / 3660
    summary = cohort_summary(result)
    assert summary["gpu_valid"] == 0 and summary["short_5m_gpu_work_fraction"] is None
    frame.loc[2, "num_gpus_req"] = 8
    result = scheduling_features(frame)
    assert result.requested_gpu_hours.sum() == 16


def test_scheduling_study_generates_seven_time_plots_without_training(tmp_path):
    processed = tmp_path / "data/processed/21_05"
    processed.mkdir(parents=True)
    frame = jobs_fixture(processed / "jobs_fixture.parquet")
    frame["job_state"] = "COMPLETED"
    frame["time_limit"] = 1000
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False),
        processed / "jobs_fixture.parquet",
    )
    external = tmp_path / "data/external"
    external.mkdir(parents=True)
    t = pd.date_range("2021-05-01", periods=288 * 4, freq="5min", tz="UTC")
    pd.DataFrame(dict(datetime=t, zone="IT-NO", carbonIntensity=200.0)).to_csv(
        external / "carbon_emissions_data_15m.csv", index=False
    )
    before = set(sys.modules)
    summary, charts = generate(tmp_path, tmp_path / "results/eda", only="scheduling")
    assert summary["submission_cohort_rows"] == 3
    assert len(charts) == 7
    assert all(summary["checks"].values())
    assert summary["carbon"][0]["absolute_change_4h_median"] == 0
    overlap = pd.read_csv(tmp_path / "results/eda/carbon_execution_overlap.csv")
    assert overlap.gpu_hours.sum() == 16
    np.testing.assert_allclose(overlap.request_work_weighted_ci.dropna(), [200])
    assert "src.train" not in set(sys.modules) - before
    with pytest.raises(ValueError, match="fixed"):
        generate(
            tmp_path, tmp_path / "results/eda", only="scheduling", start="2021-05-01"
        )
