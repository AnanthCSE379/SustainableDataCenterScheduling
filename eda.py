"""Plain time-series EDA. Reads source columns only; never imports training.

Examples:
    python eda.py
    python eda.py --only carbon
    python eda.py --start 2021-05-01 --end 2021-06-01

Dates and bins are UTC. --end is exclusive. Outputs go to results/eda/.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

# Limit only this analysis process, not the running training worker.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "m100-eda-matplotlib")
)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
JOB_COLUMNS = [
    "job_id",
    "submit_time",
    "start_time",
    "end_time",
    "run_time",
    "num_gpus_req",
    "num_nodes_alloc",
]


# CORE: generate the analysis
def generate(root, output, only="all", start=None, end=None):
    """Read selected source series and write plots plus JSON provenance/coverage.

    No training module is imported. Date bounds are UTC and end is exclusive.
    The fixed scheduling study uses May–July cohorts instead of user date filters.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    if only not in ("all", "carbon", "jobs", "power", "scheduling"):
        raise ValueError("unknown EDA group")
    if start is not None and end is not None and utc(start) >= utc(end):
        raise ValueError("end must be after start")
    for protected in ("data", "src", "models"):
        if output == root / protected or root / protected in output.parents:
            raise ValueError(
                "EDA outputs cannot overwrite input, model or training-source folders"
            )
    output.mkdir(parents=True, exist_ok=True)
    if only == "scheduling":
        if start is not None or end is not None:
            raise ValueError(
                "scheduling analysis uses fixed May–July cohorts; omit date filters"
            )
        return scheduling_eda(root, output)
    notes = [
        "# Time-series EDA",
        "",
        "All dates/bins are UTC. No smoothing, forecasts, model scores or simulated emissions.",
        "Source data and training files are never modified. Each PNG is a plain chronological line plot.",
        "",
    ]
    charts = []
    summary = {}
    if only in ("all", "carbon"):
        path = root / "data/external/carbon_emissions_data_15m.csv"
        carbon, summary["carbon"] = load_carbon(path, start, end)
        name = "carbon_intensity.png"
        plot_lines(
            carbon,
            f"Carbon intensity over time ({summary['carbon']['zone']})",
            "gCO2eq/kWh",
            output / name,
            f"Supplied {summary['carbon']['cadence_seconds']//60}-minute records. Missing bins are not filled.",
        )
        charts.append(
            (
                name,
                "Carbon intensity at its supplied time resolution. Filename still says 15m; actual cadence is detected.",
            )
        )
        notes += [
            f"Carbon input: `{path.relative_to(root)}`.",
            "This is the supplied zone-level lifecycle series, not measured site emissions.",
            "",
        ]
    if only in ("all", "jobs"):
        paths = sorted((root / "data/processed").glob("*/jobs*.parquet"))
        if not paths:
            raise ValueError("no job tables")
        # The tables are execution-month extracts. Do not plot partial earlier
        # submission months as though they were complete arrival logs.
        month_starts = [
            pd.to_datetime(p.parent.name, format="%y_%m", utc=True) for p in paths
        ]
        job_start = start if start is not None else min(month_starts)
        job_end = (
            end if end is not None else max(month_starts) + pd.offsets.MonthBegin(1)
        )
        jobs, summary["jobs"] = daily_jobs(paths, job_start, job_end)
        jobs.to_csv(output / "daily_jobs.csv")
        common = "Submission-day cohorts present in the supplied execution tables; arrival coverage is incomplete."
        plots = [
            (
                "daily_job_arrivals.png",
                jobs.recorded_arrivals,
                "Recorded job arrivals over time",
                "Jobs/day",
                common,
            ),
            (
                "daily_job_runtime.png",
                jobs[["runtime_mean_hours", "runtime_median_hours"]].rename(
                    columns={
                        "runtime_mean_hours": "Mean",
                        "runtime_median_hours": "Median",
                    }
                ),
                "Historical job runtime by submission day",
                "Hours/job",
                common,
            ),
            (
                "daily_job_wait.png",
                jobs[["wait_mean_hours", "wait_median_hours"]].rename(
                    columns={"wait_mean_hours": "Mean", "wait_median_hours": "Median"}
                ),
                "Historical waiting time by submission day",
                "Hours/job",
                "Waiting = recorded start - submission. All recorded job states are included.",
            ),
            (
                "daily_requested_gpus.png",
                jobs.requested_gpus_mean,
                "Mean requested GPUs by submission day",
                "Requested GPUs/job",
                "Known requests only, including recorded zeros. Missing requests are not estimated; coverage is in daily_jobs.csv.",
            ),
            (
                "daily_allocated_nodes.png",
                jobs.allocated_nodes_mean,
                "Mean allocated nodes by submission day",
                "Allocated nodes/job",
                "Historical allocations, not resource requests or simultaneous cluster utilization.",
            ),
        ]
        for name, values, title, units, note in plots:
            plot_lines(values, title, units, output / name, note)
            charts.append((name, title + "."))
        notes += [
            "Jobs: scalar columns only from `data/processed/*/jobs*.parquet`; no power arrays or training caches.",
            "All recorded job states are included. Runtime = end - start; wait = start - submission.",
            common,
            "Jobs that execute after the supplied months can be absent, especially near the right boundary.",
            "The CSV includes known/missing GPU-request counts; missing requests are never replaced with zero or proxies.",
            "",
        ]
    if only in ("all", "power"):
        paths = sorted((root / "data/processed").glob("*/facility*.parquet"))
        power, summary["power"] = hourly_power(paths, start, end)
        power.to_csv(output / "hourly_meter_power.csv")
        for column, name, label in [
            ("it_power_kw", "it_meter_power.png", "IT meter power over time"),
            (
                "cdz_power_kw",
                "cooling_meter_power.png",
                "Cooling meter power over time",
            ),
        ]:
            plot_lines(
                power[column],
                label,
                "Stored kW (hourly mean)",
                output / name,
                "Mean of available minute values, not an energy total. Missing hours remain gaps; coverage is in the CSV.",
            )
            charts.append((name, label + "; units as stored in the prepared tables."))
        notes += [
            "Power: `it_power_kw` and `cdz_power_kw` from the prepared facility tables, averaged hourly.",
            "These are meter series, not isolated job power or verified M100-only facility totals.",
            "No filling, cumulative-energy conversion, facility-MW rescaling, or GPU/CPU power summation is performed.",
            "",
        ]
    notes += ["## Plots", ""] + [
        f"- [{name}]({name}): {description}" for name, description in charts
    ]
    notes += [
        "",
        "## Source coverage",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
    ]
    (output / "README.md").write_text("\n".join(notes))
    return summary, charts


def scheduling_eda(root, output):
    """Fixed May–July descriptive study; May-only design diagnostics, no training."""
    paths = sorted((root / "data/processed").glob("*/jobs*.parquet"))
    frame = scheduling_features(
        read_columns(paths, JOB_COLUMNS + ["job_state", "time_limit"])
    )
    source_rows = len(frame)
    all_frame = frame
    frame = frame.loc[
        frame.submit_time.ge(utc("2021-05-01"))
        & frame.submit_time.lt(utc("2021-08-01"))
    ].copy()
    if frame.empty:
        raise ValueError("no May–July arrivals")
    monthly = pd.DataFrame(
        {
            month.strftime("%Y-%m"): cohort_summary(g)
            for month, g in frame.groupby(pd.Grouper(key="submit_time", freq="MS"))
            if len(g)
        }
    ).T
    monthly.index.name = "submission_month_utc"
    monthly.to_csv(output / "scheduling_monthly.csv")
    daily = (
        frame.set_index("submit_time")
        .resample("D")
        .agg(
            jobs=("job_id", "size"),
            runtime_median_seconds=("run_time", "median"),
            short_5m_fraction=("short_5m", "mean"),
            gpu_missing_fraction=("gpu_missing", "mean"),
            historical_qos=("historical_qos", "mean"),
            gpu_valid_jobs=("gpu_valid", "sum"),
        )
    )
    daily["requested_gpu_hours"] = (
        frame.set_index("submit_time")
        .requested_gpu_hours.resample("D")
        .sum(min_count=1)
    )
    if daily.jobs.sum() != len(frame) or not np.isclose(
        daily.requested_gpu_hours.sum(), frame.requested_gpu_hours.sum()
    ):
        raise AssertionError("daily count/work reconciliation")
    daily.to_csv(output / "scheduling_daily.csv")

    # Include earlier submitted jobs in occupancy, not just May–July arrivals.
    hours = pd.date_range("2021-05-01", "2021-08-01", freq="h", tz="UTC")
    seconds = hours.as_unit("ns").asi8 / 1e9
    times = {
        c: all_frame[c].dt.as_unit("ns").astype("int64").to_numpy() / 1e9
        for c in ("submit_time", "start_time", "end_time")
    }
    occupancy = pd.DataFrame(index=hours[:-1])
    occupancy["Running jobs"] = interval_hourly(
        times["start_time"], times["end_time"], np.ones(len(all_frame)), seconds
    )
    occupancy["Waiting jobs"] = interval_hourly(
        times["submit_time"], times["start_time"], np.ones(len(all_frame)), seconds
    )
    valid = all_frame.gpu_valid.to_numpy()
    occupancy["Requested GPUs of running jobs"] = interval_hourly(
        times["start_time"][valid],
        times["end_time"][valid],
        all_frame.loc[valid, "num_gpus_req"],
        seconds,
    )
    occupancy.to_csv(output / "scheduling_hourly.csv", index_label="hour_utc")

    carbon, carbon_meta = load_carbon(
        root / "data/external/carbon_emissions_data_15m.csv"
    )
    carbon_daily = carbon.resample("D").agg(["min", "mean", "max"])
    carbon_daily.to_csv(output / "carbon_daily.csv")
    execution_ci = restrict(carbon, "2021-05-01", "2021-08-01")
    step = carbon_meta["cadence_seconds"]
    if execution_ci.isna().any():
        raise ValueError("carbon overlap requires complete observations")
    edges = np.r_[
        execution_ci.index.as_unit("ns").asi8 / 1e9,
        execution_ci.index[-1].timestamp() + step,
    ]
    running_requests = interval_hourly(
        times["start_time"][valid],
        times["end_time"][valid],
        all_frame.loc[valid, "num_gpus_req"],
        edges,
    )
    overlap = pd.DataFrame(
        {
            "gpu_hours": running_requests * step / 3600,
            "carbon_times_gpu_hours": execution_ci.to_numpy()
            * running_requests
            * step
            / 3600,
        },
        index=execution_ci.index,
    )
    overlap_daily = overlap.resample("D").sum()
    overlap_daily["request_work_weighted_ci"] = (
        overlap_daily.carbon_times_gpu_hours
        / overlap_daily.gpu_hours.replace(0, np.nan)
    )
    overlap_daily["time_mean_ci"] = execution_ci.resample("D").mean()
    overlap_daily.to_csv(
        output / "carbon_execution_overlap.csv", index_label="execution_day_utc"
    )
    overlap_month = overlap.resample("MS").sum()
    overlap_month["request_work_weighted_ci"] = (
        overlap_month.carbon_times_gpu_hours
        / overlap_month.gpu_hours.replace(0, np.nan)
    )
    overlap_month["time_mean_ci"] = execution_ci.resample("MS").mean()
    overlap_month.to_csv(
        output / "carbon_execution_overlap_monthly.csv",
        index_label="execution_month_utc",
    )
    carbon_stats = []
    for month, group in carbon.groupby(carbon.index.strftime("%Y-%m")):
        if group.isna().any():
            raise ValueError("carbon diagnostics require complete observations")
        row = dict(
            month=month,
            mean=float(group.mean()),
            minimum=float(group.min()),
            maximum=float(group.max()),
            daily_range_median=float(
                (group.resample("D").max() - group.resample("D").min()).median()
            ),
        )
        for hours_ahead in (1, 4):
            delta = (
                group.shift(-hours_ahead * 3600 // carbon_meta["cadence_seconds"])
                - group
            )
            row[f"absolute_change_{hours_ahead}h_median"] = float(delta.abs().median())
            row[f"absolute_change_{hours_ahead}h_p95"] = float(
                delta.abs().quantile(0.95)
            )
        carbon_stats.append(row)
    pd.DataFrame(carbon_stats).to_csv(output / "carbon_monthly.csv", index=False)

    may = frame.loc[frame.submit_time.lt(utc("2021-06-01"))]
    pd.DataFrame(
        {state: cohort_summary(g) for state, g in may.groupby("job_state")}
    ).T.to_csv(output / "may_job_states.csv", index_label="job_state")
    bands = pd.cut(
        may.run_time,
        [0, 60, 300, 3600, 21600, 86400, np.inf],
        labels=[
            "0–1 min",
            "1–5 min",
            "5–60 min",
            "1–6 hours",
            "6–24 hours",
            ">24 hours",
        ],
    )
    band_summary = may.groupby(bands, observed=False).agg(
        jobs=("job_id", "size"),
        gpu_valid_jobs=("gpu_valid", "sum"),
        requested_gpu_hours=("requested_gpu_hours", "sum"),
        historical_qos=("historical_qos", "mean"),
    )
    band_summary["job_fraction"] = band_summary.jobs / len(may)
    band_summary["gpu_work_fraction"] = (
        band_summary.requested_gpu_hours / may.requested_gpu_hours.sum()
    )
    assert band_summary.jobs.sum() == len(may)
    assert np.isclose(band_summary.gpu_work_fraction.sum(), 1)
    band_summary.to_csv(output / "may_runtime_groups.csv", index_label="runtime_band")
    cohorts = {}
    manifest = root / "results/may-vc-v1/eligible_selection.json"
    if manifest.exists():
        recorded = json.loads(manifest.read_text())
        eligible = may.loc[
            may.job_state.ne("PREEMPTED")
            & may.num_nodes_alloc.gt(0)
            & may.time_limit.gt(0)
        ]
        selections = {
            "recorded_fit_days": recorded["fit"],
            **{d: [d] for d in recorded["validation"]},
        }
        for name, days in selections.items():
            subset = eligible.loc[eligible.day.isin(pd.to_datetime(days, utc=True))]
            if not subset.empty:
                cohorts[name] = dict(days=len(days), **cohort_summary(subset))
        pd.DataFrame(cohorts).T.to_csv(
            output / "may_training_cohorts.csv", index_label="cohort"
        )

    charts = []
    common = (
        "Observed trace only. Execution-month extracts are not complete arrival logs."
    )
    plots = [
        (
            "carbon_daily_range.png",
            carbon_daily.rename(
                columns={
                    "min": "Daily minimum",
                    "mean": "Daily mean",
                    "max": "Daily maximum",
                }
            ),
            "Daily carbon intensity",
            "gCO2eq/kWh",
            "Zone-level series. A daily range is not an achievable scheduling saving.",
        ),
        (
            "daily_gpu_work.png",
            daily.requested_gpu_hours,
            "GPU-hours submitted each day",
            "Requested GPU-hours",
            "Known positive requests consistent with 4 GPUs/node only. Runtime is historical; this is not energy.",
        ),
        (
            "daily_short_jobs.png",
            daily.short_5m_fraction * 100,
            "Jobs lasting at most 5 minutes",
            "% of daily arrivals",
            common,
        ),
        (
            "daily_gpu_missing.png",
            daily.gpu_missing_fraction * 100,
            "Missing GPU requests over time",
            "% of daily arrivals",
            "Missing remains missing. Zero and inconsistent positive requests are separately counted in CSV summaries.",
        ),
        (
            "historical_concurrency.png",
            occupancy[["Running jobs", "Waiting jobs"]],
            "Historical running and waiting jobs",
            "Hourly mean jobs",
            "Exact overlap integral, including partial hours and available carry-in. Missing trace jobs cannot be recovered.",
        ),
        (
            "historical_requested_gpu_concurrency.png",
            occupancy["Requested GPUs of running jobs"],
            "Requested GPUs associated with running jobs",
            "Hourly mean requested GPUs",
            "Known consistent positive requests only. Not measured GPU use or physical capacity utilization.",
        ),
        (
            "carbon_execution_overlap.png",
            overlap_daily[["time_mean_ci", "request_work_weighted_ci"]].rename(
                columns={
                    "time_mean_ci": "Time average",
                    "request_work_weighted_ci": "Running-request GPU-hour weighted",
                }
            ),
            "Carbon intensity during observed execution",
            "gCO2eq/kWh",
            "Weights use known consistent requests and exact execution overlap. Not power-weighted or measured emissions.",
        ),
    ]
    for name, values, title, units, note in plots:
        plot_lines(values, title, units, output / name, note)
        charts.append((name, title))
    summary = dict(
        source_rows=source_rows,
        submission_cohort_rows=len(frame),
        outside_submission_range=source_rows - len(frame),
        monthly=monthly.to_dict(orient="index"),
        may_training_cohorts=cohorts,
        carbon=carbon_stats,
        source_fingerprints={
            "selected_job_columns_sha256": hashlib.sha256(
                pd.util.hash_pandas_object(
                    all_frame[JOB_COLUMNS + ["job_state", "time_limit"]], index=False
                ).values.tobytes()
            ).hexdigest(),
            "carbon_csv_sha256": hashlib.sha256(
                (root / "data/external/carbon_emissions_data_15m.csv").read_bytes()
            ).hexdigest(),
            "eda_script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
        },
        inconsistent_gpu_job_ids=frame.loc[frame.gpu_inconsistent, "job_id"].tolist(),
        may_time_limit_runtime_ratio_median=float(
            (may.time_limit * 60 / may.run_time).median()
        ),
        may_time_limit_runtime_ratio_p95=float(
            (may.time_limit * 60 / may.run_time).quantile(0.95)
        ),
        may_observed_hourly_requested_gpu_peak=float(
            occupancy.loc["2021-05", "Requested GPUs of running jobs"].max()
        ),
        checks={
            "unique_ids": True,
            "runtime_equals_end_minus_start": True,
            "nonnegative_waits": True,
            "daily_count_and_work_reconciliation": True,
            "four_occupancy_integrals_reconciled": True,
            "runtime_groups_reconciled": True,
        },
    )
    (output / "scheduling_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    (output / "SCHEDULING_README.md").write_text(
        "# Scheduling EDA\n\nReproduce: `python eda.py --only scheduling`. No training imports or model changes.\n\n"
        "Sources: scalar columns of all three `data/processed/*/jobs*.parquet` tables; "
        "`data/external/carbon_emissions_data_15m.csv`; recorded May split from "
        "`results/may-vc-v1/eligible_selection.json` when present. All dates UTC.\n\n"
        "Monthly/daily summaries use submission cohorts and all states. May training-cohort summaries exclude "
        "PREEMPTED and nonpositive nodes/time limits, as preparation does. Extract boundary censoring remains.\n\n"
        "GPU-hours = known consistent positive requested GPUs × historical runtime hours. Missing/zero/inconsistent "
        "GPU requests are not imputed. GPU-hours are neither measured GPU utilization nor electrical energy. "
        "Allocated node-hours can double count shared nodes and are not used as utilization.\n\n"
        "Separately labeled model_gpu_hours_with_proxies substitutes 4 × allocated nodes only for missing/zero "
        "GPU requests, matching the simulator assumption. It is not an observed GPU request. "
        "The all_vcs_fit fractions refer only to size eligibility against the recorded smallest VC (408 GPUs), "
        "not instantaneous free capacity or waiting.\n\n"
        "QoS = runtime/(runtime + historical wait). Extra-minute QoS adds exactly 60 seconds to each historical wait "
        "without rescheduling other jobs; it is sensitivity arithmetic, not a feasible policy. "
        "Top 1% work share uses ceil(1% of jobs with valid GPU work), sorted by GPU-hours.\n\n"
        "Runtime bins are right-inclusive. Carbon changes compare endpoints within the same month, not an "
        "execution-energy integral, causal forecast, or achievable saving. All source data remain unchanged.\n\n"
        "Carbon execution overlap weights supplied carbon bins by exact running-request GPU-hours. "
        "The assumed carbon value is constant within each supplied bin. Zero-work days have no weighted CI. "
        "This is a workload-weighted description, not a measured energy/emissions calculation.\n\n"
        "June is already development data after previous failure analysis. July is descriptive only here; "
        "do not claim a pristine unseen dataset after inspecting its distributions.\n\n"
        + "\n".join(f"- [{name}]({name}): {title}" for name, title in charts)
        + "\n"
    )
    return summary, charts


# CORE: aggregate jobs, power, and workload features
def daily_jobs(paths, start=None, end=None):
    """Summarize recorded submissions/outcomes by UTC day, not policy observations.

    Return daily mean/median runtime/wait, demand summaries and coverage notes.
    These are historical trace statistics, not simulated RL service performance.
    """
    frame = read_columns(paths, JOB_COLUMNS)
    source_rows = len(frame)
    if frame.job_id.isna().any() or frame.job_id.duplicated().any():
        raise ValueError("missing or duplicate job IDs")
    for col in ("submit_time", "start_time", "end_time"):
        frame[col] = pd.to_datetime(frame[col], utc=True, errors="raise")
        if frame[col].isna().any():
            raise ValueError(f"missing {col}")
    duration = (frame.end_time - frame.start_time).dt.total_seconds()
    wait = (frame.start_time - frame.submit_time).dt.total_seconds()
    if (
        not np.isfinite(frame.run_time).all()
        or (duration <= 0).any()
        or not np.array_equal(duration.to_numpy(), frame.run_time.to_numpy())
        or (wait < 0).any()
    ):
        raise ValueError("invalid historical runtime/wait timestamps")
    for col in ("num_gpus_req", "num_nodes_alloc"):
        known = frame[col].dropna()
        if not np.isfinite(known).all() or (known < 0).any():
            raise ValueError(f"invalid {col}")
    frame["runtime_hours"] = duration / 3600
    frame["wait_hours"] = wait / 3600
    frame = restrict(frame.set_index("submit_time").sort_index(), start, end)
    daily = frame.resample("D").agg(
        recorded_arrivals=("job_id", "size"),
        runtime_mean_hours=("runtime_hours", "mean"),
        runtime_median_hours=("runtime_hours", "median"),
        wait_mean_hours=("wait_hours", "mean"),
        wait_median_hours=("wait_hours", "median"),
        requested_gpus_mean=("num_gpus_req", "mean"),
        gpu_requests_known=("num_gpus_req", "count"),
        allocated_nodes_mean=("num_nodes_alloc", "mean"),
    )
    daily["gpu_requests_missing"] = daily.recorded_arrivals - daily.gpu_requests_known
    daily.index.name = "submission_day_utc"
    if int(daily.recorded_arrivals.sum()) != len(frame):
        raise AssertionError("arrival counts failed reconciliation")
    # Unknown requests remain missing, never node*4 or a fabricated zero.
    return daily, dict(
        source_rows=source_rows,
        plotted_jobs=len(frame),
        outside_plot_range=source_rows - len(frame),
        missing_gpu_requests=int(frame.num_gpus_req.isna().sum()),
    )


def hourly_power(paths, start=None, end=None):
    """Aggregate recorded IT/cooling meter values by UTC hour, preserving gaps."""
    frame = read_columns(paths, ["timestamp", "it_power_kw", "cdz_power_kw"])
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, errors="raise")
    frame = frame.set_index("timestamp").sort_index()
    if frame.index.hasnans or frame.index.has_duplicates:
        raise ValueError("invalid or duplicate meter timestamps")
    frame = restrict(frame, start, end)
    for col in frame:
        if not np.isfinite(frame[col].dropna()).all():
            raise ValueError(f"nonfinite meter reading in {col}")
    means = frame.resample("h").mean()
    counts = (
        frame.resample("h")
        .count()
        .rename(
            columns={
                "it_power_kw": "it_valid_minute_values",
                "cdz_power_kw": "cooling_valid_minute_values",
            }
        )
    )
    hourly = means.join(counts)
    hourly.index.name = "hour_utc"
    return hourly, dict(
        source_rows=len(frame),
        missing_it_minutes=int(frame.it_power_kw.isna().sum()),
        missing_cooling_minutes=int(frame.cdz_power_kw.isna().sum()),
    )


def scheduling_features(frame):
    """Descriptive outcomes only. These columns must not be used as policy inputs."""
    frame = frame.copy()
    if frame.job_id.isna().any() or frame.job_id.duplicated().any():
        raise ValueError("missing or duplicate job IDs")
    for col in ("submit_time", "start_time", "end_time"):
        frame[col] = pd.to_datetime(frame[col], utc=True, errors="raise")
        if frame[col].isna().any():
            raise ValueError(f"missing {col}")
    duration = (frame.end_time - frame.start_time).dt.total_seconds()
    wait = (frame.start_time - frame.submit_time).dt.total_seconds()
    if (
        not np.isfinite(frame.run_time).all()
        or (duration <= 0).any()
        or (wait < 0).any()
        or not np.array_equal(duration.to_numpy(), frame.run_time.to_numpy())
    ):
        raise ValueError("invalid runtime/wait")
    for col in ("num_gpus_req", "num_nodes_alloc"):
        known = frame[col].dropna()
        if not np.isfinite(known).all() or (known < 0).any():
            raise ValueError(f"invalid {col}")
    frame["runtime_hours"] = duration / 3600
    frame["wait_hours"] = wait / 3600
    frame["historical_qos"] = duration / (duration + wait)
    frame["gpu_missing"] = frame.num_gpus_req.isna()
    frame["gpu_zero"] = frame.num_gpus_req.eq(0)
    frame["gpu_inconsistent"] = frame.num_gpus_req.gt(4 * frame.num_nodes_alloc)
    frame["gpu_valid"] = (
        frame.num_gpus_req.gt(0) & frame.num_nodes_alloc.gt(0) & ~frame.gpu_inconsistent
    )
    frame["requested_gpu_hours"] = (frame.num_gpus_req * frame.runtime_hours).where(
        frame.gpu_valid
    )
    frame["model_gpu_demand"] = frame.num_gpus_req.where(
        frame.num_gpus_req.gt(0), 4 * frame.num_nodes_alloc
    )
    frame["model_gpu_demand"] = frame.model_gpu_demand.where(
        ~frame.gpu_inconsistent & frame.num_nodes_alloc.gt(0)
    )
    frame["model_gpu_hours"] = frame.model_gpu_demand * frame.runtime_hours
    frame["allocated_node_hours"] = frame.num_nodes_alloc * frame.runtime_hours
    frame["short_5m"] = duration.le(300)
    # Exactly the recorded QoS formula, for a hypothetical extra 60-second wait.
    frame["qos_after_extra_minute"] = duration / (duration + wait + 60)
    frame["day"] = frame.submit_time.dt.floor("D")
    return frame


def cohort_summary(frame):
    """Return descriptive job/work/resource-proxy counts for a supplied cohort."""
    work = frame.requested_gpu_hours.dropna().sort_values(ascending=False)
    top = max(1, int(np.ceil(len(work) * 0.01)))
    valid_gpu = frame.loc[frame.gpu_valid, "num_gpus_req"]
    model_work = frame.model_gpu_hours.sum()
    return dict(
        jobs=len(frame),
        gpu_missing=int(frame.gpu_missing.sum()),
        gpu_zero=int(frame.gpu_zero.sum()),
        gpu_inconsistent=int(frame.gpu_inconsistent.sum()),
        gpu_valid=int(frame.gpu_valid.sum()),
        preempted=int(frame.job_state.eq("PREEMPTED").sum()),
        runtime_median_seconds=float(frame.run_time.median()),
        runtime_p95_hours=float(frame.runtime_hours.quantile(0.95)),
        wait_median_seconds=float(frame.wait_hours.median() * 3600),
        wait_p95_hours=float(frame.wait_hours.quantile(0.95)),
        short_5m_fraction=float(frame.short_5m.mean()),
        requested_gpu_hours=float(work.sum()),
        short_5m_gpu_work_fraction=(
            float(frame.loc[frame.short_5m, "requested_gpu_hours"].sum() / work.sum())
            if work.sum()
            else None
        ),
        top_1pct_gpu_work_fraction=(
            float(work.iloc[:top].sum() / work.sum()) if work.sum() else None
        ),
        historical_mean_qos=float(frame.historical_qos.mean()),
        mean_qos_extra_minute=float(frame.qos_after_extra_minute.mean()),
        requested_gpus_p95=float(valid_gpu.quantile(0.95)) if len(valid_gpu) else None,
        all_vcs_fit_fraction=(
            float(valid_gpu.le(408).mean()) if len(valid_gpu) else None
        ),
        model_gpu_hours_with_proxies=float(model_work),
        model_proxy_work_fraction=(
            float(
                frame.loc[frame.gpu_missing | frame.gpu_zero, "model_gpu_hours"].sum()
                / model_work
            )
            if model_work
            else None
        ),
        model_all_vcs_fit_fraction=float(
            frame.model_gpu_demand.dropna().le(408).mean()
        ),
    )


def interval_hourly(starts, ends, weights, boundaries):
    """Exact time-weighted interval occupancy, including partial hours and carry-in.

    Intervals are [start, end). Weights may be job counts or requested GPUs,
    never physical utilization. Integral is computed by an event sweep.
    """
    starts, ends, weights = [
        np.asarray(x, dtype=float) for x in (starts, ends, weights)
    ]
    boundaries = np.asarray(boundaries, dtype=float)
    if (
        len(starts) != len(ends)
        or len(starts) != len(weights)
        or not all(np.isfinite(x).all() for x in (starts, ends, weights, boundaries))
        or (ends < starts).any()
        or (weights < 0).any()
        or (np.diff(boundaries) <= 0).any()
    ):
        raise ValueError("invalid occupancy intervals")
    if not len(starts):
        return np.zeros(len(boundaries) - 1)
    times, inverse = np.unique(np.r_[starts, ends], return_inverse=True)
    changes = np.bincount(inverse, weights=np.r_[weights, -weights])
    occupancy = np.cumsum(changes)
    integral = np.r_[0.0, np.cumsum(occupancy[:-1] * np.diff(times))]
    index = np.searchsorted(times, boundaries, side="right") - 1
    safe = np.maximum(index, 0)
    values = np.where(
        index < 0, 0.0, integral[safe] + occupancy[safe] * (boundaries - times[safe])
    )
    result = np.diff(values) / np.diff(boundaries)
    expected = np.sum(
        np.maximum(
            0, np.minimum(ends, boundaries[-1]) - np.maximum(starts, boundaries[0])
        )
        * weights
    )
    if not np.isclose(
        np.dot(result, np.diff(boundaries)), expected, rtol=1e-10, atol=1e-5
    ):
        raise AssertionError("occupancy integral failed independent reconciliation")
    if result.min(initial=0) < -1e-8:
        raise AssertionError("negative occupancy")
    return np.maximum(result, 0)


# MISCELLANEOUS: data loading, plotting, and command-line options
def load_carbon(path, start=None, end=None):
    """Return (intensity_series, coverage_notes) without filling missing bins.

    Expected columns: datetime (UTC), carbonIntensity (gCO2eq/kWh), zone.
    Inserted NaNs break plot lines at missing times rather than inventing values.
    """
    frame = pd.read_csv(path, usecols=["datetime", "carbonIntensity", "zone"])
    if frame.empty or frame.zone.nunique(dropna=False) != 1:
        raise ValueError("carbon must contain one nonempty zone series")
    frame["datetime"] = pd.to_datetime(frame.datetime, utc=True, errors="raise")
    frame["carbonIntensity"] = pd.to_numeric(frame.carbonIntensity, errors="raise")
    frame = frame.set_index("datetime").sort_index()
    if frame.index.hasnans or frame.index.has_duplicates or len(frame) < 2:
        raise ValueError("invalid or duplicate carbon timestamps")
    values = frame.carbonIntensity.dropna()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("invalid carbon intensity")
    deltas = frame.index.to_series().diff().dropna().dt.total_seconds()
    cadence = int(deltas.mode().iloc[0])
    if cadence not in (300, 900, 1800) or (deltas % cadence != 0).any():
        raise ValueError(
            "carbon timestamps are not on a consistent 5/15/30-minute grid"
        )
    zone = frame.zone.iloc[0]
    # Insert NaNs at absent timestamps so lines break, never bridge a data gap.
    series = frame.carbonIntensity.asfreq(pd.Timedelta(seconds=cadence))
    series = restrict(series, start, end)
    return series, dict(
        zone=zone,
        cadence_seconds=cadence,
        source_rows=len(frame),
        missing_bins_in_plot=int(series.isna().sum()),
    )


def read_columns(paths, columns):
    """Concatenate only requested Parquet columns; avoid large nested power arrays."""
    if not paths:
        raise ValueError("no matching source tables")
    frames = []
    for path in paths:
        # Avoid large nested power columns and parallel decoding while RL runs.
        frames.append(
            pq.read_table(path, columns=columns, use_threads=False).to_pandas()
        )
    return pd.concat(frames, ignore_index=True)


def restrict(frame, start=None, end=None):
    """Keep timestamp-indexed observations in [start, end); reject an empty plot."""
    if start is not None:
        frame = frame.loc[frame.index >= utc(start)]
    if end is not None:
        frame = frame.loc[frame.index < utc(end)]
    if frame.empty:
        raise ValueError("no observations within the requested date range")
    return frame


def utc(value):
    """Return a timezone-aware UTC Timestamp, accepting aware or naive input."""
    value = pd.Timestamp(value)
    return value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")


def plot_lines(data, title, ylabel, output, note):
    """Write an ordinary time-series PNG with labeled units and provenance note."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from datetime import timezone

    if isinstance(data, pd.Series):
        data = data.to_frame(name="")
    fig, ax = plt.subplots(figsize=(12, 4))
    for column in data:
        ax.plot(
            data.index.to_pydatetime(),
            data[column].to_numpy(dtype=float),
            label=column or None,
            linewidth=0.9 if len(data) > 5000 else 1.3,
        )
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9, tz=timezone.utc)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=timezone.utc))
    ax.set(title=title, xlabel="Date (UTC)", ylabel=ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(bottom=0)
    if len(data.columns) > 1:
        ax.legend(frameon=False)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.text(0.075, 0.025, note, fontsize=8, color="0.35")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    """Parse explicit EDA requests; importing eda.py never generates plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=["all", "carbon", "jobs", "power", "scheduling"],
        default="all",
    )
    parser.add_argument("--start", help="inclusive UTC date")
    parser.add_argument("--end", help="exclusive UTC date")
    parser.add_argument("--output", type=Path, default=ROOT / "results/eda")
    args = parser.parse_args()
    try:
        os.nice(10)  # lower this process priority while training continues
    except (AttributeError, OSError):
        pass
    summary, charts = generate(ROOT, args.output, args.only, args.start, args.end)
    print(json.dumps(summary, indent=2))
    print(f"{len(charts)} plots saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
