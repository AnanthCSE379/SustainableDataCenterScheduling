"""Reward math in one place: business utility, centering, shaping and fixed scale.

Every two-component vector is ordered [carbon_component, qos_component].
Business utility is for checkpoint selection; centered components plus the
shared potential difference are for learning. Never mix these in reporting.
All carbon inputs are kilograms, not grams; only the legacy paper formula
explicitly converts to grams. Nothing is fitted on import.
"""

import hashlib
import math
import numpy as np
from .data import profile_cost, timestamp


# CORE: compute the carbon and QoS terms and combine them for each learner.
def components(carbon_kg, qos, mode="paper", carbon_scale_kg=None):
    """Return float[2] business components, before preferences or shaping.

    additive: [-carbon_kg / frozen_May_scale, qos], with qos in [0, 1].
    paper: [log-compressed carbon utility, 1+qos], retained for old comparisons.
    """
    if not np.isfinite([carbon_kg, qos]).all() or carbon_kg < 0 or not 0 <= qos <= 1:
        raise ValueError("invalid carbon/QoS reward inputs")
    if mode == "paper":
        return np.asarray([1 / (1 + np.log(np.e + carbon_kg * 1000)), 1 + qos])
    if (
        mode != "additive"
        or carbon_scale_kg is None
        or not np.isfinite(carbon_scale_kg)
        or carbon_scale_kg <= 0
    ):
        raise ValueError("additive reward requires a positive frozen May carbon scale")
    return np.asarray([-carbon_kg / carbon_scale_kg, qos])


def scalarize(values, weights, mode="paper"):
    """Combine [carbon, QoS] using nonnegative [carbon_weight, qos_weight].

    Additive mode is a dot product; legacy paper mode multiplies powered terms.
    This function does NOT add shaping, normalize a minibatch, or clip rewards.
    """
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if (
        mode not in ("paper", "additive")
        or values.shape != (2,)
        or weights.shape != (2,)
        or not np.isfinite(values).all()
        or not np.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("invalid reward scalarization")
    return float(
        np.dot(values, weights) if mode == "additive" else np.prod(values**weights)
    )


def learning_components(objective, reference_kg, carbon_scale_kg, centered=False):
    """Remove exogenous job cost, not action cost; never normalize by minibatch.

    Reference execution starts at the job's submitted time with the mean frozen
    VC factor. It cannot depend on current reservations or the chosen action.
    Fixed arrival order/episode length makes the discounted offset policy-independent.
    The returned float[2] is [(reference_kg-actual_kg)/scale, qos-1] when centered;
    otherwise it is a copy of the raw business components. No input is mutated.
    """
    if not centered:
        return np.asarray(objective, float).copy()
    offset = components(reference_kg, 1.0, "additive", carbon_scale_kg)
    return np.asarray(objective, float) - offset


# CORE: congestion shaping.
def reservation_potential(pressure_seconds, strength=0.1, time_scale_seconds=3600.0):
    """Bounded negative RMS reservation pressure, not a routing-diversity bonus.

    Pressure is mean positive release horizon per GPU slot in each VC. It is
    known from already made reservations; no future jobs/power/CI are consulted.
    RMS makes concentration visible without treating all VCs as interchangeable.
    pressure_seconds is float[J]; strength is a dimensionless maximum magnitude.
    time_scale_seconds sets the unit, not a learned or changing normalization.
    """
    pressure = np.asarray(pressure_seconds, float)
    if (
        pressure.ndim != 1
        or not len(pressure)
        or not np.isfinite(pressure).all()
        or (pressure < 0).any()
        or not np.isfinite([strength, time_scale_seconds]).all()
        or strength < 0
        or time_scale_seconds <= 0
    ):
        raise ValueError("invalid reservation potential inputs")
    # hypot avoids overflow for finite but very large reservation horizons.
    rms_pressure_seconds = np.hypot.reduce(pressure / np.sqrt(len(pressure)))
    return float(-strength * (1 - 1 / (1 + rms_pressure_seconds / time_scale_seconds)))


def potential_difference(before, after, gamma, terminal=False):
    """Return gamma*Phi(next)-Phi(now); force Phi(next)=0 at true completion.

    gamma must match the learner's decision discount. A budget cutoff is NOT a
    terminal state; otherwise the boundary correction can change the objective.
    """
    if not np.isfinite([before, after, gamma]).all() or not 0 < gamma <= 1:
        raise ValueError("invalid potential discount/values")
    # Terminal correction is essential; no leftover queue potential may be farmed.
    return float(gamma * (0.0 if terminal else after) - before)


# SETUP: calibrate the reward scale from May jobs.
def fit_carbon_scale(bundle, days, topology):
    """Mean provisional job kg, fit-day arrivals and outcomes strictly before May 22.

    Use recorded execution times and the mean frozen VC factor as a common
    reference. No routing policy, validation jobs, or June outcomes are fitted.
    Return a JSON-compatible reward-scale record: positive carbon_scale_kg,
    fitting dates/counts, provenance split, common factor, job-ID hash and input
    fingerprints. See docs/code_guide.md for each saved field and its unit.
    """
    starts = {timestamp(day) for day in days}
    left, cutoff = timestamp("2021-05-01"), timestamp("2021-05-22")
    if not starts or any(not left <= day < cutoff for day in starts):
        raise ValueError("reward calibration requires May 1–21 fitting days only")
    factor = float(np.mean(topology["carbon_multipliers"]))
    reference_emissions, fitting_job_ids, recorded_end_times = [], [], []
    trace_jobs = estimated_jobs = 0
    for job in bundle["jobs"]:
        request, outcome = job.request, job.outcome
        if (
            math.floor(request.submit / 86400) * 86400 not in starts
            or not left <= outcome.original_start < outcome.original_end < cutoff
        ):
            continue
        _, emissions_kg = profile_cost(
            outcome, bundle["carbon"], outcome.original_start
        )
        reference_emissions.append(emissions_kg * factor)
        fitting_job_ids.append(request.job_id)
        recorded_end_times.append(outcome.original_end)
        estimated_jobs += outcome.quality == "estimated"
        trace_jobs += outcome.quality != "estimated"
    if (
        not reference_emissions
        or not np.isfinite(reference_emissions).all()
        or min(reference_emissions) < 0
        or math.fsum(reference_emissions) <= 0
    ):
        raise ValueError("no positive finite May fitting emissions for reward scaling")
    return dict(
        version="may-fixed-carbon-v1",
        carbon_scale_kg=math.fsum(reference_emissions) / len(reference_emissions),
        reference="mean per-job provisional kg at recorded execution time; mean frozen VC factor",
        fitting_days=sorted(days),
        fitting_jobs=len(reference_emissions),
        trace_jobs=trace_jobs,
        estimated_jobs=estimated_jobs,
        fitting_end_exclusive_utc="2021-05-22T00:00:00Z",
        maximum_recorded_end=float(max(recorded_end_times)),
        vc_reference_factor=factor,
        job_ids_sha256=hashlib.sha256(
            np.asarray(fitting_job_ids, dtype=np.int64).tobytes()
        ).hexdigest(),
        files=bundle["manifest"]["files"],
    )
