"""Shared synthetic fixtures for paper-faithful EDRL unit & integration tests."""

from __future__ import annotations

import numpy as np

from src.data import Carbon, Job, Outcome, Request, timestamp
from src.environment import SchedulingEnv
from src.rewards import DEFAULT_PREFERENCES

DAY_START = timestamp("2021-05-01")


def synthetic_job(
    job_id: int,
    submit: float = DAY_START,
    runtime: float = 600.0,
    gpus: int = 1,
    nodes: int = 1,
    watts: float | None = None,
) -> Job:
    edges = np.array([0.0, runtime], dtype=np.float64) if watts is not None else None
    w_arr = np.array([watts], dtype=np.float32) if watts is not None else None
    return Job(
        request=Request(
            job_id=job_id,
            submit=float(submit),
            nodes=int(nodes),
            cores=int(nodes * 4),
            gpus=int(gpus),
            walltime=float(runtime * 2),
            gpu_source="requested",
        ),
        outcome=Outcome(
            runtime=float(runtime),
            original_start=float(submit),
            original_end=float(submit + runtime),
            state="COMPLETED",
            edges=edges,
            watts=w_arr,
            quality="trace_provisional" if watts is not None else "paper_600w",
        ),
    )


def synthetic_carbon(
    start: float = DAY_START - 86400.0,
    days: int = 4,
    step: float = 300.0,
    base_ci: float = 200.0,
    amplitude: float = 0.0,
) -> Carbon:
    n = int(round(days * 86400.0 / step))
    times = start + np.arange(n, dtype=np.float64) * step
    if amplitude == 0.0:
        values = np.full(n, base_ci, dtype=np.float64)
    else:
        phase = ((times - start) % 86400.0) / 86400.0 * 2.0 * np.pi
        # Peak carbon in evening (~18:00), trough midday (~12:00)
        values = base_ci - amplitude * np.sin(phase)
    return Carbon(times, values)


def simple_topology(
    node_counts=(2, 2),
    carbon_multipliers=(1.0, 1.2),
    gpus_per_node: int = 2,
) -> dict:
    return dict(
        node_counts=list(node_counts),
        vc_gpus=[n * gpus_per_node for n in node_counts],
        carbon_multipliers=list(carbon_multipliers),
        gpus_per_node=int(gpus_per_node),
        seed=0,
        node_labels=list(range(sum(node_counts))),
    )


def tiny_env(jobs=None, carbon=None, topology=None, **kwargs) -> SchedulingEnv:
    jobs = jobs or [
        synthetic_job(0, submit=DAY_START + 0, runtime=600.0, gpus=1),
        synthetic_job(1, submit=DAY_START + 60, runtime=600.0, gpus=1),
        synthetic_job(2, submit=DAY_START + 120, runtime=1200.0, gpus=2),
    ]
    top = topology or simple_topology()
    return SchedulingEnv(
        jobs=jobs,
        carbon=carbon or synthetic_carbon(),
        capacity=sum(top["node_counts"]),
        start=DAY_START,
        arrivals_end=DAY_START + 86400.0,
        topology=top,
        **kwargs,
    )


__all__ = [
    "DAY_START",
    "DEFAULT_PREFERENCES",
    "synthetic_job",
    "synthetic_carbon",
    "simple_topology",
    "tiny_env",
]
