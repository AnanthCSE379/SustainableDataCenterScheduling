"""Shared synthetic fixtures; never read datasets or train production agents.

T is UTC Unix seconds, runtimes/waits are seconds, and power is watts.
Small networks/bundles keep current regressions fast and reproducible.
"""

from unittest.mock import patch
import numpy as np
from src import model, train
from src.data import Carbon, Job, Outcome, Request, timestamp
from src.environment import SchedulingEnv
from src.model import D3QN, D3QNConfig

T = 86400.0
PREFERENCES = train.PREFERENCES


def synthetic_job(identifier, runtime=60.0, gpus=1, nodes=1, watts=600.0, submit=T):
    """Build one tiny known-length job: seconds, watts, GPU/node counts are explicit."""
    return Job(
        Request(identifier, submit, nodes, nodes * 4, gpus, 600.0, runtime, watts),
        Outcome(
            runtime,
            np.array([0.0, runtime]),
            np.array([watts]),
            "estimated",
            submit,
            submit + runtime,
            "COMPLETED",
        ),
    )


def synthetic_carbon():
    """Four complete five-minute days at constant 100 gCO2eq/kWh."""
    return Carbon(np.arange(0.0, 4 * 86400, 300.0), np.full(4 * 288, 100.0))


def capture_learner_rewards(rewards, normalization="none"):
    """Capture values actually passed by D3QN.learn to its Double-DQN target."""
    raw = np.asarray(rewards, np.float32)
    n = len(raw)
    agent = D3QN(
        1,
        2,
        D3QNConfig(
            batch_size=n,
            learning_starts=n,
            replay_capacity=n,
            hidden=(8,),
            heads=(4,),
            seed=0,
            reward_normalization=normalization,
        ),
    )
    for reward in raw:
        agent.remember([0.0], 0, float(reward), [0.0], True, [False, False])
    batch = {k: v[:n].copy() for k, v in agent.memory.arrays.items()}
    actual = []
    original = model.double_target

    def capture(*args, **kwargs):
        """Intercept only the rewards actually reaching the Bellman target."""
        actual.extend(args[4].detach().cpu().tolist())
        return original(*args, **kwargs)

    with (
        patch.object(agent.memory, "sample", return_value=batch),
        patch.object(model, "double_target", side_effect=capture),
    ):
        agent.learn()
    return np.asarray(actual)


def tiny_bundle():
    """Two May jobs with 1-kW profiles and complete constant-carbon coverage."""
    start = timestamp("2021-05-01")
    jobs = [
        Job(
            Request(i, start + i * 17, 1, 4, 1, 600, 999, 1000),
            Outcome(
                60,
                np.array([0.0, 60.0]),
                np.array([1000.0]),
                "trace_provisional",
                start + i * 17,
                start + i * 17 + 60,
                "COMPLETED",
            ),
        )
        for i in range(2)
    ]
    times = np.arange(timestamp("2021-04-01"), timestamp("2021-06-01"), 300)
    return dict(
        jobs=jobs,
        carbon=Carbon(times, np.full(len(times), 100.0)),
        capacity=2,
        allocations={0: [10], 1: [11]},
        node_labels=[10, 11],
        manifest={"files": []},
    )


def tiny_config():
    """Four shared decisions and tiny networks: plumbing checks, not convergence."""
    return dict(
        cpu_threads=1,
        reward_mode="additive",
        reward_normalization="none",
        steps_per_agent=4,
        gradient_every=1,
        validation_every=100,
        checkpoint_every=2,
        preferences=train.PREFERENCES,
        training_ensemble_weights=[1.0, 1.0, 1.0],
        batch_size=2,
        learning_starts=2,
        replay_capacity=20,
        hidden=(8,),
        heads=(4,),
    )


def topology():
    """Two one-node VCs with original warm-node labels 10 and 11."""
    return dict(
        node_counts=[1, 1],
        carbon_multipliers=[1.0, 1.2],
        gpus_per_node=1,
        node_labels=[10, 11],
        reward_mode="additive",
        reward_scale={"carbon_scale_kg": 1.0},
    )


def shaped_topology(**changes):
    """Minimal v4 topology, including frozen scale, centering and queue pressure."""
    return dict(
        node_counts=[2, 2],
        carbon_multipliers=[1.0, 1.2],
        gpus_per_node=1,
        reward_mode="additive",
        reward_scale={"carbon_scale_kg": 0.1},
        reward_centering=True,
        reward_shaping="reservation_potential",
        shaping_gamma=0.99,
        shaping_strength=0.1,
        shaping_time_scale_seconds=3600.0,
        observation_mode="queue_pressure",
        **changes,
    )


def shaped_environment(jobs=None, top=None, preference=(1.0, 1.0), carbon=None):
    """Build a complete synthetic v4 case; no datasets/checkpoints are opened."""
    jobs = jobs or [
        synthetic_job(0, runtime=120),
        synthetic_job(1, submit=T + 1, runtime=60, watts=60000.0),
        synthetic_job(2, submit=T + 2, runtime=300),
        synthetic_job(3, submit=T + 310, runtime=90),
    ]
    top = top or shaped_topology()
    return SchedulingEnv(
        jobs,
        carbon or synthetic_carbon(),
        sum(top["node_counts"]),
        T,
        T + 3600,
        T + 86400,
        topology=top,
        weights=preference,
    )
