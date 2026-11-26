"""Unit tests for SQLite action-trace recording and queue reconstruction."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.inspection import (
    DATABASE,
    TraceRecorder,
    action_counts,
    decision_snapshot,
    read_episode,
    read_overview,
    reconstruct,
)
from src.rewards import DEFAULT_PREFERENCES, scalarize
from tests.helpers import DAY_START, simple_topology, synthetic_job, tiny_env


class TestInspection(unittest.TestCase):
    def test_trace_record_and_exact_queue_reconstruction(self):
        top = simple_topology(node_counts=(1, 1), carbon_multipliers=(1.0, 1.2), gpus_per_node=2)
        jobs = [
            synthetic_job(0, submit=DAY_START, runtime=120.0, gpus=1),
            synthetic_job(1, submit=DAY_START, runtime=60.0, gpus=1),
            synthetic_job(2, submit=DAY_START + 30.0, runtime=60.0, gpus=2),
        ]
        env = tiny_env(jobs=jobs, topology=top)
        meta = dict(
            run_id="test",
            kind="training",
            protocol="edrl-paper-v1",
            preferences=DEFAULT_PREFERENCES,
            config={},
            files=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with TraceRecorder(folder, meta, batch_size=1) as rec:
                eid = rec.begin_episode(env, "train", 0, 1, "2021-05-01", 0)
                for action in (0, 0, 1):
                    before = decision_snapshot(env)
                    _, vec_r, done, _, info = env.step(action)
                    rewards = [float(scalarize(vec_r, p)) for p in DEFAULT_PREFERENCES]
                    rec.record_action(eid, env, before, action, info, rewards, iteration=env.steps)
                    if done:
                        rec.finish_episode(eid, env.metrics())

            overview_meta, episodes = read_overview(folder / DATABASE)
            self.assertEqual(overview_meta["run_id"], "test")
            self.assertEqual(len(episodes), 1)
            self.assertEqual(episodes[0]["status"], "complete")

            ep = read_episode(folder / DATABASE, eid)
            self.assertEqual(action_counts(ep).tolist(), [2, 1])

            # At final drain, no running or waiting jobs remain
            drained = reconstruct(ep, len(ep["actions"]), "next_arrival")
            self.assertTrue(all(c["running"] == 0 and c["waiting_jobs"] == 0 for c in drained["clusters"]))


if __name__ == "__main__":
    unittest.main()
