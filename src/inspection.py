"""Compact action traces and faithful, read-only scheduling inspection.

The viewer never loads checkpoints, fits predictors, or starts workers. SQLite
stores each episode's initial warm occupancy once and each job's reservation
delta once, not a copy of all queues after every action. All clocks are UTC Unix
seconds; durations are seconds, energy kWh, and carbon provisional kgCO2eq.

Only the explicit --record-diagnostic command runs a bounded May heuristic.
Training calls TraceRecorder directly; neither importing this module nor reading
an existing trace runs a simulator. Schema version is independent of RL protocol.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import re
import sqlite3
import time
import zlib

import numpy as np


SCHEMA_VERSION = 1
DATABASE = "inspection.sqlite"
AGENT_NAMES = ("Carbon-heavy", "Balanced", "QoS-heavy")
BRANCH_DTYPE = np.dtype(
    [("node", "<i4"), ("gpu", "<i4"), ("start", "<f8"), ("end", "<f8")]
)


# CORE: capture and record scheduling decisions
def decision_snapshot(env, state=None, mask=None):
    """Capture only the current decision, before step() advances the clock.

    No complete environment copy, future arrivals, outcome power, or extra Q
    evaluation. service_decision() only caches deterministic existing-reservation
    calculations; it does not advance any simulation or random generator.
    """
    job = env.jobs[env.cursor]
    service = env.service_decision()
    return dict(
        decision_time=float(env.time),
        job_id=int(job.request.job_id),
        submit=float(job.request.submit),
        runtime=float(job.outcome.runtime),
        demand=int(env.demands[job.request.job_id]),
        demand_source=env.demand_sources[job.request.job_id],
        power_quality=job.outcome.quality,
        observation=(env.observation() if state is None else state).tolist(),
        legal_mask=(env.mask() if mask is None else mask).tolist(),
        capacity_mask=env.capacity_mask().tolist(),
        candidate_wait_seconds=service["waits"].tolist(),
        allowed_wait_seconds=service["allowed_wait"],
        pressure_before_seconds=env.reservation_pressure().tolist(),
    )


class TraceRecorder:
    """One writer, buffered transactions, and a checkpoint-safe action ledger.

    All rows use (phase, seed, iteration) and (episode, step) uniqueness. Live
    readers see only committed batches; the normal bound is 250 actions or two
    seconds, plus forced episode/checkpoint flushes. Exceptions are not silently
    swallowed: an instrumented run must fail if its promised history cannot save.
    """

    def __init__(self, folder, metadata, batch_size=250, flush_seconds=2.0):
        metadata = unpack(pack(metadata))
        self.preferences = metadata["preferences"]
        self.path = Path(folder) / DATABASE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=5)
        self.pending = 0
        self.last_flush = time.monotonic()
        self.batch_size = batch_size
        self.flush_seconds = flush_seconds
        try:
            existing = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if existing not in (0, SCHEMA_VERSION):
                raise ValueError(f"Unsupported inspection schema {existing}")
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.execute("PRAGMA foreign_keys=ON")
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY, value BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY, phase TEXT NOT NULL, seed INTEGER NOT NULL,
                    number INTEGER NOT NULL, day TEXT NOT NULL,
                    iteration_start INTEGER NOT NULL, expected_jobs INTEGER NOT NULL,
                    status TEXT NOT NULL, initial BLOB NOT NULL, summary BLOB,
                    UNIQUE(phase, seed, number)
                );
                CREATE TABLE IF NOT EXISTS actions (
                    phase TEXT NOT NULL, seed INTEGER NOT NULL,
                    iteration INTEGER NOT NULL,
                    episode_id TEXT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
                    step INTEGER NOT NULL, payload BLOB NOT NULL,
                    reservations BLOB NOT NULL,
                    PRIMARY KEY(phase, seed, iteration), UNIQUE(episode_id, step)
                );
                CREATE INDEX IF NOT EXISTS actions_episode ON actions(episode_id, step);
                """
            )
            self.connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            old = self.connection.execute(
                "SELECT value FROM metadata WHERE key='run'"
            ).fetchone()
            if old and unpack(old[0]) != metadata:
                raise ValueError(
                    "Trace config/input/source identity differs; use a new run"
                )
            if not old:
                self.connection.execute(
                    "INSERT INTO metadata VALUES ('run', ?)", (pack(metadata),)
                )
            self.connection.commit()
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.flush()
        finally:
            self.connection.close()

    def flush(self):
        """Commit all visible rows before any training checkpoint is persisted."""
        self.connection.commit()
        self.pending = 0
        self.last_flush = time.monotonic()

    def begin_episode(self, env, phase, seed, number, day, iteration):
        """Store immutable initial occupancy once; reject an unrecorded mid-case."""
        identity = episode_id(phase, seed, number)
        exists = self.connection.execute(
            "SELECT day FROM episodes WHERE id=?", (identity,)
        ).fetchone()
        if exists:
            if exists[0] != day:
                raise ValueError("Recorded episode day differs from checkpoint")
            return identity
        if env.steps:
            raise ValueError(
                "Cannot fabricate the missing beginning of a training episode"
            )
        initial = dict(
            start=float(env.start),
            time=float(env.time),
            arrivals_end=float(env.arrivals_end),
            deadline=float(env.deadline),
            topology=env.topology,
            warm_busy={str(node): float(end) for node, end in env.warm_busy.items()},
            initial_potential=float(env.initial_potential),
            observation=env.observation().tolist(),
        )
        self.connection.execute(
            "INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?,NULL)",
            (
                identity,
                phase,
                seed,
                number,
                day,
                iteration,
                len(env.jobs),
                "partial",
                pack(initial),
            ),
        )
        return identity

    def record_action(
        self,
        identity,
        env,
        before,
        action,
        info,
        rewards,
        *,
        iteration,
        exploration=False,
        q_details=None,
    ):
        """Record the committed job once, using exact float32 stored replay rewards."""
        from .rewards import scalarize

        phase, seed, _ = identity.rsplit(":", 2)
        record = dict(
            **before,
            action=int(action),
            iteration=int(iteration),
            next_time=float(env.time),
            exploration=bool(exploration),
            q_details=q_details,
            agent_rewards=np.asarray(rewards, dtype=np.float32).tolist(),
            agent_objective_rewards=[
                scalarize(info["reward_components"], weights, env.reward_mode)
                for weights in self.preferences
            ],
            info={key: value for key, value in info.items() if key != "action_mask"},
        )
        self.connection.execute(
            "INSERT INTO actions VALUES (?,?,?,?,?,?,?)",
            (
                phase,
                int(seed),
                iteration,
                identity,
                env.steps,
                pack(record),
                pack_branches(env.assignments[before["job_id"]]),
            ),
        )
        self.pending += 1
        if (
            self.pending >= self.batch_size
            or time.monotonic() - self.last_flush >= self.flush_seconds
        ):
            self.flush()

    def finish_episode(self, identity, metrics):
        """Persist verified completion, agent returns, and full accounting totals."""
        rows = self.connection.execute(
            "SELECT payload FROM actions WHERE episode_id=? ORDER BY step", (identity,)
        ).fetchall()
        if (
            len(rows) != metrics["jobs"]
            or metrics["completed"] != metrics["jobs"]
            or metrics["unfinished"]
        ):
            raise ValueError("Trace cannot certify incomplete episode accounting")
        records = [unpack(row[0]) for row in rows]
        actions = np.bincount(
            [row["action"] for row in records], minlength=len(metrics["action_counts"])
        )
        if actions.tolist() != metrics["action_counts"]:
            raise ValueError("Trace actions disagree with simulator accounting")
        summary = dict(
            metrics,
            agent_reward_sums=np.sum(
                [row["agent_rewards"] for row in records], axis=0
            ).tolist(),
            agent_objective_sums=np.sum(
                [row["agent_objective_rewards"] for row in records], axis=0
            ).tolist(),
        )
        self.connection.execute(
            "UPDATE episodes SET status='complete', summary=? WHERE id=?",
            (pack(summary), identity),
        )
        self.flush()

    def mark_truncated(self, identity, reason):
        """Keep the valid prefix and rejection reason; never invent completion metrics."""
        self.connection.execute(
            "UPDATE episodes SET status='truncated', summary=? WHERE id=?",
            (pack({"reason": reason}), identity),
        )
        self.flush()

    def watermark(self, phase, seed, iteration, episode, step):
        """Latest-checkpoint cursor; flushing first prevents checkpoint-ahead-of-trace."""
        self.flush()
        return dict(
            phase=phase, seed=seed, iteration=iteration, episode=episode, step=step
        )

    def reconcile(self, phase, seed, watermark):
        """Remove only uncheckpointed crash suffixes, then validate the saved prefix.

        This never prunes committed history for space. A checkpoint without a trace
        cursor must not be relabeled as a fully instrumented historical run.
        """
        if watermark["phase"] != phase or watermark["seed"] != seed:
            raise ValueError("Trace checkpoint phase/seed mismatch")
        self.connection.execute(
            "DELETE FROM actions WHERE phase=? AND seed=? AND iteration>?",
            (phase, seed, watermark["iteration"]),
        )
        self.connection.execute(
            "DELETE FROM episodes WHERE phase=? AND seed=? AND number>?",
            (phase, seed, watermark["episode"]),
        )
        identity = episode_id(phase, seed, watermark["episode"])
        count = self.connection.execute(
            "SELECT count(*) FROM actions WHERE episode_id=?", (identity,)
        ).fetchone()[0]
        total, first, last = self.connection.execute(
            "SELECT count(*),min(iteration),max(iteration) FROM actions WHERE phase=? AND seed=?",
            (phase, seed),
        ).fetchone()
        if (
            count != watermark["step"]
            or total != watermark["iteration"]
            or (total and (first != 1 or last != watermark["iteration"]))
        ):
            self.connection.rollback()
            raise ValueError(
                "Saved checkpoint has missing inspection actions; no fabricated resume"
            )
        self.connection.execute(
            "UPDATE episodes SET status='partial', summary=NULL WHERE id=?", (identity,)
        )
        self.flush()


# CORE: load an episode and reconstruct its queues
def read_overview(path):
    """Read episode totals without deserializing all action records or models."""
    with read_database(path) as connection:
        metadata = unpack(
            connection.execute("SELECT value FROM metadata WHERE key='run'").fetchone()[
                0
            ]
        )
        rows = connection.execute(
            "SELECT e.id,e.phase,e.seed,e.number,e.day,e.status,e.expected_jobs,"
            "e.summary,count(a.step) FROM episodes e LEFT JOIN actions a ON e.id=a.episode_id "
            "GROUP BY e.id ORDER BY e.phase,e.seed,e.number"
        ).fetchall()
    episodes = [
        dict(
            id=row[0],
            phase=row[1],
            seed=row[2],
            number=row[3],
            day=row[4],
            status=row[5],
            expected_jobs=row[6],
            summary=unpack(row[7]) if row[7] else {},
            steps=row[8],
        )
        for row in rows
    ]
    return metadata, episodes


def read_episode(path, identity):
    """Fetch one episode atomically; no replay or new policy inference is involved."""
    with read_database(path) as connection:
        row = connection.execute(
            "SELECT initial,status,summary,day,expected_jobs FROM episodes WHERE id=?",
            (identity,),
        ).fetchone()
        if row is None:
            raise ValueError("Selected episode is no longer present; refresh the run")
        actions = connection.execute(
            "SELECT step,payload,reservations FROM actions WHERE episode_id=? ORDER BY step",
            (identity,),
        ).fetchall()
    records = []
    for expected, (step, payload, branches) in enumerate(actions, start=1):
        if step != expected:
            raise ValueError("Missing action in episode; playback would be misleading")
        record = unpack(payload)
        record["branches"] = unpack_branches(branches)
        records.append(record)
    return dict(
        id=identity,
        initial=unpack(row[0]),
        status=row[1],
        summary=unpack(row[2]) if row[2] else {},
        day=row[3],
        expected_jobs=row[4],
        actions=records,
    )


def reconstruct(episode, step, clock="after_action"):
    """Rebuild all VCs using ONLY reservations committed through selected step.

    clock='after_action' is the selected arrival instant after assignment;
    'next_arrival' uses the following arrival or final drain. Intervals are
    [start,end). Actual idle slots can include gaps before future reservations;
    'available' follows the simulator's more conservative release-heap meaning.
    """
    if not 0 <= step <= len(episode["actions"]) or clock not in (
        "after_action",
        "next_arrival",
    ):
        raise ValueError("Invalid action position or clock")
    initial = episode["initial"]
    top = initial["topology"]
    nodes = np.asarray(top["node_counts"], int)
    slots_per_node = int(top["gpus_per_node"])
    offsets = np.r_[0, np.cumsum(nodes)]
    capacities = nodes * slots_per_node
    node_vcs = np.repeat(np.arange(len(nodes)), nodes)
    releases = np.full(int(nodes.sum()) * slots_per_node, initial["start"], float)
    selected = episode["actions"][step - 1] if step else None
    now = (
        initial["time"]
        if selected is None
        else selected["decision_time" if clock == "after_action" else "next_time"]
    )
    running = np.zeros(len(nodes), int)
    waiting_jobs = np.zeros(len(nodes), int)
    partial_jobs = np.zeros(len(nodes), int)
    warm = []
    for label, end in initial["warm_busy"].items():
        node = int(label)
        vc = int(node_vcs[node])
        releases[node * slots_per_node : (node + 1) * slots_per_node] = end
        if end > now:
            running[vc] += slots_per_node
            warm.append(
                dict(
                    vc=vc,
                    node=node,
                    start=initial["start"],
                    end=end,
                    label=f"Warm node {node} (conservative occupancy)",
                )
            )
    jobs = []
    for index, record in enumerate(episode["actions"][:step], start=1):
        vc, branches = record["action"], record["branches"]
        slot_ids = branches["node"].astype(np.int64) * slots_per_node + branches["gpu"]
        if (
            len(branches) != record["demand"]
            or len(np.unique(slot_ids)) != len(slot_ids)
            or (slot_ids < 0).any()
            or (slot_ids >= len(releases)).any()
            or (branches["gpu"] < 0).any()
            or (branches["gpu"] >= slots_per_node).any()
            or not np.all(node_vcs[branches["node"]] == vc)
            or not np.isfinite(branches["start"]).all()
            or not np.isfinite(branches["end"]).all()
            or np.any(releases[slot_ids] > branches["start"] + 1e-8)
            or np.any(branches["start"] < record["submit"])
            or not np.allclose(
                branches["end"] - branches["start"],
                record["runtime"],
                rtol=0,
                atol=1e-7,
            )
        ):
            raise ValueError("Invalid or overlapping recorded GPU reservations")
        releases[slot_ids] = branches["end"]
        active = int(
            np.count_nonzero((branches["start"] <= now) & (now < branches["end"]))
        )
        pending = int(np.count_nonzero(branches["start"] > now))
        finished = int(np.count_nonzero(branches["end"] <= now))
        if finished == len(branches):
            state = "completed"
        elif pending == len(branches):
            state = "waiting"
            waiting_jobs[vc] += 1
        elif pending:
            state = "partially running"
            partial_jobs[vc] += 1
        else:
            state = "running"
        running[vc] += active
        jobs.append(
            dict(
                step=index,
                job_id=record["job_id"],
                vc=vc,
                state=state,
                demand=record["demand"],
                running_branches=active,
                pending_branches=pending,
                finished_branches=finished,
                submit=record["submit"],
                runtime=record["runtime"],
                first_start=float(branches["start"].min()),
                last_start=float(branches["start"].max()),
                end=float(branches["end"].max()),
                wait_seconds=float(branches["start"].max() - record["submit"]),
            )
        )
    clusters = []
    for vc, size in enumerate(capacities):
        ends = releases[offsets[vc] * slots_per_node : offsets[vc + 1] * slots_per_node]
        clusters.append(
            dict(
                vc=vc,
                nodes=int(nodes[vc]),
                capacity=int(size),
                running=int(running[vc]),
                idle=int(size - running[vc]),
                available=int(np.count_nonzero(ends <= now)),
                waiting_jobs=int(waiting_jobs[vc]),
                partial_jobs=int(partial_jobs[vc]),
                pressure_seconds=float(np.maximum(ends - now, 0).mean()),
                selected=bool(selected and selected["action"] == vc),
            )
        )
    return dict(
        time=float(now),
        clusters=clusters,
        jobs=jobs,
        warm=warm,
        selected=selected,
        releases=releases,
    )


# MISCELLANEOUS: charts and saved-run discovery
def action_counts(episode, step=None):
    """Exact route histogram; an empty prefix is zeros, not the full episode."""
    count = len(episode["initial"]["topology"]["node_counts"])
    rows = episode["actions"] if step is None else episode["actions"][:step]
    return np.bincount([row["action"] for row in rows], minlength=count)


def reward_curves(episodes, field="agent_reward_sums"):
    """Exact completed-episode totals/means/cumulative sums, partitioned by seed/phase."""
    cumulative = {}
    rows = []
    for episode in sorted(
        episodes, key=lambda item: (item["phase"], item["seed"], item["number"])
    ):
        if episode["status"] != "complete":
            continue
        values = episode["summary"].get(field)
        jobs = episode["summary"].get("jobs")
        if values is None or not jobs:
            continue
        for index, total in enumerate(values):
            group = (episode["phase"], episode["seed"], index)
            cumulative[group] = cumulative.get(group, 0.0) + total
            rows.append(
                dict(
                    episode=episode["number"],
                    day=episode["day"],
                    agent=AGENT_NAMES[index],
                    total=total,
                    mean=total / jobs,
                    cumulative=cumulative[group],
                    jobs=jobs,
                )
            )
    return rows


def discover_runs(root):
    """List only result folders containing supported summaries/status or traces."""
    results = Path(root) / "results"
    if not results.exists():
        return []
    return sorted(
        [
            folder
            for folder in results.iterdir()
            if folder.is_dir()
            and (
                (folder / DATABASE).exists()
                or (folder / "status.json").exists()
                or any(folder.glob("*episodes.json"))
            )
        ],
        key=lambda folder: (not (folder / DATABASE).exists(), folder.name),
    )


def read_status(folder):
    """Status is informational, not proof that a PID is live or stopped."""
    path = Path(folder) / "status.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return {"status": "unreadable", "error": str(exc)}


def legacy_episodes(folder):
    """Only existing aggregate fields; never invent old actions or scalar returns."""
    rows = []
    for path in sorted(Path(folder).glob("*_episodes.json")):
        match = re.fullmatch(r"(.+)_seed(\d+)(?:_agent(\d+))?_episodes", path.stem)
        if not match:
            continue
        try:
            values = json.loads(path.read_text())
            if not isinstance(values, list) or any(
                not isinstance(row, dict) for row in values
            ):
                raise ValueError("expected a list of episode objects")
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid summary {path.name}: {exc}") from exc
        for number, summary in enumerate(values, start=1):
            rows.append(
                dict(
                    phase=match[1],
                    seed=int(match[2]),
                    agent=match[3],
                    number=number,
                    day=summary.get("window", "unknown"),
                    protocol=summary.get("protocol", "legacy"),
                    summary=summary,
                    source=path.name,
                )
            )
    return rows


def trace_size(folder):
    """Include live WAL bytes, not just the main database file."""
    return sum(
        path.stat().st_size
        for path in Path(folder).glob(DATABASE + "*")
        if path.is_file()
    )


# MISCELLANEOUS: SQLite access and trace encoding
@contextmanager
def read_database(path):
    """Open an existing local database read-only; no schema migration or creation."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("This run has no action trace")
    connection = None
    try:
        connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)
        connection.execute("PRAGMA query_only=ON")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported inspection schema {version}; expected {SCHEMA_VERSION}"
            )
        # One transaction makes headers/rows consistent during live batch commits.
        connection.execute("BEGIN")
        yield connection
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot read inspection database: {exc}") from exc
    finally:
        if connection is not None:
            connection.close()


def episode_id(phase, seed, number):
    """A repeated workload day is still a distinct numbered episode."""
    return f"{phase}:{seed}:{number}"


def pack(value):
    """Losslessly compress finite JSON; no pickle or executable serialization."""
    raw = json.dumps(
        value, default=json_default, allow_nan=False, separators=(",", ":")
    )
    return zlib.compress(raw.encode(), level=1)


def unpack(value):
    """Read our JSON contract; reject corrupt or excessively large records."""
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(value, 16 * 1024 * 1024)
        if decoder.unconsumed_tail or not decoder.eof:
            raise ValueError("Oversized or incomplete compressed record")

        def reject_constant(value):
            raise ValueError(f"Nonfinite JSON number: {value}")

        return json.loads(raw, parse_constant=reject_constant)
    except (ValueError, TypeError, zlib.error) as exc:
        raise ValueError(f"Invalid inspection record: {exc}") from exc


def pack_branches(assignments):
    """Encode (logical node, node-local GPU, start, end), 24 raw bytes/branch."""
    values = np.array([tuple(row) for row in assignments], dtype=BRANCH_DTYPE)
    return zlib.compress(values.tobytes(), level=1)


def unpack_branches(value):
    """Decode a reservation delta into an owned structured array."""
    try:
        raw = zlib.decompress(value)
        if len(raw) % BRANCH_DTYPE.itemsize:
            raise ValueError("Invalid branch array length")
        return np.frombuffer(raw, dtype=BRANCH_DTYPE).copy()
    except (ValueError, zlib.error) as exc:
        raise ValueError(f"Invalid reservation delta: {exc}") from exc


def json_default(value):
    """Encode NumPy scalars/arrays without accepting nonfinite JSON numbers."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported trace value: {type(value).__name__}")


# MISCELLANEOUS: standalone May diagnostic
def record_diagnostic(root, run_id="dashboard-may-demo"):
    """Record one complete earliest-finish May day, plus paired timing evidence.

    Uses existing preparation machinery (which can fit a missing-power predictor
    if caches are absent), but creates no RL learners, checkpoints or June runs.
    A completed diagnostic is reusable; never overwrite an existing experiment.
    """
    import hashlib
    import shutil
    from .data import prepare
    from .evaluate import Heuristic, rollout
    from .rewards import fit_carbon_scale, scalarize
    from .train import (
        eligible_days,
        make_env,
        make_topology,
        source_fingerprints,
        validate_config,
        worker_lock,
        write_json,
    )

    root = Path(root)
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Diagnostic run ID must be one folder name")
    folder = root / "results" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    with worker_lock(folder):
        report_path = folder / "diagnostic_report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
            read_overview(folder / DATABASE)
            return report
        if (folder / DATABASE).exists() or (folder / "configuration.json").exists():
            raise ValueError(
                "Incomplete/existing diagnostic; choose a new --run-id, do not overwrite"
            )
        config = json.loads((root / "config.json").read_text())
        validate_config(config)
        print(
            "Preparing one May heuristic case. No RL training or June evaluation.",
            flush=True,
        )
        bundle = prepare(root)
        topology = make_topology(bundle, config)
        days, excluded = eligible_days(
            bundle, [f"2021-05-{d:02}" for d in range(1, 22)], topology
        )
        topology["reward_scale"] = fit_carbon_scale(bundle, days, topology)
        day = days[0]
        reference = make_env(bundle, day, topology)
        started = time.perf_counter()
        plain_metrics = rollout(reference, Heuristic("earliest_finish"))
        plain_seconds = time.perf_counter() - started
        env = make_env(bundle, day, topology)
        metadata = dict(
            run_id=run_id,
            protocol=config["protocol"],
            kind="heuristic diagnostic",
            policy="earliest_finish",
            preferences=config["preferences"],
            config=config,
            files=bundle["manifest"]["files"],
            source=source_fingerprints(),
            warning="Heuristic diagnostic, not trained-policy performance. Emissions provisional.",
        )
        started = time.perf_counter()
        with TraceRecorder(folder, metadata) as recorder:
            identity = recorder.begin_episode(env, "diagnostic", 0, 1, day, 0)
            while env.cursor < len(env.jobs):
                before = decision_snapshot(env)
                action = Heuristic("earliest_finish").act(env)
                _, _, done, truncated, info = env.step(action)
                if truncated:
                    recorder.mark_truncated(identity, info["reason"])
                    raise ValueError("Diagnostic lacks complete tail coverage")
                rewards = [
                    scalarize(
                        info["learning_reward_components"], weights, env.reward_mode
                    )
                    + info["shaping_reward"]
                    for weights in config["preferences"]
                ]
                recorder.record_action(
                    identity, env, before, action, info, rewards, iteration=env.steps
                )
                if done:
                    recorder.finish_episode(identity, env.metrics())
        recorded_seconds = time.perf_counter() - started
        if env.assignments != reference.assignments or env.metrics() != plain_metrics:
            raise AssertionError(
                "Recording changed the paired heuristic schedule or accounting"
            )
        episode = read_episode(folder / DATABASE, identity)
        rebuilt = reconstruct(episode, len(episode["actions"]), "next_arrival")
        if any(
            row["running"] or row["waiting_jobs"] or row["partial_jobs"]
            for row in rebuilt["clusters"]
        ):
            raise AssertionError("Diagnostic failed complete draining")
        total_bytes = trace_size(folder)
        final_days, _ = eligible_days(
            bundle, [f"2021-05-{d:02}" for d in range(1, 32)], topology
        )
        from .train import case_jobs

        mean_selection = sum(len(case_jobs(bundle, d)[0]) for d in days) / len(days)
        mean_final = sum(len(case_jobs(bundle, d)[0]) for d in final_days) / len(
            final_days
        )
        projected_decisions = (
            config["episodes_per_phase"]
            * (mean_selection + len(config["seeds"]) * mean_final)
            if "episodes_per_phase" in config
            else config["steps_per_agent"] * (1 + len(config["seeds"]))
        )
        report = dict(
            status="diagnostic_complete",
            day=day,
            jobs=len(env.jobs),
            actions=len(episode["actions"]),
            metrics=plain_metrics,
            policy="earliest_finish",
            rl_learning=False,
            june_evaluation=False,
            source=metadata["source"],
            files=metadata["files"],
            excluded=excluded,
            recorded_seconds=recorded_seconds,
            unrecorded_seconds=plain_seconds,
            overhead_percent=100 * (recorded_seconds / plain_seconds - 1),
            timing_note="One paired May case, unrecorded first; includes trace I/O and episode finalization, not a robust CPU benchmark.",
            bytes=total_bytes,
            bytes_per_action=total_bytes / len(env.jobs),
            projected_configured_trace_bytes=projected_decisions
            * total_bytes
            / len(env.jobs),
            projection_note="Single-day bytes/action times eligible May mean job counts and configured phases/seeds; excludes model checkpoints and WAL/save headroom.",
            free_disk_bytes=shutil.disk_usage(folder).free,
            assignments_sha256=hashlib.sha256(
                json.dumps(env.assignments, sort_keys=True).encode()
            ).hexdigest(),
            checks=dict(
                identical_assignments=True,
                identical_metrics=True,
                complete_accounting=True,
                independent_ledger_drained=True,
            ),
            warning=metadata["warning"],
        )
        write_json(report_path, report)
        write_json(
            folder / "status.json",
            {key: report[key] for key in ("status", "day", "jobs", "warning")},
        )
        return report


def main():
    """Explicit bounded diagnostic CLI; ordinary import is read-only/inert."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-diagnostic", action="store_true", required=True)
    parser.add_argument("--run-id", default="dashboard-may-demo")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        print(
            json.dumps(
                record_diagnostic(root, args.run_id), indent=2, default=json_default
            )
        )
    except (ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Diagnostic failed: {exc}\n")


if __name__ == "__main__":
    main()
