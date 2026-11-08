"""Read-only Streamlit inspector. Launch with `make dashboard`.

Only saved SQLite traces/JSON summaries are read. There are intentionally no
worker, training, inference, predictor, dataset-preparation, or delete controls.
Use `make inspect-demo` separately to explicitly record one May heuristic case.
"""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.inspection import (
    AGENT_NAMES,
    DATABASE,
    action_counts,
    discover_runs,
    legacy_episodes,
    read_episode,
    read_overview,
    read_status,
    reconstruct,
    reward_curves,
    trace_size,
)


ROOT = Path(os.environ.get("SCHEDULING_PROJECT_ROOT", Path(__file__).resolve().parent))
COLORS = {
    AGENT_NAMES[0]: "#0E8B89",
    AGENT_NAMES[1]: "#355FB2",
    AGENT_NAMES[2]: "#C18329",
}


# CORE: page layout and run selection
def main():
    st.set_page_config(page_title="Scheduling inspector", page_icon="🔎", layout="wide")
    st.title("Scheduling inspector")
    st.caption("Read-only · arrival-driven VC routing · all displayed clocks are UTC")
    st.warning(
        "Power and emissions are provisional. Shaped reward is not carbon savings. This page cannot start or control training."
    )
    folders = discover_runs(ROOT)
    if not folders:
        st.info(
            "No saved runs yet. Run `make inspect-demo` in a terminal to record one May heuristic episode without RL learning."
        )
        return
    folder = st.sidebar.selectbox("Run", folders, format_func=lambda path: path.name)
    st.sidebar.button("Refresh catalog", on_click=lambda: None)
    st.sidebar.caption(
        "No checkpoints or source datasets are loaded by this interface."
    )
    st.sidebar.markdown("[Jump to episode playback](#episode-playback)")
    try:
        if not (folder / DATABASE).exists():
            legacy_view(folder)
            return
        metadata, episodes = read_overview(folder / DATABASE)
        if metadata["kind"] == "heuristic diagnostic":
            st.info(
                "Heuristic diagnostic — not trained-policy performance. No RL learning occurred."
            )
        if not episodes:
            st.info(
                "The trace database exists but its first episode batch has not committed yet."
            )
            return
        phase = st.sidebar.selectbox(
            "Phase", list(dict.fromkeys(row["phase"] for row in episodes))
        )
        seed = st.sidebar.selectbox(
            "Seed", sorted({row["seed"] for row in episodes if row["phase"] == phase})
        )
        chosen = [
            row for row in episodes if row["phase"] == phase and row["seed"] == seed
        ]
        labels = {
            row[
                "id"
            ]: f"{row['number']} · {row['day']} · {row['status']} · {row['steps']} actions"
            for row in chosen
        }
        identity = st.sidebar.selectbox(
            "Episode",
            list(labels),
            format_func=labels.get,
            key=f"episode:{folder}:{phase}:{seed}",
        )
        with st.expander("Run identity / frozen settings"):
            st.json(metadata)
        report = folder / "diagnostic_report.json"
        if report.exists():
            with st.expander("Measured diagnostic overhead and storage projection"):
                st.json(json.loads(report.read_text()))
        st.header("Training / episode overview")
        overview(folder, phase, seed)
        st.divider()
        st.header("Episode playback")
        player(folder, identity, metadata)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        st.error(f"Cannot read this run: {exc}")


# CORE: training overview and episode playback
@st.fragment(run_every=5)
def overview(folder, phase, seed):
    """Refresh the lightweight overview, not the selected episode/action widgets."""
    try:
        metadata, episodes = read_overview(folder / DATABASE)
    except (ValueError, KeyError, TypeError) as exc:
        st.error(str(exc))
        return
    selected = [
        row for row in episodes if row["phase"] == phase and row["seed"] == seed
    ]
    status = read_status(folder)
    complete = [row for row in selected if row["status"] == "complete"]
    columns = st.columns(4)
    columns[0].metric("Recorded complete episodes", len(complete))
    columns[1].metric("Recorded actions", sum(row["steps"] for row in selected))
    columns[2].metric(
        "Trace storage (incl. live WAL)", f"{trace_size(folder) / 1024**2:.2f} MB"
    )
    columns[3].metric(
        "Reported run status", str(status.get("status", "No status file"))
    )
    if "epsilon" in status:
        st.caption(
            f"Worker-reported phase {status.get('phase')} / seed {status.get('seed')}; "
            f"iteration {status.get('iteration')}; epsilon {status['epsilon']:.4f}. "
            "Status is not a live process check."
        )
    status_path = folder / "status.json"
    if status_path.exists():
        st.caption("Last status-file update: " + utc(status_path.stat().st_mtime))
    st.caption(
        "Overview refreshes every 5 seconds. Curves exclude partial/truncated episodes. Refresh the catalog to discover new episodes."
    )
    label = st.radio(
        "Reward definition",
        ["Learning feedback", "Unshaped business utility"],
        horizontal=True,
        key=f"definition:{folder}:{phase}:{seed}",
    )
    field = (
        "agent_reward_sums" if label == "Learning feedback" else "agent_objective_sums"
    )
    rows = reward_curves(selected, field)
    if not rows:
        st.info(
            "No completed episode return is available yet. Partial traces can still be inspected below."
        )
        return
    frame = pd.DataFrame(rows)
    per_job = st.checkbox(
        "Show per-job average in the episode chart", key=f"mean:{folder}:{phase}:{seed}"
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Reward by episode")
        chart(
            px.line(
                frame,
                x="episode",
                y="mean" if per_job else "total",
                color="agent",
                markers=True,
                hover_data=["day", "jobs"],
                color_discrete_map=COLORS,
                labels={
                    "episode": "Episode number",
                    "mean": "Mean reward / job",
                    "total": "Episode reward sum",
                },
            ),
            f"episode-returns:{folder}:{phase}:{seed}",
        )
    with right:
        st.subheader("Cumulative across episodes")
        chart(
            px.line(
                frame,
                x="episode",
                y="cumulative",
                color="agent",
                markers=True,
                color_discrete_map=COLORS,
                labels={
                    "episode": "Episode number",
                    "cumulative": "Cumulative reward sum",
                },
            ),
            f"total-returns:{folder}:{phase}:{seed}",
        )
    st.caption(
        "Learning feedback includes reference centering and shaping; it is not kilograms saved. Business utility is separate. Episodes vary in job count."
    )
    if metadata["kind"] == "heuristic diagnostic":
        st.info(
            "These are three preference-weighted rewards for ONE heuristic schedule, not three trained agents or learning curves."
        )


@st.fragment(run_every=5)
def player(folder, identity, metadata):
    key = f"{folder}:{identity}"
    try:
        episode = cached_episode(str(folder / DATABASE), identity, revision(folder))
        length = len(episode["actions"])
        number_key, slider_key = key + ":action", key + ":slider"
        value = min(int(st.session_state.get(number_key, 0)), length)
        st.session_state.setdefault(number_key, value)
        st.session_state.setdefault(slider_key, value)
        if st.session_state[number_key] > length:
            st.session_state[number_key] = length
            st.session_state[slider_key] = length
        st.caption(
            f"{episode['day']} · {episode['status']} · {length}/{episode['expected_jobs']} committed actions. "
            "Batches flush every 250 actions or after 2 seconds on the next completed step."
        )
        if episode["status"] == "truncated":
            st.warning(
                "Truncated episode: "
                + episode["summary"].get("reason", "coverage rejected")
            )
        elif episode["status"] != "complete":
            st.warning(
                "Partial episode: full-case performance is not established. Visible uncheckpointed rows may roll back after worker recovery."
            )
        previous, next_column, direct = st.columns([1, 1, 3])
        previous.button(
            "Previous",
            disabled=value == 0,
            key=key + ":previous",
            on_click=move_position,
            args=(-1, length, number_key, slider_key),
        )
        next_column.button(
            "Next",
            disabled=value == length,
            key=key + ":next",
            on_click=move_position,
            args=(1, length, number_key, slider_key),
        )
        direct.number_input(
            "Action number (0 = initial state)",
            min_value=0,
            max_value=length,
            step=1,
            key=number_key,
            on_change=sync_position,
            args=(number_key, number_key, slider_key),
        )
        if length:
            st.slider(
                "Action position",
                0,
                length,
                key=slider_key,
                on_change=sync_position,
                args=(slider_key, number_key, slider_key),
            )
        position = int(st.session_state[number_key])
        clock = st.radio(
            "Queue clock",
            ["Immediately after assignment", "At next arrival / final drain"],
            horizontal=True,
            key=key + ":clock",
        )
        view = reconstruct(
            episode,
            position,
            (
                "after_action"
                if clock == "Immediately after assignment"
                else "next_arrival"
            ),
        )
        st.markdown(f"**Simulation clock: {utc(view['time'])}**")
        selected = view["selected"]
        if selected:
            st.subheader(
                f"Action {position}: Job {selected['job_id']} → VC {selected['action']}"
            )
            st.write(
                f"{selected['demand']} GPU branches · known runtime {selected['runtime']:.2f} s · "
                f"{'Random exploration' if selected['exploration'] else metadata.get('policy', 'Ensemble decision')}"
            )
            top = episode["initial"]["topology"]
            if top.get("observation_mode") in ("queue_carbon", "queue_pressure"):
                ci_index = 3 + 2 * len(top["node_counts"])
                st.caption(
                    f"Policy-visible last completed carbon bin: {selected['observation'][ci_index]:.2f} gCO2eq/kWh. This is past intensity, not a forecast."
                )
            info = selected["info"]
            details = pd.DataFrame(
                dict(
                    VC=np.arange(len(selected["legal_mask"])),
                    capacity_legal=selected["capacity_mask"],
                    service_legal=selected["legal_mask"],
                    candidate_wait_seconds=selected["candidate_wait_seconds"],
                    pressure_before_seconds=selected["pressure_before_seconds"],
                )
            )
            details.loc[~details.capacity_legal, "candidate_wait_seconds"] = np.nan
            st.dataframe(details, hide_index=True, width="stretch")
            a, b, c, d = st.columns(4)
            a.metric("Job QoS", f"{info['qos']:.6f}")
            b.metric("Settled job carbon (provisional kg)", f"{info['carbon_kg']:.6f}")
            c.metric("Shared shaping reward", f"{info['shaping_reward']:.6f}")
            d.metric("Service fallback", str(info["service"]["fallback"]))
            st.caption(
                "Full execution cost is settled retrospectively at routing time. It is not energy already consumed at this clock, and future power/CI are not policy observations."
            )
            with st.expander(
                "Reward breakdown, policy observation, Q scores and service details"
            ):
                reward_rows = []
                for index, preference in enumerate(metadata["preferences"]):
                    components = np.asarray(info["learning_reward_components"], float)
                    additive = info["reward_mode"] == "additive"
                    reward_rows.append(
                        dict(
                            Agent=AGENT_NAMES[index],
                            Carbon_weight=preference[0],
                            QoS_weight=preference[1],
                            Carbon_learning_term=float(
                                components[0] * preference[0]
                                if additive
                                else components[0] ** preference[0]
                            ),
                            QoS_learning_term=float(
                                components[1] * preference[1]
                                if additive
                                else components[1] ** preference[1]
                            ),
                            Combine=(
                                "sum + shaping" if additive else "product + shaping"
                            ),
                            Shared_shaping=info["shaping_reward"],
                            Actual_float32_replay_reward=selected["agent_rewards"][
                                index
                            ],
                            Business_utility=selected["agent_objective_rewards"][index],
                        )
                    )
                st.dataframe(
                    pd.DataFrame(reward_rows), hide_index=True, width="stretch"
                )
                st.json(
                    dict(
                        observation=selected["observation"],
                        service=info["service"],
                        raw_components=info["reward_components"],
                        centered_components=info["learning_reward_components"],
                        reference_carbon_kg=info["reference_carbon_kg"],
                        potential_before=info["potential_before"],
                        potential_after=info["potential_after"],
                    )
                )
                if selected["q_details"]:
                    st.json(selected["q_details"])
                else:
                    st.caption(
                        "Q scores were not evaluated for this random/heuristic action; none have been fabricated."
                    )
        else:
            st.info(
                "Initial state before the first action. Only warm occupancy is present."
            )
        queues(view, episode, key)
        st.subheader("Action distribution")
        scope = st.radio(
            "Distribution scope",
            ["Selected prefix", "Full recorded episode"],
            horizontal=True,
            key=key + ":distribution",
        )
        counts = action_counts(
            episode, position if scope == "Selected prefix" else None
        )
        frame = pd.DataFrame(
            dict(VC=[f"VC {i}" for i in range(len(counts))], Actions=counts)
        )
        frame["Percent"] = counts / max(1, counts.sum()) * 100
        chart(
            px.bar(frame, x="VC", y="Actions", hover_data=["Percent"]),
            key + ":actions-chart",
        )
        st.caption(
            "Concentration is not automatically collapse: capacity/service masks may force the route, or its outcome may genuinely be best."
        )
        st.subheader("Cumulative reward within this episode")
        episode_rewards(episode, position, key)
        with st.expander("Complete-case accounting / provenance"):
            st.json(episode["summary"])
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        st.error(f"Cannot faithfully display this trace: {exc}")


def queues(view, episode, key):
    st.subheader("All virtual clusters")
    columns = st.columns(4)
    for row in view["clusters"]:
        with columns[row["vc"] % 4]:
            with st.container(border=True):
                marker = " · selected" if row["selected"] else ""
                st.markdown(f"**VC {row['vc']}{marker}**")
                st.write(f"{row['nodes']} nodes · {row['capacity']} GPU slots")
                factor = episode["initial"]["topology"]["carbon_multipliers"][row["vc"]]
                st.caption(f"Synthetic carbon multiplier: {factor:.4f}")
                st.write(f"Running: **{row['running']}** · Idle now: **{row['idle']}**")
                st.write(
                    f"Waiting jobs: {row['waiting_jobs']} · Partial: {row['partial_jobs']}"
                )
                st.caption(
                    f"Release-heap available: {row['available']} · Pressure: {row['pressure_seconds']/60:.2f} min"
                )
    st.caption(
        "VC IDs are zero-based. Idle now counts no currently executing branch; a reserved future gap can be idle but unavailable under the simulator's release heap. Warm occupancy is conservative whole-node reservation."
    )
    vc = st.selectbox(
        "Queue / timeline VC",
        ["All"] + list(range(len(view["clusters"]))),
        format_func=lambda value: value if value == "All" else f"VC {value}",
        key=key + ":vc",
    )
    include_complete = st.checkbox(
        "Include completed jobs", key=key + ":include-completed"
    )
    jobs = [
        row
        for row in view["jobs"]
        if (vc == "All" or row["vc"] == vc)
        and (include_complete or row["state"] != "completed")
    ]
    st.subheader("Arrival-ordered queue details")
    table = pd.DataFrame(jobs)
    if not table.empty:
        table = table.sort_values(["vc", "step"])
        for name in ("submit", "first_start", "last_start", "end"):
            table[name] = table[name].map(utc)
    shown = paged_table(table, key + ":queue-page")
    if view["warm"]:
        with st.expander("Initial warm reservations still active"):
            warm = pd.DataFrame(view["warm"])
            for name in ("start", "end"):
                warm[name] = warm[name].map(utc)
            paged_table(warm, key + ":warm-page")
    if not jobs:
        return
    with st.expander("Reservation timeline for this queue page", expanded=False):
        st.caption(
            "Only jobs on the selected table page are drawn. Branches with identical start/end are grouped and labeled by count; exact node/GPU assignments are available below."
        )
        drawn_ids = set(shown["job_id"].tolist())
        bars = []
        for record in episode["actions"][: len(view["jobs"])]:
            if record["job_id"] not in drawn_ids:
                continue
            groups = {}
            for branch in record["branches"]:
                pair = (float(branch["start"]), float(branch["end"]))
                groups[pair] = groups.get(pair, 0) + 1
            for (start, end), count in groups.items():
                bars.append(
                    dict(
                        Job=f"VC {record['action']} · Job {record['job_id']}",
                        Start=pd.to_datetime(start, unit="s", utc=True),
                        End=pd.to_datetime(end, unit="s", utc=True),
                        Branches=count,
                        Seconds=end - start,
                    )
                )
        if bars:
            figure = px.timeline(
                pd.DataFrame(bars),
                x_start="Start",
                x_end="End",
                y="Job",
                color="Branches",
                hover_data=["Seconds"],
            )
            figure.update_yaxes(autorange="reversed")
            figure.add_vline(x=view["time"] * 1000, line_dash="dash")
            figure.update_layout(height=max(300, min(1000, len(drawn_ids) * 28)))
            chart(figure, key + ":timeline")
        identifier = st.selectbox(
            "Exact GPU reservations for job", sorted(drawn_ids), key=key + ":branch-job"
        )
        record = next(row for row in episode["actions"] if row["job_id"] == identifier)
        branches = pd.DataFrame.from_records(record["branches"])
        branches = branches.rename(
            columns={"node": "logical_node", "gpu": "node_local_gpu"}
        )
        for name in ("start", "end"):
            branches[name] = branches[name].map(utc)
        paged_table(branches, key + ":branch-page", page_size=50)


def episode_rewards(episode, position, key):
    """Show actual stored float32 replay rewards and separate unshaped utility."""
    actions = episode["actions"]
    if not actions:
        return
    field = st.radio(
        "Episode reward curve",
        ["Learning feedback", "Unshaped business utility"],
        horizontal=True,
        key=key + ":reward-type",
    )
    reward_field = (
        "agent_rewards" if field == "Learning feedback" else "agent_objective_rewards"
    )
    values = np.asarray([row[reward_field] for row in actions], dtype=float)
    cumulative = np.vstack([np.zeros(3), np.cumsum(values, axis=0)])
    # Full curve provides context; the vertical marker and metrics show the selected prefix.
    frame = pd.DataFrame(cumulative, columns=AGENT_NAMES)
    frame["Action"] = np.arange(len(frame))
    figure = px.line(
        frame.melt("Action", var_name="Agent", value_name="Reward"),
        x="Action",
        y="Reward",
        color="Agent",
        color_discrete_map=COLORS,
    )
    figure.add_vline(x=position, line_dash="dash", line_color="#718096")
    chart(figure, key + ":reward-curve")
    for index, column in enumerate(st.columns(3)):
        column.metric(
            AGENT_NAMES[index] + " prefix reward", f"{cumulative[position, index]:.6f}"
        )
    st.caption(
        "The curve includes the recorded full episode for context. Queue playback uses only the selected prefix. Terminal shaping is not a carbon saving."
    )


# MISCELLANEOUS: old summaries without action traces
def legacy_view(folder):
    st.warning(
        "Legacy summary only: this run did not record every action. Queue playback and exact missing returns cannot be reconstructed."
    )
    rows = legacy_episodes(folder)
    if not rows:
        st.info(
            "No supported episode summaries are available. Record a new diagnostic with `make inspect-demo`."
        )
        st.json(read_status(folder))
        return
    source = st.selectbox(
        "Summary file / convention", sorted({row["source"] for row in rows})
    )
    rows = [row for row in rows if row["source"] == source]
    # Never splice old independently trained agents or protocols into one curve.
    protocols = sorted({row["protocol"] for row in rows})
    protocol = st.selectbox("Recorded protocol", protocols)
    rows = [row for row in rows if row["protocol"] == protocol]
    fields = [
        field
        for field in ("training_reward_sum", "objective_reward_sum")
        if any(field in row["summary"] for row in rows)
    ]
    if fields:
        field = st.selectbox("Stored scalar reward", fields)
        values = [
            dict(episode=row["number"], reward=row["summary"][field])
            for row in rows
            if field in row["summary"]
        ]
        frame = pd.DataFrame(values)
        frame["cumulative"] = frame.reward.cumsum()
        chart(px.line(frame, x="episode", y=["reward", "cumulative"]), "legacy-curve")
    else:
        st.info(
            "Exact scalar episode rewards were not saved. Component means are not enough to reconstruct nonlinear training returns."
        )
    selected = st.selectbox(
        "Legacy episode",
        range(len(rows)),
        format_func=lambda index: f"Episode {rows[index]['number']} · {rows[index]['day']}",
    )
    summary = rows[selected]["summary"]
    counts = summary.get("action_counts")
    if counts is not None:
        chart(
            px.bar(
                x=[f"VC/action {i}" for i in range(len(counts))],
                y=counts,
                labels={"x": "Recorded action index", "y": "Actions"},
            ),
            "legacy-actions",
        )
    st.json(summary)


# MISCELLANEOUS: formatting, widgets, and episode cache
def utc(value):
    """Format every simulated clock explicitly as UTC, not the browser timezone."""
    return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def chart(figure, key):
    figure.update_layout(margin=dict(l=15, r=15, t=35, b=15), legend_title_text="")
    st.plotly_chart(figure, width="stretch", key=key)


def paged_table(frame, key, page_size=40):
    """Explicit pagination: every row is reachable without dumping huge queues."""
    if frame.empty:
        st.caption("No matching rows at this clock.")
        return frame
    pages = math.ceil(len(frame) / page_size)
    if pages > 1:
        if key in st.session_state and st.session_state[key] > pages:
            st.session_state[key] = pages
        page = st.number_input(
            "Table page", min_value=1, max_value=pages, value=1, key=key
        )
    else:
        page = 1
    start = (int(page) - 1) * page_size
    shown = frame.iloc[start : start + page_size]
    st.caption(
        f"Rows {start + 1}-{start + len(shown)} of {len(frame)}. Page {page}/{pages}."
    )
    st.dataframe(shown, hide_index=True, width="stretch")
    return shown


def sync_position(source, number_key, slider_key):
    """Widget callbacks run before rendering; keep direct entry/slider in sync."""
    value = int(st.session_state[source])
    st.session_state[number_key] = value
    st.session_state[slider_key] = value


def move_position(delta, maximum, number_key, slider_key):
    value = max(0, min(maximum, int(st.session_state[number_key]) + delta))
    st.session_state[number_key] = value
    st.session_state[slider_key] = value


@st.cache_data(max_entries=4, show_spinner=False)
def cached_episode(path, identity, revision):
    """Bounded episode cache; file/WAL identity invalidates it on live writes/recovery."""
    return read_episode(path, identity)


def revision(folder):
    return tuple(
        (path.name, path.stat().st_size, path.stat().st_mtime_ns)
        # Shared-memory lock bookkeeping can change during read-only access;
        # only the database/WAL signal a change in committed episode content.
        for path in (folder / DATABASE, folder / (DATABASE + "-wal"))
        if path.is_file()
    )


if __name__ == "__main__":
    main()
