"""Inference-only routing policies and physical-metric comparisons.

The legacy paper reward helpers support reference audits. Current v4 learning
reward lives in rewards.py; neither Pareto comparisons nor checkpoint benchmarks
interpret shaped reward as carbon savings. Importing this module performs no work.
"""

import json
from pathlib import Path
import numpy as np


def paper_rewards(runtime, wait, emissions):
    """Eqs. 6-9. Input emissions are kg; convert explicitly to grams."""
    return 1 / (1 + np.log(np.e + emissions * 1000)), 1 + runtime / (runtime + wait)


def multiplicative_reward(runtime, wait, emissions, weights):
    """Legacy scalar utility; runtime/wait are seconds, emissions are kilograms."""
    carbon, qos = paper_rewards(runtime, wait, emissions)
    return carbon ** weights[0] * qos ** weights[1]


def combined_q(agents, weights, state, mask, diagnostics=None):
    """Return float[J] ensemble scores; illegal VCs receive negative infinity.

    For EACH agent, standardize only its legal-action Q values. Then combine
    with nonnegative ensemble weights normalized to sum to one. These weights
    choose among AGENTS, unlike [carbon,QoS] preferences used inside rewards.
    state is float[F], mask bool[J]. Q-score normalization is not reward scaling.
    """
    weights = np.asarray(weights, float)
    if (
        len(agents) != len(weights)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or weights.sum() <= 0
        or not np.asarray(mask).any()
    ):
        raise ValueError("invalid ensemble weights/mask")
    combined_scores = np.zeros(len(mask))
    if diagnostics is not None:
        diagnostics.update(agent_q_values=[], agent_standardized_q=[])
    for weight, agent in zip(weights / weights.sum(), agents):
        q_values = agent.q_values(state)
        if q_values.shape != combined_scores.shape or not np.isfinite(q_values).all():
            raise ValueError("invalid agent Q scores")
        legal_q_values = q_values[mask]
        standardized = (q_values - legal_q_values.mean()) / max(
            legal_q_values.std(), 1e-8
        )
        # Preserve the original operation order (including floating-point ties).
        combined_scores += (
            weight
            * (q_values - legal_q_values.mean())
            / max(legal_q_values.std(), 1e-8)
        )
        if diagnostics is not None:
            diagnostics["agent_q_values"].append(q_values.tolist())
            diagnostics["agent_standardized_q"].append(
                [
                    float(value) if legal else None
                    for value, legal in zip(standardized, mask)
                ]
            )
    if diagnostics is not None:
        diagnostics["combined_scores"] = [
            float(value) if legal else None
            for value, legal in zip(combined_scores, mask)
        ]
    return np.where(mask, combined_scores, -np.inf)


class Ensemble:
    """Fixed agent mixture used for action choice; does not update any learner."""

    def __init__(self, agents, weights):
        self.agents, self.weights = agents, weights

    def act(self, env):
        """Choose one legal VC using the environment's CURRENT observation/mask."""
        return int(
            combined_q(
                self.agents, self.weights, env.observation(), env.mask()
            ).argmax()
        )


class Heuristic:
    """Simple controls using the identical FIFO simulator and service mask.

    earliest_finish: minimize this job's latest branch end, ties by VC index.
    lowest_carbon: minimize static synthetic VC factor, NOT future actual CI.
    round_robin: index into currently legal VCs using the decision counter.
    None can HOLD, omit jobs, or bypass the configured resource/service bounds.
    """

    def __init__(self, kind):
        if kind not in ("earliest_finish", "lowest_carbon", "round_robin"):
            raise ValueError("not a VC routing baseline")
        self.kind = kind

    def act(self, env):
        """Return a zero-based legal VC index without changing reservations."""
        legal = np.flatnonzero(env.mask())
        if self.kind == "lowest_carbon":
            return int(min(legal, key=lambda a: (env.factors[a], a)))
        if self.kind == "round_robin":
            return int(legal[env.steps % len(legal)])
        return int(
            min(legal, key=lambda a: (max(end for _, _, end in env.preview(a)), a))
        )


def rollout(env, policy):
    """Run a COMPLETE case, returning verified metrics; reject a missing tail.

    policy.act(env) may inspect the public environment for a diagnostic baseline.
    Ensemble policies only use observation()/mask(). No optimizer runs here.
    """
    while True:
        _, _, done, truncated, _ = env.step(policy.act(env))
        if truncated:
            raise ValueError(
                "episode execution tail crossed its allowed carbon/month boundary"
            )
        if done:
            return env.metrics()


def pareto(rows):
    """Keep nondominated rows: lower cohort kg AND higher mean QoS are better.

    Input rows must already describe comparable cohorts with complete accounting.
    Shaped reward is deliberately absent from this physical-metric comparison.
    """
    return [
        candidate
        for candidate in rows
        if not any(
            competitor["cohort_emissions_kg_provisional"]
            <= candidate["cohort_emissions_kg_provisional"]
            and competitor["paper_mean_qos"] >= candidate["paper_mean_qos"]
            and (
                competitor["cohort_emissions_kg_provisional"]
                < candidate["cohort_emissions_kg_provisional"]
                or competitor["paper_mean_qos"] > candidate["paper_mean_qos"]
            )
            for competitor in rows
        )
    ]


def weight_grid(resolution=0.1):
    """Return three-agent mixture tuples on a fixed unit-simplex grid.

    Example: resolution=0.5 gives six nonnegative triples summing to one.
    This grid must be frozen on May before any June evaluation.
    """
    denom = round(1 / resolution)
    if denom < 1 or not np.isclose(denom * resolution, 1):
        raise ValueError("ensemble resolution must divide one")
    return [
        (a / denom, b / denom, (denom - a - b) / denom)
        for a in range(denom + 1)
        for b in range(denom - a + 1)
    ]


def build_report(folder):
    """Write benchmark_report.md from saved, already evaluated June result rows.

    Count carbon-reducing ensemble points whose QoS is at least each baseline's.
    This is descriptive, not permission to choose June-best weights for training.
    Reports retain the provisional-emissions and June-development warnings.
    """
    folder = Path(folder)
    rows = json.loads((folder / "june_results.json").read_text())
    baselines = [
        r for r in rows if r["policy"] in ("earliest_finish", "historical_log")
    ]
    lines = [
        "# Virtual-cluster routing: May training / June evaluation",
        "",
        "Power/emissions are provisional, not verified physical emissions. Synthetic VC factors are included.",
        "The ensemble weight grid, topology, preprocessing and training settings were frozen using May only.",
        "June frontiers are descriptive evaluations of that frozen grid, not June-selected deployment policies.",
        "",
        "| Day | Seed | Baseline | Cohort kg | QoS | QoS-matched reducing ensemble points |",
        "|---|---:|---|---:|---:|---:|",
    ]
    configuration = folder / "configuration.json"
    if (
        configuration.exists()
        and json.loads(configuration.read_text()).get("june_role")
        == "development_after_v1_inspection"
    ):
        lines[2:2] = [
            "June is DEVELOPMENT data: v1 June failures motivated this redesign. "
            "May-only fitting/selection does not restore untouched-test status.",
            "",
        ]
    improved = 0
    for baseline in baselines:
        matching = [
            r
            for r in rows
            if r["window"] == baseline["window"]
            and r["seed"] == baseline["seed"]
            and r["policy"] == "ensemble"
            and r["paper_mean_qos"] >= baseline["paper_mean_qos"]
            and r["cohort_emissions_kg_provisional"]
            < baseline["cohort_emissions_kg_provisional"]
        ]
        improved += bool(matching)
        lines.append(
            f"| {baseline['window']} | {baseline['seed']} | {baseline['policy']} | {baseline['cohort_emissions_kg_provisional']:.6f} | "
            f"{baseline['paper_mean_qos']:.6f} | {len(matching)} |"
        )
    lines += [
        "",
        f"{improved}/{len(baselines)} paired day/seed/baseline comparisons have a QoS-matched reducing ensemble point.",
        "All cohort jobs and execution tails must pass resource/accounting verification. Warm energy is reported separately.",
        "See june_results.json for each agent, every frozen ensemble weight, service tails, and power/GPU-proxy cohorts.",
    ]
    if improved < len(baselines):
        lines += [
            "",
            "## Benchmark not established in all cases",
            "",
            "Do not attribute this to forecasting: the strict Eq. 3 observation has no CI forecast. Do not claim insufficient",
            "training, power error or capacity fragmentation as a demonstrated cause without additional evidence.",
            "A bounded next study should compare fixed-factor=1 vs synthetic factors, requested-GPU-only vs proxy cohorts,",
            "known length vs estimated length, and strict paper state vs a causal CI/queue-state extension.",
            "Any June-motivated tuning makes June development data. Use May for retraining and a new untouched test set.",
        ]
    (folder / "benchmark_report.md").write_text("\n".join(lines) + "\n")
    return lines
