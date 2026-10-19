"""Paper reward, standardized-Q ensemble, comparable routing baselines."""
import json
from pathlib import Path
import numpy as np


def paper_rewards(runtime, wait, emissions):
    """Eqs. 6-9. Input emissions are kg; convert explicitly to grams."""
    return 1/(1+np.log(np.e+emissions*1000)), 1+runtime/(runtime+wait)


def multiplicative_reward(runtime, wait, emissions, weights):
    carbon, qos = paper_rewards(runtime, wait, emissions)
    return carbon**weights[0]*qos**weights[1]


def combined_q(agents, weights, state, mask):
    weights = np.asarray(weights, float)
    if (len(agents) != len(weights) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0 or not np.asarray(mask).any()):
        raise ValueError('invalid ensemble weights/mask')
    combined = np.zeros(len(mask))
    for weight, agent in zip(weights/weights.sum(), agents):
        q = agent.q_values(state)
        if q.shape != combined.shape or not np.isfinite(q).all():
            raise ValueError('invalid agent Q scores')
        valid = q[mask]
        combined += weight*(q-valid.mean())/max(valid.std(), 1e-8)
    return np.where(mask, combined, -np.inf)


class Ensemble:
    def __init__(self, agents, weights):
        self.agents, self.weights = agents, weights

    def act(self, env):
        return int(combined_q(self.agents, self.weights, env.observation(), env.mask()).argmax())


class Heuristic:
    """No HOLD action; each baseline routes into the same FIFO GPU scheduler."""
    def __init__(self, kind):
        if kind not in ('earliest_finish', 'lowest_carbon', 'round_robin'):
            raise ValueError('not a VC routing baseline')
        self.kind = kind

    def act(self, env):
        legal = np.flatnonzero(env.mask())
        if self.kind == 'lowest_carbon':
            return int(min(legal, key=lambda a: (env.factors[a], a)))
        if self.kind == 'round_robin':
            return int(legal[env.steps % len(legal)])
        return int(min(legal, key=lambda a: (max(end for _, _, end in env.preview(a)), a)))


def rollout(env, policy):
    while True:
        _, _, done, truncated, _ = env.step(policy.act(env))
        if truncated:
            raise ValueError('episode execution tail crossed its allowed carbon/month boundary')
        if done:
            return env.metrics()


def pareto(rows):
    """Paper objectives: minimize cohort CE, maximize mean JL/JT QoS."""
    return [r for r in rows if not any(
        o['cohort_emissions_kg_provisional'] <= r['cohort_emissions_kg_provisional']
        and o['paper_mean_qos'] >= r['paper_mean_qos']
        and (o['cohort_emissions_kg_provisional'] < r['cohort_emissions_kg_provisional']
             or o['paper_mean_qos'] > r['paper_mean_qos']) for o in rows)]


def weight_grid(resolution=.1):
    denom = round(1/resolution)
    if denom < 1 or not np.isclose(denom*resolution, 1):
        raise ValueError('ensemble resolution must divide one')
    return [(a/denom, b/denom, (denom-a-b)/denom)
            for a in range(denom+1) for b in range(denom-a+1)]


def build_report(folder):
    folder = Path(folder)
    rows = json.loads((folder/'june_results.json').read_text())
    baselines = [r for r in rows if r['policy'] in ('earliest_finish','historical_log')]
    lines = ['# Virtual-cluster routing: May training / June evaluation', '',
             'Power/emissions are provisional, not verified physical emissions. Synthetic VC factors are included.',
             'The ensemble weight grid, topology, preprocessing and training settings were frozen using May only.',
             'June frontiers are descriptive evaluations of that frozen grid, not June-selected deployment policies.', '',
             '| Day | Seed | Baseline | Cohort kg | QoS | QoS-matched reducing ensemble points |',
             '|---|---:|---|---:|---:|---:|']
    improved = 0
    for baseline in baselines:
        matching = [r for r in rows if r['window'] == baseline['window'] and r['seed'] == baseline['seed']
                    and r['policy'] == 'ensemble' and r['paper_mean_qos'] >= baseline['paper_mean_qos']
                    and r['cohort_emissions_kg_provisional'] < baseline['cohort_emissions_kg_provisional']]
        improved += bool(matching)
        lines.append(f"| {baseline['window']} | {baseline['seed']} | {baseline['policy']} | {baseline['cohort_emissions_kg_provisional']:.6f} | "
                     f"{baseline['paper_mean_qos']:.6f} | {len(matching)} |")
    lines += ['', f'{improved}/{len(baselines)} paired day/seed/baseline comparisons have a QoS-matched reducing ensemble point.',
              'All cohort jobs and execution tails must pass resource/accounting verification. Warm energy is reported separately.',
              'See june_results.json for each agent, every frozen ensemble weight, service tails, and power/GPU-proxy cohorts.']
    if improved < len(baselines):
        lines += ['', '## Benchmark not established in all cases', '',
                  'Do not attribute this to forecasting: the strict Eq. 3 observation has no CI forecast. Do not claim insufficient',
                  'training, power error or capacity fragmentation as a demonstrated cause without additional evidence.',
                  'A bounded next study should compare fixed-factor=1 vs synthetic factors, requested-GPU-only vs proxy cohorts,',
                  'known length vs estimated length, and strict paper state vs a causal CI/queue-state extension.',
                  'Any June-motivated tuning makes June development data. Use May for retraining and a new untouched test set.']
    (folder/'benchmark_report.md').write_text('\n'.join(lines)+'\n')
    return lines
