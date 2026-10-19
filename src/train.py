"""May-only, daily-case co-training for paper virtual-cluster routing."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from .data import prepare, timestamp, profile_cost
from .model import D3QN, D3QNConfig, InferenceAgent
from .environment import SchedulingEnv, PROTOCOL, virtual_topology, gpu_demand
from .evaluate import Ensemble, Heuristic, combined_q, rollout, weight_grid, pareto, build_report

ROOT = Path(__file__).resolve().parents[1]
PREFERENCES = ((1.8, .2), (1., 1.), (.2, 1.8))


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'cannot serialize {type(value).__name__}')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_default)+'\n')
    temporary.replace(path)


@contextmanager
def worker_lock(run_dir):
    with (run_dir/'worker.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('worker already running; duplicate refused') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def make_topology(bundle, config):
    may = [j for j in bundle['jobs'] if timestamp('2021-05-01') <= j.request.submit < timestamp('2021-06-01')]
    topology = virtual_topology(bundle['capacity'], max(j.request.nodes for j in may),
                                config['virtual_clusters'], config['topology_seed'], config['gpus_per_node'])
    topology['node_labels'] = bundle['node_labels']
    return topology


def case_jobs(bundle, day):
    start = timestamp(day)
    jobs = [j for j in bundle['jobs'] if start <= j.request.submit < start+86400]
    warm = [j for j in bundle['jobs'] if j.request.submit < start
            and j.outcome.original_start < start < j.outcome.original_end]
    return jobs, warm


def month_boundary(day):
    import pandas as pd
    return (pd.Timestamp(day, tz='UTC')+pd.offsets.MonthBegin(1)).timestamp()


def make_env(bundle, day, topology, weights=(1., 1.)):
    start = timestamp(day)
    jobs, warm = case_jobs(bundle, day)
    return SchedulingEnv(jobs, bundle['carbon'], bundle['capacity'], start, start+86400,
                         min(month_boundary(day), bundle['carbon'].end), topology=topology,
                         weights=weights, warm_jobs=warm,
                         warm_bindings={j.request.job_id: bundle['allocations'][j.request.job_id] for j in warm})


def eligible_days(bundle, days, topology):
    """Conservative policy-independent tail bound; never drop individual jobs.

    For any VC: list scheduling finishes by last arrival/warm release + total
    GPU-work / minimum VC capacity + longest branch. This overbounds every
    routing action sequence, not only a favorable heuristic's schedule.
    """
    eligible, excluded = [], []
    for day in days:
        jobs, warm = case_jobs(bundle, day)
        try:
            if not jobs:
                raise ValueError('no arrival cohort')
            deadline = min(month_boundary(day), bundle['carbon'].end)
            if any(j.outcome.original_end > deadline for j in jobs+warm):
                raise ValueError('historical outcome/profile extends beyond the month boundary')
            demand = [gpu_demand(j, topology['gpus_per_node'])[0] for j in jobs]
            minimum = min(topology['node_counts'])*topology['gpus_per_node']
            bound = max(timestamp(day)+86400, max((j.outcome.original_end for j in warm), default=timestamp(day)))
            bound += sum(d*j.outcome.runtime for d, j in zip(demand, jobs))/minimum+max(j.outcome.runtime for j in jobs)
            if bound > deadline:
                raise ValueError('conservative complete-tail bound exceeds month/carbon coverage')
            make_env(bundle, day, topology)  # validates requests, warm nodes and carbon coverage
            eligible.append(day)
        except ValueError as exc:
            excluded.append(dict(day=day, reason=str(exc), cohort_jobs=len(jobs)))
    if not eligible:
        raise ValueError(f'no eligible daily cases: {excluded}')
    return eligible, excluded


def historical_log(bundle, day, topology):
    """Same submitted cohort, original start/end, same synthetic node factors."""
    env = make_env(bundle, day, topology)
    labels = {label: i for i, label in enumerate(topology['node_labels'])}
    boundaries = np.cumsum(topology['node_counts'])
    emissions, energy, qos = [], [], []
    for job in env.jobs:
        nodes = bundle['allocations'][job.request.job_id]
        if not set(nodes).issubset(labels):
            raise ValueError('historical nodes absent from frozen May topology')
        factor = np.mean(env.factors[np.searchsorted(boundaries, [labels[n] for n in nodes], side='right')])
        ee, cc = profile_cost(job.outcome, env.carbon, job.outcome.original_start)
        emissions.append(cc*factor)
        energy.append(ee)
        qos.append(job.outcome.runtime/(job.outcome.original_end-job.request.submit))
    return dict(policy='historical_log', window=day, jobs=len(env.jobs), completed=len(env.jobs), unfinished=0,
                energy_kwh=sum(energy)+env.warm_energy, cohort_emissions_kg_provisional=sum(emissions),
                warm_emissions_kg_provisional=env.warm_kg, emissions_kg_provisional=sum(emissions)+env.warm_kg,
                paper_mean_qos=float(np.mean(qos)),
                note='Retrospective node-log comparison; original GPU IDs/constraints unavailable; synthetic VC mapping applied.')


def baseline_suite(bundle, days, topology, output):
    if output.exists():
        rows=json.loads(output.read_text())
        expected={(day,policy) for day in days for policy in ('earliest_finish','lowest_carbon','round_robin','historical_log')}
        if (len(rows)!=len(expected) or {(r['window'],r['policy']) for r in rows}!=expected
                or any(r['unfinished'] or r['completed']!=r['jobs'] for r in rows)):
            raise ValueError('incomplete cached baseline accounting')
        return rows
    rows = []
    for day in days:
        for kind in ('earliest_finish', 'lowest_carbon', 'round_robin'):
            metrics = rollout(make_env(bundle, day, topology), Heuristic(kind))
            rows.append(dict(policy=kind, window=day, **metrics))
        rows.append(historical_log(bundle, day, topology))
    write_json(output, rows)
    return rows


def profile_cpu(bundle, day, topology, output):
    env = make_env(bundle, day, topology)
    transitions = []
    for _ in range(min(128, len(env.jobs))):
        state = env.observation()
        action = Heuristic('earliest_finish').act(env)
        following, reward, done, truncated, info = env.step(action)
        if truncated:
            raise ValueError('CPU profile workload lacks tail coverage')
        transitions.append((state, action, reward, following, done, info['action_mask']))
        if done:
            break
    rows = []
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        for batch in (64, 128):
            agent = D3QN(len(transitions[0][0]), len(topology['node_counts']),
                         D3QNConfig(batch_size=batch, learning_starts=batch, replay_capacity=1024))
            for i in range(max(batch, len(transitions))):
                agent.remember(*transitions[i % len(transitions)])
            for _ in range(5):
                agent.learn()
            clock = time.perf_counter()
            for _ in range(30):
                agent.learn()
            rows.append(dict(threads=threads, batch=batch, update_ms=(time.perf_counter()-clock)*1000/30))
    selected = min(rows, key=lambda r: r['update_ms'])
    write_json(output, dict(results=rows, selected=selected))
    return selected


def save_ensemble(path, agents, context):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(protocol=PROTOCOL, agents=[a.checkpoint_payload() for a in agents], context=context), temporary)
    temporary.replace(path)


def load_ensemble(path, inference=False):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('protocol') != PROTOCOL:
        raise ValueError('legacy admission checkpoint is incompatible with VC routing; start a distinct run')
    agents = [InferenceAgent(p) if inference else D3QN.from_payload(p)[0] for p in payload['agents']]
    return agents, payload['context']


def export_ensemble(checkpoint, output):
    """Small inference artifact; omit replay, optimizer and environment state."""
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if payload.get('protocol')!=PROTOCOL:
        raise ValueError('not a virtual-cluster ensemble checkpoint')
    compact=dict(protocol=PROTOCOL,topology=payload['context']['topology'],
                 agents=[{k:a[k] for k in ('config','states','actions','online')} for a in payload['agents']])
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp')
    torch.save(compact,temporary);temporary.replace(output)
    return compact


def train_ensemble(bundle, run_dir, config, phase, seed, topology, days, validation_days=()):
    """Algorithm 1: one action context, three learners, separate replay/weights."""
    torch.set_num_threads(config['cpu_threads'])
    rng = np.random.default_rng(seed)
    day = days[0]
    env = make_env(bundle, day, topology)
    kwargs = {k: config[k] for k in D3QNConfig.__dataclass_fields__ if k in config}
    kwargs.pop('seed', None)
    agents = [D3QN(len(env.observation()), len(topology['node_counts']), D3QNConfig(**kwargs, seed=seed*10+i))
              for i in range(3)]
    checkpoint = ROOT/f'models/checkpoints/{run_dir.name}/{phase}_seed{seed}.pt'
    best_path = checkpoint.with_name(checkpoint.stem+'_best.pt')
    iteration = 0
    best = -float('inf')
    history = []
    if checkpoint.exists():
        agents, context = load_ensemble(checkpoint)
        if context['config'] != config or context['files'] != bundle['manifest']['files']:
            raise ValueError('checkpoint config/input fingerprints differ')
        iteration, day, best, history = context['iteration'], context['day'], context['best'], context['history']
        rng.bit_generator.state = context['window_rng']
        env = make_env(bundle, day, topology)
        env.load_state_dict(context['environment'])
    clock = time.perf_counter()
    initial_iteration = iteration
    def budget_remaining():
        return (iteration < config['steps_per_agent'] if 'steps_per_agent' in config
                else agents[0].episodes < config['episodes_per_phase'])

    while budget_remaining():
        state, mask = env.observation(), env.mask()
        if rng.random() < agents[0].epsilon:
            action = int(rng.choice(np.flatnonzero(mask)))
        else:
            action = int(combined_q(agents, config['training_ensemble_weights'], state, mask).argmax())
        following, _, done, truncated, info = env.step(action)
        if truncated:
            raise ValueError('training tail crossed May boundary; no partial result accepted')
        components = np.asarray(info['reward_components'])
        for agent, preference in zip(agents, config['preferences']):
            agent.steps += 1
            agent.remember(state, action, float(np.prod(components**preference)), following, done,
                           info['action_mask'], minutes=1.)
        iteration += 1
        if iteration % config['gradient_every'] == 0:
            for agent in agents:
                agent.learn()
        if done:
            history.append(dict(iteration=iteration, window=day, **env.metrics()))
            for agent in agents:
                agent.end_episode()
            day = str(rng.choice(days))
            env = make_env(bundle, day, topology)
        if validation_days and iteration % config['validation_every'] == 0:
            metrics = [dict(window=d, **rollout(make_env(bundle, d, topology),
                        Ensemble(agents, config['training_ensemble_weights']))) for d in validation_days]
            score = float(np.mean([m['paper_multiplicative_mean'] for m in metrics]))
            with (run_dir/'validation.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(iteration=iteration, phase=phase, seed=seed, score=score, rows=metrics), default=json_default)+'\n')
            if score > best:
                best = score
                save_ensemble(best_path, agents, dict(iteration=iteration, validation=metrics, topology=topology))
        finished=not budget_remaining()
        if iteration % 1000 == 0 or finished:
            status = dict(protocol=PROTOCOL, status='training', phase=phase, seed=seed, iteration=iteration,
                          target=config.get('steps_per_agent',config.get('episodes_per_phase')),
                          target_unit='decisions' if 'steps_per_agent' in config else 'complete_daily_cases',
                          episodes=agents[0].episodes, epsilon=agents[0].epsilon,
                          diagnostics=[a.last_diagnostics for a in agents],
                          steps_per_second=(iteration-initial_iteration)/max(time.perf_counter()-clock, 1e-6),
                          last_job={k: v for k, v in info.items() if k != 'action_mask'}, pid=os.getpid())
            write_json(run_dir/'status.json', status)
            with (run_dir/'progress.jsonl').open('a') as handle:
                handle.write(json.dumps(status, default=json_default)+'\n')
            print('TRAIN', phase, seed, iteration, status['diagnostics'], flush=True)
        if iteration % config['checkpoint_every'] == 0 or finished:
            save_ensemble(checkpoint, agents, dict(iteration=iteration, day=day, best=best, history=history,
                          config=config, files=bundle['manifest']['files'], topology=topology,
                          environment=env.state_dict(), window_rng=rng.bit_generator.state))
    write_json(run_dir/f'{phase}_seed{seed}_episodes.json', history)
    return best_path if phase == 'selection' and best_path.exists() else checkpoint


def evaluate_agents(bundle, agents, days, topology, combinations, seed):
    rows = []
    for day in days:
        for index, agent in enumerate(agents):
            metrics = rollout(make_env(bundle, day, topology), Ensemble([agent], [1.]))
            rows.append(dict(seed=seed, window=day, policy=f'agent{index}', **metrics))
        for weights in combinations:
            metrics = rollout(make_env(bundle, day, topology), Ensemble(agents, weights))
            rows.append(dict(seed=seed, window=day, policy='ensemble', ensemble_weights=weights, **metrics))
    return rows


def source_fingerprints():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'src').glob('*.py'))}


def validate_config(config):
    budgets=[k for k in ('steps_per_agent','episodes_per_phase') if k in config]
    if len(budgets)!=1:
        raise ValueError('choose exactly one budget: daily episodes or individual decisions')
    if not config['seeds'] or len(set(config['seeds']))!=len(config['seeds']) or any(type(s)!=int or s<0 for s in config['seeds']):
        raise ValueError('distinct nonnegative training seeds required')
    for key in (*budgets,'validation_every','checkpoint_every','gradient_every','virtual_clusters','gpus_per_node'):
        if not isinstance(config[key],int) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    preferences=np.asarray(config['preferences'],float)
    weights=np.asarray(config['training_ensemble_weights'],float)
    if preferences.shape!=(3,2) or not np.isfinite(preferences).all() or (preferences<0).any():
        raise ValueError('three finite nonnegative objective preferences required')
    if weights.shape!=(3,) or not np.isfinite(weights).all() or (weights<0).any() or weights.sum()<=0:
        raise ValueError('invalid training ensemble weights')
    weight_grid(config['ensemble_resolution'])
    kwargs={k:config[k] for k in D3QNConfig.__dataclass_fields__ if k in config}
    D3QNConfig(**kwargs)


def run(args, run_dir):
    config = json.loads((ROOT/'config.json').read_text())
    if config.get('protocol') != PROTOCOL:
        raise ValueError('config is not the VC routing protocol')
    if args.resume:
        if args.steps is not None or args.smoke or args.prepare_only:
            raise ValueError('resume preserves frozen settings')
        config = json.loads((run_dir/'configuration.json').read_text())
        if config.get('protocol') != PROTOCOL:
            raise ValueError('old admission experiment cannot resume as VC routing')
        if json.loads((run_dir/'source_fingerprints.json').read_text()) != source_fingerprints():
            raise ValueError('source changed since checkpoint; create a new run rather than silently changing protocol')
    else:
        if (run_dir/'configuration.json').exists():
            raise ValueError('run already exists; use --resume or a new run ID')
        if args.steps is not None:
            config['steps_per_agent'] = args.steps
            config.pop('episodes_per_phase',None)
        if args.smoke:
            config.update(steps_per_agent=2000, validation_every=2000, checkpoint_every=2000)
            config.pop('episodes_per_phase',None)
    validate_config(config)
    bundle = prepare(ROOT)
    if args.prepare_only:
        write_json(run_dir/'data_contract.json', bundle['manifest'])
        return
    topology = make_topology(bundle, config)
    selection, selection_excluded = eligible_days(bundle, [f'2021-05-{d:02}' for d in range(1, 22)], topology)
    validation, validation_excluded = eligible_days(bundle, [f'2021-05-{d:02}' for d in range(22, 27)], topology)
    write_json(run_dir/'eligible_selection.json', dict(fit=selection, validation=validation,
               excluded=selection_excluded+validation_excluded, topology=topology))
    if not args.resume:
        profile = profile_cpu(bundle, selection[0], topology, run_dir/'cpu_profile.json')
        config.update(cpu_threads=profile['threads'], batch_size=profile['batch'])
        write_json(run_dir/'configuration.json', config)
        write_json(run_dir/'source_fingerprints.json', source_fingerprints())
        write_json(run_dir/'data_contract.json', bundle['manifest'])
    baseline_suite(bundle, validation, topology, run_dir/'may_validation_baselines.json')
    selected = train_ensemble(bundle, run_dir, config, 'selection', 0, topology, selection, validation)
    if args.smoke:
        write_json(run_dir/'status.json', dict(status='smoke_complete', checkpoint=str(selected)))
        return
    agents, _ = load_ensemble(selected, inference=True)
    combinations = weight_grid(config['ensemble_resolution'])
    validation_rows = evaluate_agents(bundle, agents, validation, topology, combinations, 0)
    write_json(run_dir/'may_validation_frontier.json', validation_rows)
    # Freeze ALL choices before June evaluation, including the evaluated grid.
    frozen = dict(protocol=PROTOCOL, config=config, topology=topology, ensemble_combinations=combinations,
                  files=bundle['manifest']['files'], selection_checkpoint=str(selected),
                  validation_frontier={day: pareto([r for r in validation_rows if r['window'] == day]) for day in validation})
    freeze_path = run_dir/'frozen_selection.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != json.loads(json.dumps(frozen, default=json_default)):
        raise ValueError('May selection differs from frozen selection')
    write_json(freeze_path, frozen)
    del bundle, agents
    final = prepare(ROOT, final=True)
    if final['manifest']['files'] != frozen['files']:
        raise ValueError('inputs changed after May selection')
    days, excluded = eligible_days(final, [f'2021-05-{d:02}' for d in range(1, 32)], topology)
    june, june_excluded = eligible_days(final, ['2021-06-02', '2021-06-09', '2021-06-16', '2021-06-23'], topology)
    write_json(run_dir/'eligible_final.json', dict(fit=days, excluded=excluded, june=june, june_excluded=june_excluded))
    baseline_rows = baseline_suite(final, june, topology, run_dir/'june_baselines.json')
    # Evaluation rows commit atomically per seed. Never rerun already evaluated
    # June seeds on resume; a source/config/input change is refused above.
    all_rows = []
    for seed in config['seeds']:
        checkpoint = train_ensemble(final, run_dir, config, 'final', seed, topology, days)
        export_ensemble(checkpoint,ROOT/f'models/trained/{run_dir.name}/final_seed{seed}.pt')
        output = run_dir/f'june_seed{seed}.json'
        if output.exists():
            seed_rows = json.loads(output.read_text())
            expected = len(june)*(len(combinations)+3)
            if len(seed_rows) != expected or any(r['unfinished'] or r['completed'] != r['jobs'] for r in seed_rows):
                raise ValueError('incomplete cached June evaluation')
        else:
            agents, _ = load_ensemble(checkpoint, inference=True)
            seed_rows = evaluate_agents(final, agents, june, topology, combinations, seed)
            write_json(output, seed_rows)
        all_rows += seed_rows+[dict(seed=seed, **r) for r in baseline_rows]
    write_json(run_dir/'june_results.json', all_rows)
    build_report(run_dir)
    write_json(run_dir/'status.json', dict(status='complete', protocol=PROTOCOL, pid=os.getpid()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', default='may-vc-v1')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.steps is not None and args.steps<1:
        parser.error('--steps must be positive')
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in ('.', '..'):
        parser.error('run ID must be a single folder name')
    run_dir = ROOT/'results'/args.run_id
    existing=run_dir/'configuration.json'
    if existing.exists():
        if not args.resume:
            parser.error('run already exists; use --resume or a new run ID')
        if json.loads(existing.read_text()).get('protocol')!=PROTOCOL:
            parser.error('cannot resume an admission experiment as virtual-cluster routing')
    elif args.resume:
        parser.error('no VC run configuration exists to resume')
    run_dir.mkdir(parents=True, exist_ok=True)
    # Acquire outside the failure handler: a duplicate must not overwrite the
    # live worker's status with a false failure.
    with worker_lock(run_dir):
        try:
            run(args, run_dir)
        except Exception as exc:
            write_json(run_dir/'status.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), pid=os.getpid()))
            raise


if __name__ == '__main__':
    main()
