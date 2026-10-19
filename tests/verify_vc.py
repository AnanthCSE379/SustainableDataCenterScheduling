"""Opt-in real-May simulation evidence. NO fitting, optimizer or training loop.

Run: python -B -m tests.verify_vc is not required; use python tests/verify_vc.py
with PYTHONPATH=. from the repository root. Existing local job/power fixtures
are read-only; their cached carbon is deliberately replaced with the current CSV.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time
import numpy as np
from src.data import read_carbon, timestamp, cumulative_profile, input_fingerprints
from src.train import make_topology, make_env, eligible_days, write_json, source_fingerprints
from src.evaluate import Heuristic, rollout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days',nargs='+',default=['2021-05-01','2021-05-16','2021-05-22'])
    args=parser.parse_args()
    if any(not day.startswith('2021-05-') for day in args.days):
        parser.error('this implementation diagnostic uses May only')
    root=Path(__file__).resolve().parents[1]
    fixture=root/'results/cache/selection_vc_v3.pkl'
    if not fixture.exists():fixture=root/'results/cache/selection_v2.pkl'
    print('Read-only fixture:',fixture,flush=True)
    with fixture.open('rb') as handle:bundle=pickle.load(handle)
    current_files=input_fingerprints(root)
    current_hashes={item['path']:item['sha256'] for item in current_files}
    for item in bundle['manifest']['files']:
        if item['path'].endswith('.parquet'):
            assert current_hashes[item['path']]==item['sha256'], 'job tables changed since the read-only fixture'
    assert not bundle['manifest']['final']
    assert timestamp(bundle['manifest']['fitting_end_utc']) <= timestamp('2021-05-22')
    bundle['carbon']=read_carbon(root)
    if 'node_labels' not in bundle:
        bundle['node_labels']=sorted({node for job in bundle['jobs'] if job.outcome.original_start<timestamp('2021-06-01')
                                     for node in bundle['allocations'][job.request.job_id]})
    topology=make_topology(bundle,json.loads((root/'config.json').read_text()))
    days,excluded=eligible_days(bundle,args.days,topology)
    may_eligible,may_excluded=eligible_days(bundle,[f'2021-05-{d:02}' for d in range(1,32)],topology)
    rows=[]
    for day in days:
        for policy in ('earliest_finish','lowest_carbon','round_robin'):
            env=make_env(bundle,day,topology)
            clock=time.perf_counter()
            metrics=rollout(env,Heuristic(policy))
            # Independent integral recomputation from every recorded branch.
            expected_energy=expected_kg=0.
            for job in env.jobs:
                assignments=env.assignments[job.request.job_id]
                factor=env.factors[env.routes[job.request.job_id]]
                groups={}
                for _,_,start,_ in assignments:groups[start]=groups.get(start,0)+1
                for start,count in groups.items():
                    _,energy_curve,carbon_curve=cumulative_profile(job.outcome,bundle['carbon'],start)
                    energy,kg=energy_curve[-1],carbon_curve[-1]
                    expected_energy+=energy*count/len(assignments)
                    expected_kg+=kg*count/len(assignments)*factor
            assert np.isclose(metrics['energy_kwh']-env.warm_energy,expected_energy,rtol=1e-10,atol=1e-9)
            assert np.isclose(metrics['cohort_emissions_kg_provisional'],expected_kg,rtol=1e-10,atol=1e-9)
            assert metrics['jobs']==metrics['completed']==metrics['decision_steps']==sum(metrics['action_counts'])
            rows.append(dict(window=day,policy=policy,seconds=time.perf_counter()-clock,**metrics))
            print(day,policy,'jobs',metrics['jobs'],'QoS',metrics['paper_mean_qos'],
                  'cohort kg provisional',metrics['cohort_emissions_kg_provisional'],flush=True)
    carbon_path=root/'data/external/carbon_emissions_data_15m.csv'
    report=dict(protocol='paper-vc-v1',training_started=False,fixture=str(fixture.relative_to(root)),
                fixture_note='Existing May-only power estimates, no refitting; cached old carbon is not used.',
                carbon_sha256=hashlib.sha256(carbon_path.read_bytes()).hexdigest(),
                carbon_step_seconds=bundle['carbon'].step,topology=topology,
                sources=source_fingerprints(),inputs=current_files,
                diagnostic_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),excluded=excluded,rows=rows)
    report['all_may_eligible_days']=may_eligible
    report['all_may_excluded_days']=may_excluded
    output=root/'results/vc-implementation-verification/evidence.json'
    write_json(output,report)
    print('Evidence:',output,flush=True)


if __name__=='__main__':main()
