"""Bounded synthetic diagnostic, not a May training experiment."""
import numpy as np
import pytest
from src.data import Carbon, Request, Outcome, Job
from src.environment import SchedulingEnv
from src.model import D3QN, D3QNConfig


@pytest.mark.parametrize('seed',[0,1,2])
def test_both_objectives_learn_different_controlled_routes(seed):
    start=86400.
    times=np.arange(0,3*86400,300)
    values=np.full(len(times),1000.)
    values[times>=start+3600]=100.
    carbon=Carbon(times,values)
    incoming=Job(Request(1,start,1,4,1,600,60,1000),
                 Outcome(60,np.array([0.,60.]),np.array([1000.]),'trace_provisional',start,start+60,'COMPLETED'))
    warm=Job(Request(2,start-60,1,4,1,600,3660,0),
             Outcome(3660,np.array([0.,3660.]),np.array([0.]),'trace_provisional',start-60,start+3600,'COMPLETED'))
    topology=dict(node_counts=[1,1],carbon_multipliers=[1.,1.2],gpus_per_node=1)
    def environment(preference):
        return SchedulingEnv([incoming],carbon,2,start,start+86400,start+2*86400,topology=topology,
                             warm_jobs=[warm],warm_bindings={2:[55]},weights=preference)
    for preference,expected in [((1.8,.2),0),((.2,1.8),1)]:
        examples=[]
        for action in (0,1):
            env=environment(preference)
            state=env.observation()
            following,reward,done,truncated,info=env.step(action)
            assert done and not truncated
            examples.append((state,action,reward,following,done,info['action_mask']))
        assert examples[expected][2]>examples[1-expected][2]
        agent=D3QN(5,2,D3QNConfig(seed=seed,batch_size=16,learning_starts=16,replay_capacity=100,
                                 hidden=(16,16),heads=(8,)))
        for _ in range(30):
            for example in examples:agent.remember(*example)
        for _ in range(1500):assert np.isfinite(agent.learn())
        assert agent.act(examples[0][0],[True,True],False)==expected
