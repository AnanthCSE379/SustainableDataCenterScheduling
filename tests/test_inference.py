import numpy as np
import torch
from src.model import D3QN,D3QNConfig
from src.model import load_inference


def test_inference_export_is_identical_and_lightweight(tmp_path):
    a=D3QN(4,3,D3QNConfig(batch_size=2,learning_starts=2,replay_capacity=20,hidden=(8,8),heads=(4,)))
    for i in range(5):a.remember(np.full(4,i),i%3,float(i),np.ones(4),False,[True,True,True])
    a.learn();path=tmp_path/'trained.pt';a.save(path,{'environment_position':123})
    light=load_inference(path,tmp_path/'exports')
    rng=np.random.default_rng(8)
    for _ in range(50):
        state=rng.normal(size=4).astype(np.float32)
        assert np.array_equal(a.q_values(state),light.q_values(state))
        assert a.act(state,[False,True,True],False)==light.act(state,[False,True,True])
    assert not hasattr(light,'memory') and not hasattr(light,'optimizer')
    exported=tmp_path/'exports/trained_inference.pt'
    assert exported.stat().st_size<path.stat().st_size
    modified=exported.stat().st_mtime_ns
    again=load_inference(path,tmp_path/'exports')
    assert exported.stat().st_mtime_ns==modified
    assert np.array_equal(light.q_values(np.ones(4)),again.q_values(np.ones(4)))
    with torch.no_grad():a.model.value[-1].bias.add_(1.)
    a.save(path)
    refreshed=load_inference(path,tmp_path/'exports')
    assert np.array_equal(a.q_values(np.ones(4)),refreshed.q_values(np.ones(4)))
