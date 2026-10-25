"""D3QN equations, masks, learning, resume and compact inference exports."""

import numpy as np
import pytest
import torch
from torch import nn
from src.model import D3QN, D3QNConfig, DuelingNetwork, double_target, load_inference

torch.set_num_threads(1)


class Fixed(nn.Module):
    """Return known Q values so target calculations can be checked by hand."""

    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", torch.tensor(values, dtype=torch.float))

    def forward(self, x):
        return self.values.expand(len(x), -1)


def small(seed=0):
    return D3QN(
        2,
        2,
        D3QNConfig(
            batch_size=16,
            learning_starts=16,
            replay_capacity=100,
            hidden=(16, 16),
            heads=(8,),
            seed=seed,
        ),
    )


def test_dueling_identity():
    n = DuelingNetwork(2, 3, hidden=(4,), heads=())
    with torch.no_grad():
        for p in n.parameters():
            p.zero_()
        n.value[0].bias.fill_(2)
        n.advantage[0].bias.copy_(torch.tensor([1.0, 3.0, 5.0]))
    assert torch.equal(
        n(torch.zeros(2, 2)), torch.tensor([[0.0, 2.0, 4.0], [0.0, 2.0, 4.0]])
    )


def test_double_mask_terminal_elapsed():
    result = double_target(
        Fixed([10.0, 1.0]),
        Fixed([3.0, 7.0]),
        torch.zeros(3, 2),
        torch.tensor([[True, True], [False, True], [False, False]]),
        torch.tensor([2.0, 2.0, 2.0]),
        torch.tensor([False, False, True]),
        torch.tensor([1.0, 2.0, 1.0]),
        0.5,
    )
    assert torch.allclose(result, torch.tensor([3.5, 3.75, 2.0]))


def test_validation_and_copy():
    with pytest.raises(ValueError):
        D3QNConfig(replay_capacity=10, learning_starts=1000)
    a = small()
    with pytest.raises(ValueError):
        a.remember(np.zeros(2), 0, np.nan, np.zeros(2), False, [True, True])
    s = np.ones(2)
    a.remember(s, 0, 1, s, False, [True, True])
    s[:] = 99
    assert np.array_equal(a.memory.arrays["states"][0], [1, 1])
    assert a.act(np.zeros(2), [False, True], False) == 1
    assert all(not p.requires_grad for p in a.target.parameters())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_learning(seed):
    a = small(seed)
    for _ in range(20):
        for s, best in [(np.array([1.0, 0.0]), 0), (np.array([0.0, 1.0]), 1)]:
            for action in (0, 1):
                a.remember(
                    s, action, float(action == best), np.zeros(2), True, [False, False]
                )
    # At the production 1e-4 rate, this deliberately tiny network requires
    # more than 500 updates; convergence was measured at 2,000 across seeds.
    for _ in range(2000):
        assert np.isfinite(a.learn())
    assert a.act(np.array([1.0, 0.0]), [True, True], False) == 0
    assert a.act(np.array([0.0, 1.0]), [True, True], False) == 1


def test_resume_equivalence(tmp_path):
    a = small()
    for _ in range(30):
        a.remember(np.ones(2), 1, 2.0, np.zeros(2), True, [False, False])
    a.learn()
    path = tmp_path / "agent.pt"
    a.save(path, {"position": 3})
    b, context = D3QN.load(path)
    assert context == {"position": 3}
    # Same sampled minibatch and Adam state must yield bit-identical updates.
    la = a.learn()
    lb = b.learn()
    assert la == lb
    assert all(
        torch.equal(p, q) for p, q in zip(a.model.parameters(), b.model.parameters())
    )


def test_requested_gamma_and_episode_exploration():
    assert D3QNConfig().gamma == 0.99
    assert D3QNConfig.paper().gamma == 0.99
    a = small()
    assert a.epsilon == 0.4
    for _ in range(100):
        a.act(np.zeros(2), [True, True], explore=True)
    assert a.epsilon == 0.4  # Actions do not decay the episode-based schedule.
    a.end_episode()
    assert a.epsilon == pytest.approx(0.4 * 0.995)
    for _ in range(276):
        a.end_episode()
    assert a.episodes == 277 and a.epsilon == 0.1
    for _ in range(10):
        a.end_episode()
    assert a.epsilon == 0.1


def test_exploration_resume_equivalence(tmp_path):
    a = small()
    for _ in range(17):
        a.end_episode()
    path = tmp_path / "episode_exploration.pt"
    a.save(path)
    b, _ = D3QN.load(path)
    assert b.episodes == 17 and b.epsilon == a.epsilon
    a.end_episode()
    b.end_episode()
    assert a.epsilon == b.epsilon == pytest.approx(0.4 * 0.995**18)
    assert [a.act(np.zeros(2), [True, True]) for _ in range(20)] == [
        b.act(np.zeros(2), [True, True]) for _ in range(20)
    ]


@pytest.mark.parametrize("decay", [0.0, -1.0, 1.1, float("nan"), float("inf")])
def test_invalid_exploration_decay(decay):
    with pytest.raises(ValueError):
        D3QNConfig(epsilon_decay=decay)


def test_invalid_exploration_schedule():
    with pytest.raises(ValueError):
        D3QNConfig(epsilon_schedule="unknown")


@pytest.mark.parametrize(
    "convention,online_weight", [("paper", 0.99), ("standard", 0.01)]
)
def test_target_update_matches_explicit_convention(convention, online_weight):
    a = D3QN(
        2,
        2,
        D3QNConfig(
            batch_size=2,
            learning_starts=2,
            replay_capacity=10,
            target_update=convention,
            hidden=(4,),
            heads=(),
        ),
    )
    for _ in range(2):
        a.remember(np.zeros(2), 0, 1, np.zeros(2), True, [False, False], minutes=999)
    with torch.no_grad():
        for p in a.target.parameters():
            p.fill_(10.0)
    a.learn()
    for target, online in zip(a.target.parameters(), a.model.parameters()):
        assert torch.allclose(
            target, 10 * (1 - online_weight) + online * online_weight, atol=1e-6
        )


def test_production_architecture_dimensions():
    n = DuelingNetwork(28, 8)
    assert [
        layer.out_features for layer in n.trunk[0] if isinstance(layer, nn.Linear)
    ] == [128, 128, 128]
    assert [
        layer.out_features for layer in n.value if isinstance(layer, nn.Linear)
    ] == [64, 32, 1]
    assert [
        layer.out_features for layer in n.advantage if isinstance(layer, nn.Linear)
    ] == [64, 32, 8]
    assert n(torch.zeros(3, 28)).shape == (3, 8)


def test_input_scaling_survives_checkpoint_and_compact_export(tmp_path):
    """Static feature divisors must be identical online, in targets and in exports."""
    agent = D3QN(
        3, 2, D3QNConfig(hidden=(8,), heads=(4,), input_scale=(1.0, 10.0, 100.0))
    )
    state = np.array([0.2, 30.0, 400.0], dtype=np.float32)
    expected = agent.q_values(state)
    with torch.no_grad():
        assert np.array_equal(
            agent.target(torch.from_numpy(state)[None])[0].numpy(), expected
        )
    checkpoint = tmp_path / "scaled.pt"
    agent.save(checkpoint)
    restored, _ = D3QN.load(checkpoint)
    exported = load_inference(checkpoint, tmp_path / "exports")
    assert np.array_equal(restored.q_values(state), expected)
    assert np.array_equal(exported.q_values(state), expected)


def test_inference_export_is_identical_and_lightweight(tmp_path):
    a = D3QN(
        4,
        3,
        D3QNConfig(
            batch_size=2,
            learning_starts=2,
            replay_capacity=20,
            hidden=(8, 8),
            heads=(4,),
        ),
    )
    for i in range(5):
        a.remember(
            np.full(4, i), i % 3, float(i), np.ones(4), False, [True, True, True]
        )
    a.learn()
    path = tmp_path / "trained.pt"
    a.save(path, {"environment_position": 123})
    light = load_inference(path, tmp_path / "exports")
    rng = np.random.default_rng(8)
    for _ in range(50):
        state = rng.normal(size=4).astype(np.float32)
        assert np.array_equal(a.q_values(state), light.q_values(state))
        assert a.act(state, [False, True, True], False) == light.act(
            state, [False, True, True]
        )
    assert not hasattr(light, "memory") and not hasattr(light, "optimizer")
    exported = tmp_path / "exports/trained_inference.pt"
    assert exported.stat().st_size < path.stat().st_size
    modified = exported.stat().st_mtime_ns
    again = load_inference(path, tmp_path / "exports")
    assert exported.stat().st_mtime_ns == modified
    assert np.array_equal(light.q_values(np.ones(4)), again.q_values(np.ones(4)))
    with torch.no_grad():
        a.model.value[-1].bias.add_(1.0)
    a.save(path)
    refreshed = load_inference(path, tmp_path / "exports")
    assert np.array_equal(a.q_values(np.ones(4)), refreshed.q_values(np.ones(4)))
