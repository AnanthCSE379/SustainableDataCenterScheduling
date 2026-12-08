"""Unit tests for Decima-style shared per-action dueling network."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.action_conditioned import (
    ActionConditionedDuelingNetwork,
    BatchedActionConditionedDuelingNetwork,
)
from src.evaluate import EDRLScheduler
from src.model import BatchedD3QNEnsemble, D3QNConfig, InferenceAgent, SharedReplayBuffer

VC_FACTORS = (1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.16, 1.20)
VC_CAPS = (500, 500, 500, 500, 500, 500, 500, 420)
DEFER_HORIZONS = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0, 129600.0, 172800.0)


class TestActionConditioned(unittest.TestCase):
    def test_batched_single_roundtrip_equivalence(self):
        torch.manual_seed(0)
        state_dim = 19
        action_dim = len(VC_FACTORS) + len(DEFER_HORIZONS)
        batched = BatchedActionConditionedDuelingNetwork(
            num_agents=3,
            state_dim=state_dim,
            action_dim=action_dim,
            vc_factors=VC_FACTORS,
            defer_horizons=DEFER_HORIZONS,
            vc_capacities=VC_CAPS,
            hidden=(64, 64),
            heads=(32, 16),
            layer_norm=True,
        )
        dicts = batched.to_single_state_dicts()
        rebuilt = BatchedActionConditionedDuelingNetwork.from_single_state_dicts(
            dicts,
            state_dim=state_dim,
            action_dim=action_dim,
            vc_factors=VC_FACTORS,
            defer_horizons=DEFER_HORIZONS,
            vc_capacities=VC_CAPS,
            hidden=(64, 64),
            heads=(32, 16),
            layer_norm=True,
        )
        x = torch.randn(4, state_dim)
        x_b = x.unsqueeze(0).expand(3, 4, state_dim)
        q_batched = batched(x_b)
        q_rebuilt = rebuilt(x_b)
        self.assertTrue(torch.allclose(q_batched, q_rebuilt, atol=1e-5))

        for i in range(3):
            single = ActionConditionedDuelingNetwork(
                state_dim=state_dim,
                action_dim=action_dim,
                vc_factors=VC_FACTORS,
                defer_horizons=DEFER_HORIZONS,
                vc_capacities=VC_CAPS,
                hidden=(64, 64),
                heads=(32, 16),
                layer_norm=True,
            )
            single.load_state_dict(dicts[i])
            q_single = single(x)
            self.assertTrue(torch.allclose(q_batched[i], q_single, atol=1e-5))

    def test_shared_scorer_updates_all_defer_horizons(self):
        torch.manual_seed(1)
        net = ActionConditionedDuelingNetwork(
            state_dim=19,
            action_dim=15,
            vc_factors=VC_FACTORS,
            defer_horizons=DEFER_HORIZONS,
            vc_capacities=VC_CAPS,
            hidden=(32, 32),
            heads=(16,),
        )
        x = torch.zeros(1, 19)
        x[0, 1] = 4.0
        x[0, 2] = 0.25
        x[0, 3:11] = 0.5
        x[0, 11] = 350.0
        x[0, 12:19] = torch.tensor([-0.02, -0.05, -0.10, -0.25, -0.15, -0.30, -0.35])

        q_before = net(x).detach().clone()
        opt = torch.optim.SGD(net.parameters(), lr=0.05)
        # Train ONLY on action 11 (DEFER 12h)
        loss = (net(x)[0, 11] - 5.0) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        q_after = net(x).detach()
        # Other defer horizons (36h=13, 48h=14) must also update via shared weights
        self.assertFalse(torch.allclose(q_before[0, 13:], q_after[0, 13:], atol=1e-6))

    def test_ensemble_learn_checkpoint_and_scheduler_roundtrip(self):
        cfg = D3QNConfig(
            batch_size=8,
            learning_starts=8,
            replay_capacity=64,
            hidden=(32, 32),
            heads=(16,),
            layer_norm=True,
            arch="action_conditioned",
            vc_factors=VC_FACTORS,
            vc_capacities=VC_CAPS,
            defer_horizons=DEFER_HORIZONS,
            seed=7,
        )
        ens = BatchedD3QNEnsemble(
            state_dim=19,
            action_dim=15,
            preferences=[(1.0, 0.0), (0.0, 1.0), (0.5, 0.5)],
            config=cfg,
            device="cpu",
        )
        buf = SharedReplayBuffer(capacity=64, state_dim=19, action_dim=15)
        rng = np.random.default_rng(7)
        for _ in range(16):
            s = rng.uniform(0.0, 1.0, size=19).astype(np.float32)
            ns = rng.uniform(0.0, 1.0, size=19).astype(np.float32)
            r = rng.uniform(0.1, 1.0, size=2).astype(np.float32)
            ens.observe_reward(r)
            buf.append(s, int(rng.integers(0, 15)), r, ns, False, np.ones(15, dtype=bool))

        losses = ens.learn(buf)
        self.assertIsNotNone(losses)
        self.assertEqual(len(losses), 3)
        self.assertTrue(all(np.isfinite(losses)))

        ckpt = ens.checkpoint_payload()
        ens2 = BatchedD3QNEnsemble.from_checkpoint(ckpt, device="cpu")
        s_test = rng.uniform(0.0, 1.0, size=19).astype(np.float32)
        mask = np.ones(15, dtype=bool)
        a1 = ens.select_action(s_test, [1.0, 0.0, 0.0], mask)
        a2 = ens2.select_action(s_test, [1.0, 0.0, 0.0], mask)
        self.assertEqual(a1, a2)

        inf_agents = [InferenceAgent(p, device="cpu") for p in ens2.inference_payloads()]
        top = dict(
            node_counts=[125, 125, 125, 125, 125, 125, 125, 105],
            carbon_multipliers=list(VC_FACTORS),
            gpus_per_node=4,
        )
        sched = EDRLScheduler(inf_agents, topology=top, device="cpu")
        self.assertIsNotNone(sched._batched_net)
        x_t = torch.from_numpy(s_test).view(1, 1, 19).expand(3, 1, 19)
        q_bat = sched._batched_net(x_t)[:, 0, :].numpy()
        q_ind = np.stack([a.q_values(s_test) for a in inf_agents], axis=0)
        self.assertTrue(np.allclose(q_bat, q_ind, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
