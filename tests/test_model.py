"""Unit tests for paper D3QN base agent, Polyak soft update, and Q-stats."""

from __future__ import annotations

from copy import deepcopy
import unittest
import numpy as np
import torch
from torch import nn

from src.model import (
    BatchedDuelingNetwork,
    D3QN,
    D3QNConfig,
    DuelingNetwork,
    InferenceAgent,
    SharedReplayBuffer,
    double_target,
    resolve_device,
)


class _FixedNet(nn.Module):
    def __init__(self, vals):
        super().__init__()
        self.register_buffer("vals", torch.tensor(vals, dtype=torch.float32))

    def forward(self, x):
        return self.vals.expand(len(x), -1)


class TestPaperD3QN(unittest.TestCase):
    def test_paper_network_architecture_dimensions(self):
        # Section IV-A: 3x128 trunk + 64-32 value/advantage heads, 11-dim Eq.3 input, 8 VCs
        net = DuelingNetwork(state_dim=11, action_dim=8)
        trunk_widths = [m.out_features for m in net.trunk if isinstance(m, nn.Linear)]
        val_widths = [m.out_features for m in net.value if isinstance(m, nn.Linear)]
        adv_widths = [m.out_features for m in net.advantage if isinstance(m, nn.Linear)]
        self.assertEqual(trunk_widths, [128, 128, 128])
        self.assertEqual(val_widths, [64, 32, 1])
        self.assertEqual(adv_widths, [64, 32, 8])
        self.assertEqual(net(torch.zeros(4, 11)).shape, (4, 8))

    def test_eq12_dueling_aggregation_identity(self):
        net = DuelingNetwork(2, 3, hidden=(4,), heads=())
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.value[0].bias.fill_(2.0)
            net.advantage[0].bias.copy_(torch.tensor([1.0, 3.0, 5.0]))
        out = net(torch.zeros(2, 2))
        expected = torch.tensor([[0.0, 2.0, 4.0], [0.0, 2.0, 4.0]])
        self.assertTrue(torch.allclose(out, expected))

    def test_eq11_double_dqn_masked_target(self):
        res = double_target(
            _FixedNet([10.0, 1.0]),
            _FixedNet([3.0, 7.0]),
            torch.zeros(3, 2),
            torch.tensor([[True, True], [False, True], [False, False]]),
            torch.tensor([2.0, 2.0, 2.0]),
            torch.tensor([False, False, True]),
            gamma=0.5,
        )
        # Row 0: online picks 0 -> target[0]=3 -> 2 + 0.5*3 = 3.5
        # Row 1: action 0 masked, online picks 1 -> target[1]=7 -> 2 + 0.5*7 = 5.5
        # Row 2: terminal -> 2.0
        self.assertTrue(torch.allclose(res, torch.tensor([3.5, 5.5, 2.0])))

    def test_polyak_soft_target_update_direction_is_correct(self):
        # tau=0.01 should give 0.99*old_target + 0.01*online (not inverted)
        cfg = D3QNConfig(
            tau=0.01,
            batch_size=4,
            learning_starts=4,
            replay_capacity=16,
            hidden=(8,),
            heads=(4,),
            seed=0,
        )
        agent = D3QN(2, 2, preference=(1.0, 1.0), config=cfg)
        buf = SharedReplayBuffer(16, 2, 2)
        for _ in range(8):
            vr = np.array([0.3, 1.8], dtype=np.float32)
            agent.observe_reward(vr)
            buf.append(np.zeros(2, np.float32), 0, vr, np.zeros(2, np.float32), True, np.array([False, False]))
        with torch.no_grad():
            for p in agent.target.parameters():
                p.fill_(10.0)
        loss = agent.learn(buf)
        self.assertIsNotNone(loss)
        for tgt_p, src_p in zip(agent.target.parameters(), agent.model.parameters()):
            expected = 0.99 * 10.0 + 0.01 * src_p
            self.assertTrue(torch.allclose(tgt_p, expected, atol=1e-5))

    def test_epsilon_decay_schedule(self):
        agent = D3QN(2, 2, config=D3QNConfig(batch_size=4, learning_starts=4, replay_capacity=16))
        self.assertAlmostEqual(agent.epsilon, 0.4)
        agent.end_episode()
        self.assertAlmostEqual(agent.epsilon, 0.4 * 0.995)
        for _ in range(500):
            agent.end_episode()
        self.assertAlmostEqual(agent.epsilon, 0.1)

    def test_cosine_lr_schedule_and_checkpoint_resume(self):
        from src.model import BatchedD3QNEnsemble

        cfg = D3QNConfig(
            batch_size=8,
            learning_starts=8,
            replay_capacity=32,
            hidden=(16,),
            heads=(8,),
            learning_rate=1e-4,
            lr_schedule="cosine",
            lr_min=1e-5,
            lr_total_episodes=1000,
            epsilon_start=0.4,
            epsilon_min=0.02,
            epsilon_decay=0.996,
            seed=2,
        )
        ens = BatchedD3QNEnsemble(4, 3, preferences=[(1.8, 0.2), (1.0, 1.0), (0.2, 1.8)], config=cfg)
        self.assertAlmostEqual(ens.current_lr, 1e-4, places=10)
        self.assertAlmostEqual(ens.optimizer.param_groups[0]["lr"], 1e-4, places=10)

        for _ in range(500):
            ens.end_episode()
        self.assertAlmostEqual(ens.current_lr, 5.5e-5, places=10)
        self.assertAlmostEqual(ens.optimizer.param_groups[0]["lr"], 5.5e-5, places=10)
        self.assertAlmostEqual(ens.epsilon, max(0.02, 0.4 * (0.996 ** 500)), places=10)

        # Checkpoint round-trip at episode 500 preserves exact LR and next-step loss
        buf = SharedReplayBuffer(32, 4, 3)
        for i in range(16):
            vr = np.array([0.2 + 0.01 * i, 1.3], dtype=np.float32)
            ens.observe_reward(vr)
            buf.append(
                np.ones(4, np.float32) * (i + 1),
                i % 3,
                vr,
                np.ones(4, np.float32) * (i + 2),
                i == 15,
                np.array([True, True, True]),
            )
        ens.learn(buf)
        restored = BatchedD3QNEnsemble.from_checkpoint(deepcopy(ens.checkpoint_payload()))
        self.assertAlmostEqual(restored.current_lr, 5.5e-5, places=10)
        self.assertAlmostEqual(restored.optimizer.param_groups[0]["lr"], 5.5e-5, places=10)

        buf2 = SharedReplayBuffer(32, 4, 3)
        buf2.load_state_dict(deepcopy(buf.state_dict()))
        l1 = ens.learn(buf)
        l2 = restored.learn(buf2)
        for a_v, b_v in zip(l1, l2):
            self.assertAlmostEqual(a_v, b_v, places=10)

        # At and beyond total episodes, LR clamps smoothly at lr_min (never bounces back up)
        for _ in range(600):
            ens.end_episode()
        self.assertAlmostEqual(ens.current_lr, 1e-5, places=10)
        self.assertAlmostEqual(ens.optimizer.param_groups[0]["lr"], 1e-5, places=10)
        self.assertAlmostEqual(ens.epsilon, 0.02, places=10)

        # Backward compatibility: legacy checkpoint without lr_schedule fields loads cleanly
        legacy_payload = deepcopy(ens.checkpoint_payload())
        for k in ("lr_schedule", "lr_min", "lr_total_episodes"):
            legacy_payload["config"].pop(k, None)
        legacy_restored = BatchedD3QNEnsemble.from_checkpoint(legacy_payload)
        self.assertEqual(legacy_restored.config.lr_schedule, "constant")
        self.assertAlmostEqual(legacy_restored.current_lr, 1e-4, places=10)

    def test_learns_distinct_preferences_and_updates_q_stats(self):
        # State [1,0]: action 0 has low carbon/low QoS; action 1 has high carbon/high QoS
        cfg = D3QNConfig(
            batch_size=16,
            learning_starts=16,
            replay_capacity=64,
            hidden=(16, 16),
            heads=(8,),
            learning_rate=1e-3,
            seed=0,
        )
        ce_agent = D3QN(2, 2, preference=(1.8, 0.2), config=cfg)
        qos_agent = D3QN(2, 2, preference=(0.2, 1.8), config=cfg)
        buf = SharedReplayBuffer(64, 2, 2)
        s = np.array([1.0, 0.0], dtype=np.float32)
        # Action 0: high G=0.45 (clean), low F=1.1 (low QoS)
        # Action 1: low G=0.10 (dirty), high F=2.0 (perfect QoS)
        r0 = np.array([0.45, 1.10], dtype=np.float32)
        r1 = np.array([0.10, 2.00], dtype=np.float32)
        for _ in range(32):
            for a, r in ((0, r0), (1, r1)):
                ce_agent.observe_reward(r)
                qos_agent.observe_reward(r)
                buf.append(s, a, r, np.zeros(2, np.float32), True, np.array([False, False]))
        for _ in range(300):
            ce_agent.learn(buf)
            qos_agent.learn(buf)

        # Carbon-heavy agent should prefer action 0; QoS-heavy agent should prefer action 1
        self.assertEqual(int(ce_agent.q_values(s).argmax()), 0)
        self.assertEqual(int(qos_agent.q_values(s).argmax()), 1)
        # Algorithm 1 line 16: q_stats must be populated
        self.assertGreater(ce_agent.q_stats.count, 0)
        self.assertGreater(ce_agent.q_stats.std, 0.0)

        # Inference export must match online standardized_q bit-for-bit
        inf = InferenceAgent(deepcopy(ce_agent.inference_payload()))
        self.assertTrue(np.allclose(inf.standardized_q(s), ce_agent.standardized_q(s)))

    def test_checkpoint_resume_exact_equivalence(self):
        cfg = D3QNConfig(batch_size=8, learning_starts=8, replay_capacity=32, hidden=(8,), heads=(4,), seed=1)
        a = D3QN(2, 2, preference=(1.0, 1.0), config=cfg)
        buf = SharedReplayBuffer(32, 2, 2)
        for i in range(16):
            vr = np.array([0.2 + 0.01 * i, 1.5], dtype=np.float32)
            a.observe_reward(vr)
            buf.append(np.ones(2, np.float32), i % 2, vr, np.zeros(2, np.float32), True, np.array([False, False]))
        a.learn(buf)
        b = D3QN.from_payload(deepcopy(a.checkpoint_payload()))
        buf_b = SharedReplayBuffer(32, 2, 2)
        buf_b.load_state_dict(deepcopy(buf.state_dict()))
        self.assertAlmostEqual(a.learn(buf), b.learn(buf_b), places=10)
        for p1, p2 in zip(a.model.parameters(), b.model.parameters()):
            self.assertTrue(torch.equal(p1, p2))

    def test_batched_dueling_network_matches_individual_networks_exactly(self):
        nets = [DuelingNetwork(11, 8, input_scale=(1.0,) * 11) for _ in range(3)]
        batched = BatchedDuelingNetwork.from_single_state_dicts(
            [n.state_dict() for n in nets],
            state_dim=11,
            action_dim=8,
            hidden=(128, 128, 128),
            heads=(64, 32),
            input_scale=(1.0,) * 11,
        )
        x = torch.randn(5, 11)
        x_b = x.unsqueeze(0).expand(3, 5, 11)
        with torch.no_grad():
            out_b = batched(x_b)
            for i, net in enumerate(nets):
                self.assertTrue(torch.allclose(out_b[i], net(x), atol=1e-5))
        # Round-trip export back to single state dicts matches exactly
        exported = batched.to_single_state_dicts()
        for i, net in enumerate(nets):
            for k, v in net.state_dict().items():
                self.assertTrue(torch.equal(exported[i][k], v))

    def test_resolve_device_cpu_and_auto(self):
        dev, note = resolve_device("cpu")
        self.assertEqual(dev.type, "cpu")
        self.assertIn("cpu", note)
        dev_a, _ = resolve_device("auto", batch_size=16)
        self.assertIn(dev_a.type, ("cpu", "mps", "cuda"))

    def test_batched_dueling_network_layer_norm_exact_equivalence(self):
        nets = [
            DuelingNetwork(12, 8, hidden=(32, 32), heads=(16,), input_scale=(1.0,) * 12, layer_norm=True)
            for _ in range(3)
        ]
        batched = BatchedDuelingNetwork.from_single_state_dicts(
            [n.state_dict() for n in nets],
            state_dim=12,
            action_dim=8,
            hidden=(32, 32),
            heads=(16,),
            input_scale=(1.0,) * 12,
            layer_norm=True,
        )
        x = torch.randn(7, 12)
        x_b = x.unsqueeze(0).expand(3, 7, 12)
        with torch.no_grad():
            out_b = batched(x_b)
            for i, net in enumerate(nets):
                self.assertTrue(torch.allclose(out_b[i], net(x), atol=1e-5))
        exported = batched.to_single_state_dicts()
        for i, net in enumerate(nets):
            for k, v in net.state_dict().items():
                self.assertTrue(torch.equal(exported[i][k], v))

    def test_huber_loss_and_layer_norm_ensemble_stabilization_and_checkpoint(self):
        from src.model import BatchedD3QNEnsemble
        from src.evaluate import EDRLScheduler

        cfg_huber = D3QNConfig(
            batch_size=8,
            learning_starts=8,
            replay_capacity=32,
            hidden=(16, 16),
            heads=(8,),
            loss_type="huber",
            huber_delta=1.0,
            layer_norm=True,
            tau=0.005,
            learning_rate=1e-4,
            seed=3,
        )
        ens = BatchedD3QNEnsemble(
            4, 3, preferences=[(1.8, 0.2), (1.0, 1.0), (0.2, 1.8)], config=cfg_huber
        )
        buf = SharedReplayBuffer(32, 4, 3)
        for i in range(16):
            vr = np.array([0.2 + 0.01 * i, 1.2 + 0.02 * i], dtype=np.float32)
            ens.observe_reward(vr)
            buf.append(
                np.full(4, float(i + 1), dtype=np.float32),
                i % 3,
                vr,
                np.full(4, float(i + 2), dtype=np.float32),
                i == 15,
                np.array([True, True, True]),
            )
        losses = ens.learn(buf)
        self.assertIsNotNone(losses)
        self.assertEqual(len(losses), 3)
        self.assertTrue(all(np.isfinite(x) and x >= 0.0 for x in losses))

        # Checkpoint round-trip must reproduce identical next-step losses
        restored = BatchedD3QNEnsemble.from_checkpoint(deepcopy(ens.checkpoint_payload()))
        buf2 = SharedReplayBuffer(32, 4, 3)
        buf2.load_state_dict(deepcopy(buf.state_dict()))
        l1 = ens.learn(buf)
        l2 = restored.learn(buf2)
        for a_val, b_val in zip(l1, l2):
            self.assertAlmostEqual(a_val, b_val, places=10)

        # Inference export + EDRLScheduler fused batched net must match single InferenceAgent
        payloads = ens.inference_payloads()
        inf_agents = [InferenceAgent(deepcopy(p)) for p in payloads]
        top = dict(node_counts=[1, 1, 1], carbon_multipliers=[1.0, 1.1, 1.2], gpus_per_node=4)
        sched = EDRLScheduler(inf_agents, top)
        s = np.array([0.2, 1.0, 0.05, 4.0], dtype=np.float32)
        with torch.no_grad():
            x_b = torch.from_numpy(s).view(1, 1, 4).expand(3, 1, 4)
            q_batched = sched._batched_net(x_b)[:, 0, :].numpy()
            for idx, ag in enumerate(inf_agents):
                self.assertTrue(np.allclose(q_batched[idx], ag.q_values(s), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
