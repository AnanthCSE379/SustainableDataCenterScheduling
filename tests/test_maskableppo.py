"""Unit tests for Action-Conditioned MaskablePPO."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
import torch as th

from src.evaluate import rollout
from src.maskableppo import (
    ActionConditionedMaskablePolicy,
    MaskableCategorical,
    MaskablePPO,
    MaskablePPOScheduler,
    MaskableSchedulingGymEnv,
)
from tests.helpers import DAY_START, synthetic_carbon, synthetic_job, tiny_env

VC_FACTORS = (1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.16, 1.20)
VC_CAPS = (500, 500, 500, 500, 500, 500, 500, 420)
DEFER_HORIZONS = (3600.0, 10800.0, 21600.0, 43200.0, 86400.0, 129600.0, 172800.0)


class _ToyMaskedGymEnv(gym.Env):
    """Toy Gym environment where actions 1 and 3 are permanently masked out, action 2 gives +1."""

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._step = 0

    def action_masks(self) -> np.ndarray:
        return np.array([True, False, True, False], dtype=bool)

    def reset(self, *, seed=None, options=None):
        self._step = 0
        return np.zeros(6, dtype=np.float32), {}

    def step(self, action):
        act = int(action)
        if act in (1, 3):
            raise AssertionError(f"MaskablePPO sampled masked action {act}")
        self._step += 1
        rew = 1.0 if act == 2 else -0.5
        done = self._step >= 8
        return np.ones(6, dtype=np.float32) * 0.2, rew, done, False, {}


class TestMaskablePPO(unittest.TestCase):
    def test_maskable_categorical_exact_probs_entropy_and_zero_masked_grad(self):
        logits = th.tensor([[0.5, 100.0, 1.2, 50.0]], requires_grad=True)
        mask = th.tensor([[True, False, True, False]])
        dist = MaskableCategorical(logits=logits, masks=mask)

        probs = dist.probs.detach().numpy()[0]
        self.assertAlmostEqual(float(probs[1]), 0.0, places=7)
        self.assertAlmostEqual(float(probs[3]), 0.0, places=7)
        self.assertAlmostEqual(float(probs[0] + probs[2]), 1.0, places=6)

        # Analytic entropy over the 2 valid actions only
        expected_ent = -(probs[0] * np.log(probs[0]) + probs[2] * np.log(probs[2]))
        ent = dist.entropy()
        self.assertAlmostEqual(float(ent.item()), float(expected_ent), places=5)

        # Sample 256 times: never picks masked actions 1 or 3 despite huge +100/+50 logits
        samples = dist.sample((256,)).numpy()
        self.assertTrue(np.all((samples == 0) | (samples == 2)))

        # Gradient on masked logits must be exact 0
        loss = dist.log_prob(th.tensor([2])) + ent
        loss.backward()
        grad = logits.grad.numpy()[0]
        self.assertEqual(float(grad[1]), 0.0)
        self.assertEqual(float(grad[3]), 0.0)
        self.assertNotEqual(float(grad[0]), 0.0)
        self.assertNotEqual(float(grad[2]), 0.0)

    def test_action_conditioned_policy_param_count_and_shared_gradient(self):
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)
        act_space = spaces.Discrete(15)
        policy = ActionConditionedMaskablePolicy(
            obs_space,
            act_space,
            lr_schedule=lambda _: 3e-4,
            vc_factors=VC_FACTORS,
            defer_horizons=DEFER_HORIZONS,
            vc_capacities=VC_CAPS,
            hidden=(64, 64),
            heads=(64, 32),
            layer_norm=True,
        )
        # Matches exact compact parameter count of 1 ActionConditionedDuelingNetwork agent (8,514)
        n_params = sum(p.numel() for p in policy.parameters())
        self.assertEqual(n_params, 8514)

        x = th.zeros(1, 19)
        x[0, 1] = 4.0
        x[0, 2] = 0.25
        x[0, 3:11] = 0.5
        x[0, 11] = 350.0
        x[0, 12:19] = th.tensor([-0.02, -0.05, -0.10, -0.25, -0.15, -0.30, -0.35])
        mask = np.ones((1, 15), dtype=bool)
        mask[0, 8:10] = False  # mask out 1h and 3h

        # Deterministic prediction respects mask even if we bias masked logits
        act_np, _ = policy.predict(x[0].numpy(), deterministic=True, action_masks=mask[0])
        self.assertNotIn(int(act_np), (8, 9))

        # Policy gradient step on action 11 (DEFER 12h) shifts logits of all valid actions
        probs_before = policy.get_distribution(x, action_masks=mask).distribution.probs.detach().clone()
        values, log_prob, entropy = policy.evaluate_actions(x, th.tensor([11]), action_masks=mask)
        loss = -(-1.0 * log_prob).mean() + 0.5 * (values.flatten() - 1.0).pow(2).mean() - 0.01 * entropy.mean()
        policy.optimizer.zero_grad()
        loss.backward()
        policy.optimizer.step()
        probs_after = policy.get_distribution(x, action_masks=mask).distribution.probs.detach()

        # Bad advantage (-1.0) on action 11 pushes action 11 probability DOWN and competing valid actions UP
        self.assertLess(float(probs_after[0, 11]), float(probs_before[0, 11]))
        self.assertAlmostEqual(float(probs_after[0, 8]), 0.0, places=7)
        self.assertAlmostEqual(float(probs_after[0, 9]), 0.0, places=7)

    def test_maskable_ppo_end_to_end_scheduling_env_and_save_load(self):
        # 1. Verify flat MlpPolicy learns on _ToyMaskedGymEnv without ever picking masked actions
        vec_toy = DummyVecEnv([_ToyMaskedGymEnv])
        ppo_flat = MaskablePPO(
            "MlpPolicy",
            vec_toy,
            n_steps=32,
            batch_size=16,
            n_epochs=4,
            learning_rate=3e-3,
            seed=0,
            device="cpu",
        )
        ppo_flat.learn(total_timesteps=128)
        act, _ = ppo_flat.predict(
            np.zeros(6, dtype=np.float32),
            deterministic=True,
            action_masks=np.array([True, False, True, False]),
        )
        self.assertEqual(int(act), 2)

        # 2. Verify ActionConditionedPolicy end-to-end on real SchedulingEnv + save/load + rollout
        def _fac():
            jobs = [
                synthetic_job(0, submit=DAY_START + 0, runtime=600.0, gpus=1),
                synthetic_job(1, submit=DAY_START + 60, runtime=14400.0, gpus=2),
                synthetic_job(2, submit=DAY_START + 120, runtime=7200.0, gpus=1),
            ]
            return tiny_env(
                jobs=jobs,
                carbon=synthetic_carbon(amplitude=80.0),
                state_mode="paper_ci_window_effective_wait",
                reward_mode="additive_energy_weighted",
                defer_horizons=(3600.0, 10800.0),
                max_total_defer=10800.0,
            )

        sample_env = _fac()
        top = sample_env.topology
        vc_caps = [int(n) * int(top["gpus_per_node"]) for n in top["node_counts"]]
        gym_env = MaskableSchedulingGymEnv(
            env_factories={"2021-06-29": _fac},
            train_days=["2021-06-29"],
            pref_lo=(1.0, 1.0),
            pref_hi=(1.8, 0.2),
            ws_threshold_gh=4.0,
            seed=0,
        )
        vec_sched = DummyVecEnv([lambda: gym_env])
        cfg = dict(
            defer_horizons=[3600.0, 10800.0],
            hidden=[32, 32],
            heads=[32, 16],
            layer_norm=True,
            learning_rate=3e-4,
        )
        ppo_ac = MaskablePPO(
            "ActionConditionedPolicy",
            vec_sched,
            n_steps=16,
            batch_size=8,
            n_epochs=2,
            learning_rate=3e-4,
            policy_kwargs=dict(
                vc_factors=tuple(float(x) for x in top["carbon_multipliers"]),
                defer_horizons=(3600.0, 10800.0),
                vc_capacities=vc_caps,
                hidden=(32, 32),
                heads=(32, 16),
                layer_norm=True,
            ),
            seed=0,
            device="cpu",
        )
        ppo_ac.learn(total_timesteps=32)

        sched = MaskablePPOScheduler(ppo_ac.policy, topology=top, config=cfg, device="cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "ppo_model.pt"
            sched.save(ckpt_path, extra={"selected_episode": 2})
            loaded = MaskablePPOScheduler.load(ckpt_path, device="cpu")

        m1 = rollout(_fac(), sched)
        m2 = rollout(_fac(), loaded)
        self.assertAlmostEqual(m1["cohort_carbon_kg"], m2["cohort_carbon_kg"], places=6)
        self.assertAlmostEqual(m1["mean_qos"], m2["mean_qos"], places=6)


if __name__ == "__main__":
    unittest.main()
