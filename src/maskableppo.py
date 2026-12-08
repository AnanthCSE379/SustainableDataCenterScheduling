"""MaskablePPO (SB3 architecture) with Decima-style shared per-action scoring policy."""

from __future__ import annotations

import argparse
from collections.abc import Generator
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any, ClassVar, NamedTuple, TypeVar

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.buffers import DictRolloutBuffer, RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import CategoricalDistribution
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticCnnPolicy, ActorCriticPolicy, BasePolicy, MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule, TensorDict
from stable_baselines3.common.utils import FloatSchedule, explained_variance, obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize
import torch as th
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .action_conditioned import (
    ACTION_FEATURE_DIM,
    GLOBAL_CONTEXT_DIM,
    _compute_vc_rel_cf,
    build_action_and_global_features,
)
from .data import load_dataset
from .environment import PROTOCOL, SchedulingEnv
from .evaluate import Heuristic, rollout
from .model import _build_mlp
from .rewards import scalarize
from .train import (
    MAY15_JUN10_TRAIN_DAYS,
    OPTION_B_TRAIN_DAYS,
    OPTION_B_VAL_DAYS,
    ROOT,
    make_env_factory,
    make_topology,
    worker_lock,
    write_json,
)

SelfMaskablePPO = TypeVar("SelfMaskablePPO", bound="MaskablePPO")


class MaskableCategorical(Categorical):
    """Categorical distribution with exact boolean invalid-action masking."""

    def __init__(
        self,
        probs: th.Tensor | None = None,
        logits: th.Tensor | None = None,
        validate_args: bool | None = None,
        masks: th.Tensor | np.ndarray | None = None,
    ):
        self.masks: th.Tensor | None = None
        super().__init__(probs=probs, logits=logits, validate_args=validate_args)
        self._original_logits = self.logits
        self.apply_masking(masks)

    def apply_masking(self, masks: th.Tensor | np.ndarray | None) -> None:
        if masks is not None:
            device = self.logits.device
            self.masks = th.as_tensor(masks, dtype=th.bool, device=device).reshape(self.logits.shape)
            huge_neg = th.tensor(-1e8, dtype=self._original_logits.dtype, device=device)
            logits = th.where(self.masks, self._original_logits, huge_neg)
        else:
            self.masks = None
            logits = self._original_logits
        super().__init__(logits=logits)
        self.probs = F.softmax(self.logits, dim=-1)
        if self.masks is not None:
            self.probs = th.where(self.masks, self.probs, th.zeros_like(self.probs))

    def entropy(self) -> th.Tensor:
        if self.masks is None:
            return super().entropy()
        p_log_p = self.logits * self.probs
        p_log_p = th.where(self.masks, p_log_p, th.zeros_like(p_log_p))
        return -p_log_p.sum(-1)


class MaskableCategoricalDistribution(CategoricalDistribution):
    """SB3 distribution wrapper producing MaskableCategorical for Discrete action spaces."""

    def __init__(self, action_dim: int):
        super().__init__(action_dim=action_dim)
        self.distribution: MaskableCategorical | None = None  # type: ignore[assignment]

    def proba_distribution(self, action_logits: th.Tensor) -> "MaskableCategoricalDistribution":
        self.distribution = MaskableCategorical(logits=action_logits)
        return self

    def apply_masking(self, masks: th.Tensor | np.ndarray | None) -> None:
        assert self.distribution is not None, "Must set distribution parameters before masking"
        self.distribution.apply_masking(masks)


def make_masked_proba_distribution(action_space: spaces.Space) -> MaskableCategoricalDistribution:
    if isinstance(action_space, spaces.Discrete):
        return MaskableCategoricalDistribution(int(action_space.n))
    raise NotImplementedError(f"Maskable distribution currently expects Discrete space, got {action_space}")


def get_action_masks(env: VecEnv) -> np.ndarray:
    """Fetch boolean action masks from a VecEnv via env_method('action_masks')."""
    masks = env.env_method("action_masks")
    return np.stack(masks, axis=0)


def is_masking_supported(env: VecEnv) -> bool:
    try:
        env.env_method("action_masks")
        return True
    except AttributeError:
        return False


class MaskableRolloutBufferSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    action_masks: th.Tensor


class MaskableDictRolloutBufferSamples(NamedTuple):
    observations: TensorDict
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    action_masks: th.Tensor


class MaskableRolloutBuffer(RolloutBuffer):
    """Rollout buffer storing per-step boolean action masks alongside PPO transitions."""

    action_masks: np.ndarray

    def reset(self) -> None:
        if isinstance(self.action_space, spaces.Discrete):
            mask_dims = int(self.action_space.n)
        else:
            raise NotImplementedError(f"Unsupported action space {self.action_space}")
        self.mask_dims = mask_dims
        self.action_masks = np.ones((self.buffer_size, self.n_envs, self.mask_dims), dtype=np.float32)
        super().reset()

    def add(  # type: ignore[override]
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: th.Tensor,
        log_prob: th.Tensor,
        action_masks: np.ndarray | None = None,
    ) -> None:
        if action_masks is not None:
            self.action_masks[self.pos] = action_masks.reshape((self.n_envs, self.mask_dims))
        super().add(obs, action, reward, episode_start, value, log_prob)

    def get(  # type: ignore[override]
        self, batch_size: int | None = None
    ) -> Generator[MaskableRolloutBufferSamples, None, None]:
        assert self.full
        indices = np.random.permutation(self.buffer_size * self.n_envs)
        if not self.generator_ready:
            for tensor in [
                "observations",
                "actions",
                "values",
                "log_probs",
                "advantages",
                "returns",
                "action_masks",
            ]:
                self.__dict__[tensor] = self.swap_and_flatten(self.__dict__[tensor])
            self.generator_ready = True

        if batch_size is None:
            batch_size = self.buffer_size * self.n_envs

        start_idx = 0
        while start_idx < self.buffer_size * self.n_envs:
            yield self._get_samples(indices[start_idx : start_idx + batch_size])
            start_idx += batch_size

    def _get_samples(  # type: ignore[override]
        self, batch_inds: np.ndarray, env: VecNormalize | None = None
    ) -> MaskableRolloutBufferSamples:
        data = (
            self.observations[batch_inds],
            self.actions[batch_inds],
            self.values[batch_inds].flatten(),
            self.log_probs[batch_inds].flatten(),
            self.advantages[batch_inds].flatten(),
            self.returns[batch_inds].flatten(),
            self.action_masks[batch_inds].reshape(-1, self.mask_dims),
        )
        return MaskableRolloutBufferSamples(*map(self.to_torch, data))


class MaskableDictRolloutBuffer(DictRolloutBuffer):
    """Dict-observation rollout buffer with action masks."""

    action_masks: np.ndarray

    def reset(self) -> None:
        if isinstance(self.action_space, spaces.Discrete):
            self.mask_dims = int(self.action_space.n)
        else:
            raise NotImplementedError(f"Unsupported action space {self.action_space}")
        self.action_masks = np.ones((self.buffer_size, self.n_envs, self.mask_dims), dtype=np.float32)
        super().reset()

    def add(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        episode_start: np.ndarray,
        value: th.Tensor,
        log_prob: th.Tensor,
        action_masks: np.ndarray | None = None,
    ) -> None:
        if action_masks is not None:
            self.action_masks[self.pos] = action_masks.reshape((self.n_envs, self.mask_dims))
        super().add(obs, action, reward, episode_start, value, log_prob)

    def _get_samples(  # type: ignore[override]
        self, batch_inds: np.ndarray, env: VecNormalize | None = None
    ) -> MaskableDictRolloutBufferSamples:
        base = super()._get_samples(batch_inds, env=env)
        return MaskableDictRolloutBufferSamples(
            observations=base.observations,
            actions=base.actions,
            old_values=base.old_values,
            old_log_prob=base.old_log_prob,
            advantages=base.advantages,
            returns=base.returns,
            action_masks=self.to_torch(self.action_masks[batch_inds].reshape(-1, self.mask_dims)),
        )


class MaskableActorCriticPolicy(ActorCriticPolicy):
    """Standard flat-head SB3 Actor-Critic policy with invalid action masking."""

    action_dist: MaskableCategoricalDistribution  # type: ignore[assignment]

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule: Schedule) -> None:
        self.action_dist = make_masked_proba_distribution(self.action_space)
        super()._build(lr_schedule)

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> MaskableCategoricalDistribution:
        action_logits = self.action_net(latent_pi)
        return self.action_dist.proba_distribution(action_logits=action_logits)

    def forward(  # type: ignore[override]
        self,
        obs: th.Tensor,
        deterministic: bool = False,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        values = self.value_net(latent_vf)
        distribution = self._get_action_dist_from_latent(latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc]
        return actions, values, log_prob

    def evaluate_actions(  # type: ignore[override]
        self,
        obs: th.Tensor | TensorDict,
        actions: th.Tensor,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        features = self.extract_features(obs)
        if self.share_features_extractor:
            latent_pi, latent_vf = self.mlp_extractor(features)
        else:
            pi_features, vf_features = features
            latent_pi = self.mlp_extractor.forward_actor(pi_features)
            latent_vf = self.mlp_extractor.forward_critic(vf_features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def get_distribution(  # type: ignore[override]
        self,
        obs: th.Tensor | TensorDict,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> MaskableCategoricalDistribution:
        features = super().extract_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        distribution = self._get_action_dist_from_latent(latent_pi)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution

    def _predict(  # type: ignore[override]
        self,
        observation: th.Tensor | TensorDict,
        deterministic: bool = False,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> th.Tensor:
        return self.get_distribution(observation, action_masks=action_masks).get_actions(
            deterministic=deterministic
        )

    def predict(  # type: ignore[override]
        self,
        observation: np.ndarray | dict[str, np.ndarray],
        state: tuple[np.ndarray, ...] | None = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = False,
        action_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        self.set_training_mode(False)
        obs_tensor, vectorized_env = self.obs_to_tensor(observation)
        with th.no_grad():
            actions = self._predict(
                obs_tensor, deterministic=deterministic, action_masks=action_masks
            )
        actions_np = actions.cpu().numpy().reshape((-1, *self.action_space.shape))
        if not vectorized_env:
            actions_np = actions_np.squeeze(axis=0)
        return actions_np, state


MlpPolicy = MaskableActorCriticPolicy


class CnnPolicy(MaskableActorCriticPolicy, ActorCriticCnnPolicy):
    pass


class MultiInputPolicy(MaskableActorCriticPolicy, MultiInputActorCriticPolicy):
    pass


def _init_mlp_orthogonal(seq: nn.Sequential, hidden_gain: float, last_gain: float) -> None:
    linear_layers = [m for m in seq if isinstance(m, nn.Linear)]
    for idx, layer in enumerate(linear_layers):
        gain = last_gain if idx == len(linear_layers) - 1 else hidden_gain
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)


class ActionConditionedMaskablePolicy(MaskableActorCriticPolicy):
    """Maskable Actor-Critic using our Decima-style shared per-action scorer for logits."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        vc_factors: tuple[float, ...] | list[float] = (),
        defer_horizons: tuple[float, ...] | list[float] = (),
        vc_capacities: tuple[int, ...] | list[int] | None = None,
        hidden: tuple[int, ...] | list[int] = (64, 64),
        heads: tuple[int, ...] | list[int] = (64, 32),
        layer_norm: bool = True,
        ortho_init: bool = True,
        features_extractor_class: type[BaseFeaturesExtractor] = FlattenExtractor,
        features_extractor_kwargs: dict[str, Any] | None = None,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        if not vc_factors:
            raise ValueError("ActionConditionedMaskablePolicy requires vc_factors in policy_kwargs")
        self._ac_vc_factors = tuple(float(x) for x in vc_factors)
        self._ac_defer_horizons = tuple(float(h) for h in defer_horizons)
        self._ac_vc_capacities = (
            tuple(int(c) for c in vc_capacities) if vc_capacities is not None else None
        )
        self._ac_hidden = tuple(int(w) for w in hidden)
        self._ac_heads = tuple(int(w) for w in heads)
        self._ac_layer_norm = bool(layer_norm)

        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            ortho_init=ortho_init,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            **kwargs,
        )

    def _build(self, lr_schedule: Schedule) -> None:
        self.action_dist = make_masked_proba_distribution(self.action_space)
        action_dim = int(self.action_space.n)  # type: ignore[attr-defined]
        num_vcs = len(self._ac_vc_factors)
        num_horizons = len(self._ac_defer_horizons)
        if num_vcs + num_horizons != action_dim:
            raise ValueError(
                f"len(vc_factors) + len(defer_horizons) = {num_vcs + num_horizons} != action_dim={action_dim}"
            )

        vc_rel_cf = _compute_vc_rel_cf(self._ac_vc_factors, self._ac_vc_capacities)
        h_tensor = th.as_tensor(self._ac_defer_horizons, dtype=th.float32)
        self.register_buffer("vc_rel_cf", vc_rel_cf, persistent=False)
        self.register_buffer("defer_horizons", h_tensor, persistent=False)

        is_defer = th.cat([th.zeros(num_vcs), th.ones(num_horizons)])
        rel_spatial = th.cat([vc_rel_cf, th.zeros(num_horizons)])
        if num_horizons > 0:
            max_h = th.clamp(h_tensor.max(), min=1.0)
            defer_wait = th.cat([th.zeros(num_vcs), h_tensor / max_h])
        else:
            defer_wait = th.zeros(num_vcs)
        self.register_buffer("_is_defer", is_defer, persistent=False)
        self.register_buffer("_rel_spatial", rel_spatial, persistent=False)
        self.register_buffer("_defer_wait", defer_wait, persistent=False)
        self.register_buffer("_min_vc_cf", vc_rel_cf.min(), persistent=False)

        self.action_scorer = _build_mlp(
            (ACTION_FEATURE_DIM, *self._ac_hidden, 1),
            activate_last=False,
            layer_norm=self._ac_layer_norm,
        )
        self.value_head = _build_mlp(
            (GLOBAL_CONTEXT_DIM, *self._ac_heads, 1),
            activate_last=False,
            layer_norm=self._ac_layer_norm,
        )

        if self.ortho_init:
            _init_mlp_orthogonal(self.action_scorer, hidden_gain=float(np.sqrt(2.0)), last_gain=0.01)
            _init_mlp_orthogonal(self.value_head, hidden_gain=float(np.sqrt(2.0)), last_gain=1.0)

        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _extract_ac_features(self, obs: th.Tensor | TensorDict) -> tuple[th.Tensor, th.Tensor]:
        flat_obs = self.extract_features(obs, self.pi_features_extractor)
        return build_action_and_global_features(
            flat_obs,
            self.vc_rel_cf,
            self.defer_horizons,
            is_defer_buf=self._is_defer,
            rel_spatial_buf=self._rel_spatial,
            defer_wait_buf=self._defer_wait,
            min_vc_cf_buf=self._min_vc_cf,
        )

    def forward(  # type: ignore[override]
        self,
        obs: th.Tensor,
        deterministic: bool = False,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        action_feats, global_ctx = self._extract_ac_features(obs)
        logits = self.action_scorer(action_feats).squeeze(-1)
        values = self.value_head(global_ctx)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))  # type: ignore[misc]
        return actions, values, log_prob

    def evaluate_actions(  # type: ignore[override]
        self,
        obs: th.Tensor | TensorDict,
        actions: th.Tensor,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        action_feats, global_ctx = self._extract_ac_features(obs)
        logits = self.action_scorer(action_feats).squeeze(-1)
        values = self.value_head(global_ctx)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return values, log_prob, entropy

    def get_distribution(  # type: ignore[override]
        self,
        obs: th.Tensor | TensorDict,
        action_masks: np.ndarray | th.Tensor | None = None,
    ) -> MaskableCategoricalDistribution:
        action_feats, _ = self._extract_ac_features(obs)
        logits = self.action_scorer(action_feats).squeeze(-1)
        distribution = self.action_dist.proba_distribution(action_logits=logits)
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        return distribution

    def predict_values(self, obs: th.Tensor | TensorDict) -> th.Tensor:
        _, global_ctx = self._extract_ac_features(obs)
        return self.value_head(global_ctx)


class MaskablePPO(OnPolicyAlgorithm):
    """Proximal Policy Optimization (PPO-Clip) with Invalid Action Masking."""

    policy_aliases: ClassVar[dict[str, type[BasePolicy]]] = {
        "MlpPolicy": MlpPolicy,
        "CnnPolicy": CnnPolicy,
        "MultiInputPolicy": MultiInputPolicy,
        "ActionConditionedPolicy": ActionConditionedMaskablePolicy,
    }
    policy: MaskableActorCriticPolicy  # type: ignore[assignment]
    rollout_buffer: MaskableRolloutBuffer  # type: ignore[assignment]

    def __init__(
        self,
        policy: str | type[MaskableActorCriticPolicy],
        env: GymEnv | str,
        learning_rate: float | Schedule = 3e-4,
        n_steps: int = 2048,
        batch_size: int | None = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float | Schedule = 0.2,
        clip_range_vf: float | Schedule | None = None,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        rollout_buffer_class: type[RolloutBuffer] | None = None,
        rollout_buffer_kwargs: dict[str, Any] | None = None,
        target_kl: float | None = None,
        stats_window_size: int = 100,
        tensorboard_log: str | None = None,
        policy_kwargs: dict[str, Any] | None = None,
        verbose: int = 0,
        seed: int | None = None,
        device: th.device | str = "auto",
        _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,  # type: ignore[arg-type]
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=False,
            sde_sample_freq=-1,
            rollout_buffer_class=rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=False,
            supported_action_spaces=(
                spaces.Discrete,
                spaces.MultiDiscrete,
                spaces.MultiBinary,
            ),
        )

        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.normalize_advantage = normalize_advantage
        self.target_kl = target_kl

        if _init_setup_model:
            self._setup_model()

    def _setup_model(self) -> None:
        self._setup_lr_schedule()
        self.set_random_seed(self.seed)

        self.policy = self.policy_class(  # type: ignore[assignment]
            self.observation_space,
            self.action_space,
            self.lr_schedule,
            **self.policy_kwargs,
        )
        self.policy = self.policy.to(self.device)

        if not isinstance(self.policy, MaskableActorCriticPolicy):
            raise ValueError("Policy must subclass MaskableActorCriticPolicy")

        if self.rollout_buffer_class is None:
            if isinstance(self.observation_space, spaces.Dict):
                self.rollout_buffer_class = MaskableDictRolloutBuffer
            else:
                self.rollout_buffer_class = MaskableRolloutBuffer

        self.rollout_buffer = self.rollout_buffer_class(  # type: ignore[assignment]
            self.n_steps,
            self.observation_space,
            self.action_space,
            self.device,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            n_envs=self.n_envs,
            **self.rollout_buffer_kwargs,
        )

        self.clip_range = FloatSchedule(self.clip_range)
        if self.clip_range_vf is not None:
            if isinstance(self.clip_range_vf, (float, int)):
                assert self.clip_range_vf > 0, "`clip_range_vf` must be positive, pass `None` to deactivate vf clipping"
            self.clip_range_vf = FloatSchedule(self.clip_range_vf)

    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
        use_masking: bool = True,
    ) -> bool:
        assert isinstance(
            rollout_buffer, (MaskableRolloutBuffer, MaskableDictRolloutBuffer)
        ), "RolloutBuffer doesn't support action masking"
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        action_masks = None
        rollout_buffer.reset()

        if use_masking and not is_masking_supported(env):
            raise ValueError("Environment does not support action masking.")

        callback.on_rollout_start()

        while n_steps < n_rollout_steps:
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)  # type: ignore[arg-type]
                if use_masking:
                    action_masks = get_action_masks(env)
                actions, values, log_probs = self.policy(obs_tensor, action_masks=action_masks)

            actions = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)

            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]
                    rewards[idx] += self.gamma * terminal_value

            rollout_buffer.add(
                self._last_obs,
                actions,
                rewards,
                self._last_episode_starts,
                values,
                log_probs,
                action_masks=action_masks,
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        callback.on_rollout_end()
        return True

    def predict(  # type: ignore[override]
        self,
        observation: np.ndarray | dict[str, np.ndarray],
        state: tuple[np.ndarray, ...] | None = None,
        episode_start: np.ndarray | None = None,
        deterministic: bool = False,
        action_masks: np.ndarray | None = None,
    ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
        return self.policy.predict(
            observation, state, episode_start, deterministic, action_masks=action_masks
        )

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    action_masks=rollout_data.action_masks,
                )

                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

    def learn(  # type: ignore[override]
        self: SelfMaskablePPO,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "MaskablePPO",
        reset_num_timesteps: bool = True,
        use_masking: bool = True,
        progress_bar: bool = False,
    ) -> SelfMaskablePPO:
        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        callback.on_training_start(locals(), globals())

        assert self.env is not None

        while self.num_timesteps < total_timesteps:
            continue_training = self.collect_rollouts(
                self.env, callback, self.rollout_buffer, self.n_steps, use_masking
            )

            if not continue_training:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            if log_interval is not None and iteration % log_interval == 0:
                self.dump_logs(iteration)

            self.train()

        callback.on_training_end()

        return self


class MaskableSchedulingGymEnv(gym.Env):
    """Gymnasium wrapper cycling shuffled training days on SchedulingEnv with action_masks()."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_factories: dict[str, Any],
        train_days: list[str],
        pref_lo: tuple[float, float] = (1.0, 1.0),
        pref_hi: tuple[float, float] = (1.8, 0.2),
        ws_threshold_gh: float = 16.0,
        seed: int = 0,
    ):
        super().__init__()
        self.train_days = list(train_days)
        self.envs: dict[str, SchedulingEnv] = {}
        for day in self.train_days:
            e = env_factories[day]()
            e.record_assignments = False
            self.envs[day] = e

        sample = self.envs[self.train_days[0]]
        self.state_dim = int(sample.state_dim)
        self.action_dim = int(sample.action_dim)
        self.reward_mode = str(sample.reward_mode)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.action_dim)

        self.pref_lo = (float(pref_lo[0]), float(pref_lo[1]))
        self.pref_hi = (float(pref_hi[0]), float(pref_hi[1]))
        self.ws_threshold_gh = float(ws_threshold_gh)
        self.rng = np.random.default_rng(seed)
        self.day_queue: list[str] = []
        self.current_day: str = self.train_days[0]
        self.current_env: SchedulingEnv = sample
        self.completed_episodes: list[dict[str, Any]] = []
        self.episode_count = 0

    def action_masks(self) -> np.ndarray:
        return self.current_env.mask()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if len(self.train_days) == 1:
            self.current_day = self.train_days[0]
        else:
            if not self.day_queue:
                self.day_queue = list(self.train_days)
                self.rng.shuffle(self.day_queue)
            self.current_day = self.day_queue.pop()
        self.current_env = self.envs[self.current_day]
        obs = self.current_env.reset()
        return obs.astype(np.float32), {"day": self.current_day}

    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        env = self.current_env
        job = env.jobs[env.cursor]
        gh = float(job.gpus) * (float(job.runtime) / 3600.0)
        pref = (
            self.pref_hi
            if (self.ws_threshold_gh > 0.0 and gh >= self.ws_threshold_gh)
            else self.pref_lo
        )
        next_obs, vec_reward, done, truncated, info = env.step(int(action))
        reward = float(scalarize(vec_reward, pref, reward_mode=self.reward_mode))
        if done:
            self.episode_count += 1
            m = env.metrics(verify=False)
            self.completed_episodes.append(
                dict(
                    episode=self.episode_count,
                    day=self.current_day,
                    cohort_carbon_kg=m["cohort_carbon_kg"],
                    total_carbon_kg=m["total_carbon_kg"],
                    mean_carbon_g=m["mean_carbon_g"],
                    mean_qos=m["mean_qos"],
                    mean_wait_seconds=m["mean_wait_seconds"],
                    mean_carbon_reward=m["mean_carbon_reward"],
                    mean_qos_reward=m["mean_qos_reward"],
                    action_counts=m["action_counts"],
                )
            )
        return next_obs.astype(np.float32), reward, bool(done), bool(truncated), info


class MaskablePPOScheduler:
    """Portable deterministic inference wrapper compatible with rollout(env, policy)."""

    def __init__(
        self,
        policy: MaskableActorCriticPolicy,
        topology: dict[str, Any],
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        device: str | th.device = "cpu",
    ):
        self.device = th.device(device)
        self.policy = policy.to(self.device)
        self.policy.set_training_mode(False)
        self.topology = topology
        self.config = config or {}
        self.extra = extra or {}

    def act(self, env: SchedulingEnv) -> int:
        obs = env.observation()
        mask = env.mask()
        act, _ = self.policy.predict(obs, deterministic=True, action_masks=mask)
        return int(act)

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        payload = dict(
            protocol=PROTOCOL,
            algo="maskable_ppo",
            topology=self.topology,
            config=self.config,
            obs_dim=int(self.policy.observation_space.shape[0]),  # type: ignore[index]
            act_dim=int(self.policy.action_space.n),  # type: ignore[attr-defined]
            policy_class=self.policy.__class__.__name__,
            policy_state_dict={k: v.detach().cpu() for k, v in self.policy.state_dict().items()},
        )
        merged_extra = dict(self.extra)
        if extra:
            merged_extra.update(extra)
        payload.update(merged_extra)
        th.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path, device: str | th.device = "cpu") -> "MaskablePPOScheduler":
        payload = th.load(path, map_location="cpu", weights_only=False)
        if payload.get("protocol") != PROTOCOL or payload.get("algo") != "maskable_ppo":
            raise ValueError("checkpoint is not an edrl-paper-v1 maskable_ppo model")
        cfg = dict(payload.get("config", {}))
        top = payload["topology"]
        obs_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(int(payload["obs_dim"]),), dtype=np.float32
        )
        act_space = spaces.Discrete(int(payload["act_dim"]))
        p_cls_name = payload.get("policy_class", "ActionConditionedMaskablePolicy")
        lr_fn = lambda _: float(cfg.get("learning_rate", 3e-4))
        if p_cls_name == "ActionConditionedMaskablePolicy":
            vc_caps = [int(n) * int(top["gpus_per_node"]) for n in top["node_counts"]]
            policy: MaskableActorCriticPolicy = ActionConditionedMaskablePolicy(
                obs_space,
                act_space,
                lr_fn,
                vc_factors=tuple(float(x) for x in top["carbon_multipliers"]),
                defer_horizons=tuple(float(h) for h in cfg.get("defer_horizons", ())),
                vc_capacities=vc_caps,
                hidden=tuple(int(w) for w in cfg.get("hidden", (64, 64))),
                heads=tuple(int(w) for w in cfg.get("heads", (64, 32))),
                layer_norm=bool(cfg.get("layer_norm", True)),
            )
        else:
            policy = MaskableActorCriticPolicy(obs_space, act_space, lr_fn)
        policy.load_state_dict(payload["policy_state_dict"])
        extra = {
            k: v
            for k, v in payload.items()
            if k not in ("protocol", "algo", "topology", "config", "obs_dim", "act_dim", "policy_class", "policy_state_dict")
        }
        return cls(policy=policy, topology=top, config=cfg, extra=extra, device=device)


class _JuneValidationCallback(BaseCallback):
    """Logs completed training episodes and runs periodic held-out June validation."""

    def __init__(
        self,
        gym_env: MaskableSchedulingGymEnv,
        env_factories: dict[str, Any],
        val_days: list[str],
        topology: dict[str, Any],
        config: dict[str, Any],
        run_dir: Path,
        val_every_episodes: int = 25,
        max_episodes: int = 300,
        verbose_print: bool = True,
    ):
        super().__init__(verbose=0)
        self.gym_env = gym_env
        self.env_factories = env_factories
        self.val_days = list(val_days)
        self.topology = topology
        self.config = config
        self.run_dir = run_dir
        self.val_every_episodes = max(1, int(val_every_episodes))
        self.max_episodes = int(max_episodes)
        self.verbose_print = verbose_print

        self.val_envs = {d: env_factories[d]() for d in self.val_days}
        self.val_ref_ce = (
            float(
                sum(
                    rollout(self.val_envs[d], Heuristic("earliest_finish"))["cohort_carbon_kg"]
                    for d in self.val_days
                )
            )
            if self.val_days
            else 0.0
        )
        self.ef_reference: dict[str, float] = {}
        self.history: list[dict[str, Any]] = []
        self.val_history: list[dict[str, Any]] = []
        self.best_val_score = -float("inf")
        self._processed_episodes = 0
        self._t0 = time.perf_counter()

    def _run_validation(self, ep_num: int) -> None:
        if not self.val_days:
            return
        assert isinstance(self.model.policy, MaskableActorCriticPolicy)
        sched = MaskablePPOScheduler(
            self.model.policy, self.topology, self.config, device=self.model.device
        )
        rows = []
        for d in self.val_days:
            ve = self.val_envs[d]
            ve.reset()
            while True:
                act = sched.act(ve)
                _, _, dn, _, _ = ve.step(act)
                if dn:
                    break
            rows.append(ve.metrics(verify=False))

        v_jobs = sum(r["jobs"] for r in rows)
        v_ce = float(sum(r["cohort_carbon_kg"] for r in rows))
        v_qos = float(sum(r["mean_qos"] * r["jobs"] for r in rows) / max(v_jobs, 1))
        v_score = v_qos - (v_ce / max(self.val_ref_ce, 1e-6))
        val_rec = dict(
            episode=ep_num,
            total_steps=int(self.num_timesteps),
            val_days=self.val_days,
            pooled_carbon_kg=v_ce,
            pooled_mean_qos=v_qos,
            ref_ef_carbon_kg=self.val_ref_ce,
            val_score=v_score,
        )
        self.val_history.append(val_rec)
        write_json(self.run_dir / "validation_history.json", self.val_history)

        is_best = v_score > self.best_val_score
        if is_best:
            self.best_val_score = v_score
            sched.save(
                self.run_dir / "best_model.pt",
                extra=dict(
                    selected_episode=ep_num,
                    total_steps=int(self.num_timesteps),
                    val_summary=val_rec,
                ),
            )
        if self.verbose_print:
            co2_pct = (v_ce / max(self.val_ref_ce, 1e-6) - 1.0) * 100.0
            tag = " *BEST*" if is_best else ""
            print(
                f"  [VAL Ep {ep_num:4d}] June CO2={co2_pct:+.2f}% ({v_ce:.1f}kg) | "
                f"QoS={v_qos:.4f} | score={v_score:.4f}{tag}",
                flush=True,
            )

    def _on_step(self) -> bool:
        while self._processed_episodes < len(self.gym_env.completed_episodes):
            ep_rec = dict(self.gym_env.completed_episodes[self._processed_episodes])
            self._processed_episodes += 1
            ep_num = int(ep_rec["episode"])
            day = str(ep_rec["day"])
            if day not in self.ef_reference:
                self.ef_reference[day] = float(
                    rollout(self.env_factories[day](), Heuristic("earliest_finish"))[
                        "cohort_carbon_kg"
                    ]
                )
            ef_ce = self.ef_reference[day]
            ep_rec["total_steps"] = int(self.num_timesteps)
            ep_rec["ef_carbon_kg"] = ef_ce
            ep_rec["carbon_ratio_vs_ef"] = float(ep_rec["cohort_carbon_kg"]) / max(ef_ce, 1e-9)
            self.history.append(ep_rec)

            if self.verbose_print and (
                ep_num == 1
                or ep_num % max(1, self.max_episodes // 20) == 0
                or ep_num == self.max_episodes
            ):
                elapsed = time.perf_counter() - self._t0
                co2_pct = (ep_rec["carbon_ratio_vs_ef"] - 1.0) * 100.0
                print(
                    f"[Ep {ep_num:4d}/{self.max_episodes}] day={day} steps={self.num_timesteps:,} "
                    f"CO2={co2_pct:+.2f}% QoS={ep_rec['mean_qos']:.4f} "
                    f"defers={sum(ep_rec['action_counts'][8:])} ({elapsed:.1f}s)",
                    flush=True,
                )

            if ep_num % self.val_every_episodes == 0 or ep_num == self.max_episodes:
                self._run_validation(ep_num)
                write_json(self.run_dir / "training_history.json", self.history)
                write_json(
                    self.run_dir / "status.json",
                    dict(
                        protocol=PROTOCOL,
                        algo="maskable_ppo",
                        status="training",
                        episode=ep_num,
                        max_episodes=self.max_episodes,
                        total_steps=int(self.num_timesteps),
                        best_val_score=self.best_val_score,
                        pid=os.getpid(),
                    ),
                )

            if ep_num >= self.max_episodes:
                return False
        return True


def train_maskable_ppo(args: argparse.Namespace) -> dict[str, Any]:
    base_cfg = json.loads((ROOT / "config.json").read_text())
    if args.split_preset == "may15_jun10":
        train_days = list(MAY15_JUN10_TRAIN_DAYS)
        val_days = list(OPTION_B_VAL_DAYS)
    elif args.split_preset == "option_b":
        train_days = list(OPTION_B_TRAIN_DAYS)
        val_days = list(OPTION_B_VAL_DAYS)
    else:
        train_days = list(base_cfg["train_days"])
        val_days = list(base_cfg["val_days"])

    defer_horizons = (
        [float(x) for x in str(args.defer_horizons).split(",") if x.strip()]
        if args.defer_horizons
        else []
    )
    hidden = [int(x) for x in str(args.hidden).split(",") if x.strip()]
    heads = [int(x) for x in str(args.heads).split(",") if x.strip()]
    pref_lo = tuple(float(x) for x in str(args.pref_lo).split(","))
    pref_hi = tuple(float(x) for x in str(args.pref_hi).split(","))

    episodes = 4 if args.smoke else int(args.episodes)
    val_every = 2 if args.smoke else int(args.val_every)
    n_steps = 256 if args.smoke else int(args.n_steps)
    batch_size = 64 if args.smoke else int(args.batch_size)

    config: dict[str, Any] = dict(
        protocol=PROTOCOL,
        algo="maskable_ppo",
        policy="ActionConditionedPolicy" if args.arch == "action_conditioned" else "MlpPolicy",
        arch=str(args.arch),
        train_days=train_days,
        val_days=val_days,
        virtual_clusters=int(base_cfg.get("virtual_clusters", 8)),
        gpus_per_node=int(base_cfg.get("gpus_per_node", 4)),
        gpu_power_watts=float(base_cfg.get("gpu_power_watts", 600.0)),
        power_mode=str(base_cfg.get("power_mode", "paper")),
        gpu_filter=str(base_cfg.get("gpu_filter", "requested_only")),
        completed_only=bool(base_cfg.get("completed_only", False)),
        use_pue=bool(base_cfg.get("use_pue", False)),
        topology_seed=int(base_cfg.get("topology_seed", 0)),
        state_mode=str(args.state_mode),
        reward_mode=str(args.reward_mode),
        defer_horizons=defer_horizons,
        max_total_defer=float(args.max_total_defer),
        min_defer_runtime=float(args.min_defer_runtime),
        min_defer_gpu_hours=float(args.min_defer_gpu_hours),
        vc_backfill=bool(args.vc_backfill),
        carbon_file=args.carbon_file,
        hidden=hidden,
        heads=heads,
        layer_norm=True,
        pref_lo=list(pref_lo),
        pref_hi=list(pref_hi),
        ws_threshold_gh=float(args.ws_threshold_gh),
        episodes=episodes,
        val_every=val_every,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=int(args.n_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_range=float(args.clip_range),
        ent_coef=float(args.ent_coef),
        vf_coef=float(args.vf_coef),
        max_grad_norm=float(args.max_grad_norm),
        learning_rate=float(args.learning_rate),
        seed=int(args.seed),
        device=str(args.device),
    )

    run_dir = ROOT / "results" / str(args.run_id)
    th.set_num_threads(int(args.cpu_threads))

    with worker_lock(run_dir):
        try:
            bundle = load_dataset(
                ROOT,
                gpus_per_node=int(config["gpus_per_node"]),
                load_power_profiles=(config["power_mode"] == "trace"),
                gpu_filter=str(config["gpu_filter"]),
                completed_only=bool(config["completed_only"]),
                load_pue=bool(config["use_pue"]),
                carbon_file=config.get("carbon_file"),
            )
            all_days = sorted(set(train_days) | set(val_days))
            topology = make_topology(bundle, all_days, config)
            env_factories = {d: make_env_factory(bundle, d, topology, config) for d in all_days}

            write_json(run_dir / "configuration.json", config)
            write_json(run_dir / "topology.json", topology)

            gym_env = MaskableSchedulingGymEnv(
                env_factories=env_factories,
                train_days=train_days,
                pref_lo=(pref_lo[0], pref_lo[1]),
                pref_hi=(pref_hi[0], pref_hi[1]),
                ws_threshold_gh=float(args.ws_threshold_gh),
                seed=int(args.seed),
            )
            vec_env = DummyVecEnv([lambda: gym_env])

            avg_jobs_per_day = int(
                np.mean([len(gym_env.envs[d].jobs) for d in train_days]) + 100
            )
            total_timesteps_cap = (episodes + 5) * max(avg_jobs_per_day, n_steps)

            if args.arch == "action_conditioned":
                vc_caps = [
                    int(n) * int(topology["gpus_per_node"]) for n in topology["node_counts"]
                ]
                policy_name = "ActionConditionedPolicy"
                policy_kwargs: dict[str, Any] = dict(
                    vc_factors=tuple(float(x) for x in topology["carbon_multipliers"]),
                    defer_horizons=tuple(defer_horizons),
                    vc_capacities=vc_caps,
                    hidden=tuple(hidden),
                    heads=tuple(heads),
                    layer_norm=True,
                )
            else:
                policy_name = "MlpPolicy"
                policy_kwargs = dict(net_arch=dict(pi=hidden, vf=heads))

            ppo = MaskablePPO(
                policy=policy_name,
                env=vec_env,
                learning_rate=float(args.learning_rate),
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=int(args.n_epochs),
                gamma=float(args.gamma),
                gae_lambda=float(args.gae_lambda),
                clip_range=float(args.clip_range),
                ent_coef=float(args.ent_coef),
                vf_coef=float(args.vf_coef),
                max_grad_norm=float(args.max_grad_norm),
                policy_kwargs=policy_kwargs,
                seed=int(args.seed),
                device=str(args.device),
                verbose=0,
            )

            n_params = sum(p.numel() for p in ppo.policy.parameters())
            print(
                f"MaskablePPO ({policy_name}, {n_params:,} params) | device={ppo.device} | "
                f"state_dim={gym_env.state_dim} | action_dim={gym_env.action_dim} | "
                f"n_steps={n_steps} batch_size={batch_size} n_epochs={args.n_epochs} "
                f"gamma={args.gamma} gae_lambda={args.gae_lambda} lr={args.learning_rate} "
                f"ent_coef={args.ent_coef} | W(s): <{args.ws_threshold_gh}GH={pref_lo}, >={args.ws_threshold_gh}GH={pref_hi}",
                flush=True,
            )

            cb = _JuneValidationCallback(
                gym_env=gym_env,
                env_factories=env_factories,
                val_days=val_days,
                topology=topology,
                config=config,
                run_dir=run_dir,
                val_every_episodes=val_every,
                max_episodes=episodes,
                verbose_print=True,
            )

            ppo.learn(total_timesteps=total_timesteps_cap, callback=cb, log_interval=None)

            if cb._processed_episodes not in [v["episode"] for v in cb.val_history]:
                cb._run_validation(cb._processed_episodes)

            final_sched = MaskablePPOScheduler(
                ppo.policy, topology, config, device=ppo.device
            )
            final_sched.save(
                run_dir / "final_model.pt",
                extra=dict(
                    episodes=cb._processed_episodes,
                    total_steps=int(ppo.num_timesteps),
                    best_val_score=cb.best_val_score,
                ),
            )
            if not (run_dir / "best_model.pt").exists():
                final_sched.save(run_dir / "best_model.pt")

            write_json(run_dir / "training_history.json", cb.history)
            status_out = dict(
                protocol=PROTOCOL,
                algo="maskable_ppo",
                status="complete",
                episode=cb._processed_episodes,
                max_episodes=episodes,
                total_steps=int(ppo.num_timesteps),
                best_val_score=cb.best_val_score,
                pid=os.getpid(),
            )
            write_json(run_dir / "status.json", status_out)
            print(
                f"MaskablePPO training complete ({cb._processed_episodes} eps, "
                f"{ppo.num_timesteps:,} steps, best_val_score={cb.best_val_score:.4f}). "
                f"Saved to {run_dir}",
                flush=True,
            )
            return status_out
        except Exception as exc:
            write_json(
                run_dir / "status.json",
                dict(
                    status="failed",
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    pid=os.getpid(),
                ),
            )
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Action-Conditioned MaskablePPO scheduler.")
    parser.add_argument("--run-id", default="exp11_maskable_ppo_ac_48h")
    parser.add_argument(
        "--split-preset",
        default="may15_jun10",
        choices=["may_only", "option_b", "may15_jun10"],
    )
    parser.add_argument("--arch", default="action_conditioned", choices=["action_conditioned", "flat"])
    parser.add_argument("--state-mode", default="paper_ci_window_effective_wait")
    parser.add_argument("--reward-mode", default="additive_energy_weighted")
    parser.add_argument("--defer-horizons", default="3600,10800,21600,43200,86400,129600,172800")
    parser.add_argument("--max-total-defer", type=float, default=172800.0)
    parser.add_argument("--min-defer-runtime", type=float, default=3600.0)
    parser.add_argument("--min-defer-gpu-hours", type=float, default=0.0)
    parser.add_argument("--vc-backfill", action="store_true")
    parser.add_argument("--carbon-file", default=None)
    parser.add_argument("--hidden", default="64,64")
    parser.add_argument("--heads", default="64,32")
    parser.add_argument("--pref-lo", default="1.0,1.0")
    parser.add_argument("--pref-hi", default="1.8,0.2")
    parser.add_argument("--ws-threshold-gh", type=float, default=16.0)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--n-steps", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train_maskable_ppo(args)


if __name__ == "__main__":
    main()
