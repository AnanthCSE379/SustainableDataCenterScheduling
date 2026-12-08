"""Decima-style shared per-action dueling network for carbon-aware scheduling."""

from __future__ import annotations

import torch
from torch import nn

from .model import (
    BatchedLayerNorm,
    BatchedLinear,
    _build_batched_mlp,
    _build_mlp,
)

ACTION_FEATURE_DIM = 14
GLOBAL_CONTEXT_DIM = 11


def build_action_and_global_features(
    state: torch.Tensor,
    vc_rel_cf: torch.Tensor,
    defer_horizons: torch.Tensor,
    *,
    is_defer_buf: torch.Tensor | None = None,
    rel_spatial_buf: torch.Tensor | None = None,
    defer_wait_buf: torch.Tensor | None = None,
    min_vc_cf_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand a flat environment state (..., state_dim) into per-action features and global context.

    Returns:
        action_feats: (..., num_vcs + num_horizons, ACTION_FEATURE_DIM)
        global_ctx: (..., GLOBAL_CONTEXT_DIM)
    """
    num_vcs = int(vc_rel_cf.shape[0])
    num_horizons = int(defer_horizons.shape[0])
    prefix_shape = state.shape[:-1]
    n_prefix = len(prefix_shape)
    device = state.device
    dtype = state.dtype

    submit_frac = state[..., 0]
    gpus = torch.clamp(state[..., 1], min=0.0)
    rt_days = torch.clamp(state[..., 2], min=0.0)
    rt_hours = rt_days * 24.0
    rt_sec = rt_days * 86400.0
    gpu_hours = gpus * rt_hours

    log_gpus = torch.log1p(gpus) * 0.25
    log_rt_h = torch.log1p(rt_hours) * 0.2
    log_gh = torch.log1p(gpu_hours) * (1.0 / 6.0)

    vc_loads = state[..., 3 : 3 + num_vcs]
    max_vc_load = vc_loads.max(dim=-1).values
    mean_vc_load = vc_loads.mean(dim=-1)
    min_vc_load = vc_loads.min(dim=-1).values

    if state.shape[-1] > 3 + num_vcs:
        base_ci_norm = state[..., 3 + num_vcs] * 0.002
    else:
        base_ci_norm = torch.zeros_like(submit_frac)

    if num_horizons > 0 and state.shape[-1] >= 4 + num_vcs + num_horizons:
        ci_deltas = state[..., 4 + num_vcs : 4 + num_vcs + num_horizons]
        best_defer_ci = ci_deltas.min(dim=-1).values
        mean_defer_ci = ci_deltas.mean(dim=-1)
    else:
        ci_deltas = torch.zeros((*prefix_shape, num_horizons), device=device, dtype=dtype)
        best_defer_ci = torch.zeros_like(submit_frac)
        mean_defer_ci = torch.zeros_like(submit_frac)

    min_cf = (
        min_vc_cf_buf
        if min_vc_cf_buf is not None
        else vc_rel_cf.min().to(device=device, dtype=dtype)
    )
    global_ctx = torch.stack(
        [
            submit_frac,
            log_gpus,
            log_rt_h,
            log_gh,
            base_ci_norm,
            best_defer_ci,
            mean_defer_ci,
            max_vc_load,
            mean_vc_load,
            min_vc_load,
            min_cf.expand(prefix_shape),
        ],
        dim=-1,
    )

    action_dim = num_vcs + num_horizons
    zeros_vc = torch.zeros((*prefix_shape, num_vcs), device=device, dtype=dtype)
    view_shape = (*([1] * n_prefix), action_dim)

    if is_defer_buf is not None:
        is_defer = is_defer_buf.view(view_shape).expand(*prefix_shape, action_dim)
    else:
        is_defer = torch.cat(
            [zeros_vc, torch.ones((*prefix_shape, num_horizons), device=device, dtype=dtype)],
            dim=-1,
        )

    rel_temporal_ci = torch.cat([zeros_vc, ci_deltas], dim=-1)

    if rel_spatial_buf is not None:
        rel_spatial_cf = rel_spatial_buf.view(view_shape).expand(*prefix_shape, action_dim)
    else:
        vc_cf_exp = vc_rel_cf.to(device=device, dtype=dtype).view(*([1] * n_prefix), num_vcs)
        rel_spatial_cf = torch.cat(
            [
                vc_cf_exp.expand(*prefix_shape, num_vcs),
                torch.zeros((*prefix_shape, num_horizons), device=device, dtype=dtype),
            ],
            dim=-1,
        )

    combined_rel_ce = rel_spatial_cf + rel_temporal_ci
    gap_to_best_ce = combined_rel_ce - combined_rel_ce.min(dim=-1, keepdim=True).values

    vc_load_act = torch.cat(
        [vc_loads, max_vc_load.unsqueeze(-1).expand(*prefix_shape, num_horizons)],
        dim=-1,
    )

    if defer_wait_buf is not None:
        defer_wait_norm = defer_wait_buf.view(view_shape).expand(*prefix_shape, action_dim)
    elif num_horizons > 0:
        h_vec = defer_horizons.to(device=device, dtype=dtype).view(*([1] * n_prefix), num_horizons)
        max_h = torch.clamp(defer_horizons.max().to(device=device, dtype=dtype), min=1.0)
        defer_wait_norm = torch.cat(
            [zeros_vc, (h_vec / max_h).expand(*prefix_shape, num_horizons)], dim=-1
        )
    else:
        defer_wait_norm = zeros_vc

    if num_horizons > 0:
        h_vec = defer_horizons.view(*([1] * n_prefix), num_horizons)
        defer_qos_def = h_vec / (h_vec + torch.clamp(rt_sec.unsqueeze(-1), min=1.0))
        defer_qos_ratio = torch.cat([zeros_vc, defer_qos_def], dim=-1)
    else:
        defer_qos_ratio = zeros_vc

    job_ctx = torch.stack(
        [submit_frac, log_gpus, log_rt_h, log_gh, base_ci_norm, best_defer_ci],
        dim=-1,
    ).unsqueeze(-2).expand(*prefix_shape, action_dim, 6)

    per_action = torch.stack(
        [
            is_defer,
            rel_temporal_ci,
            rel_spatial_cf,
            combined_rel_ce,
            gap_to_best_ce,
            vc_load_act,
            defer_wait_norm,
            defer_qos_ratio,
        ],
        dim=-1,
    )
    action_feats = torch.cat([job_ctx, per_action], dim=-1)
    return action_feats, global_ctx


def _compute_vc_rel_cf(
    vc_factors: tuple[float, ...],
    vc_capacities: tuple[int, ...] | None = None,
) -> torch.Tensor:
    factors = torch.as_tensor(vc_factors, dtype=torch.float32)
    if vc_capacities is not None:
        caps = torch.as_tensor(vc_capacities, dtype=torch.float32)
        avg = torch.sum(caps * factors) / torch.clamp(caps.sum(), min=1.0)
    else:
        avg = factors.mean()
    return (factors - avg) / torch.clamp(avg, min=1e-6)


class ActionConditionedDuelingNetwork(nn.Module):
    """Single-agent dueling network using one shared per-action scoring MLP."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        vc_factors: tuple[float, ...],
        defer_horizons: tuple[float, ...] = (),
        vc_capacities: tuple[int, ...] | None = None,
        hidden: tuple[int, ...] = (64, 64),
        heads: tuple[int, ...] = (64, 32),
        layer_norm: bool = False,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.num_vcs = len(vc_factors)
        self.num_horizons = len(defer_horizons)
        self.layer_norm = bool(layer_norm)
        if self.num_vcs + self.num_horizons != self.action_dim:
            raise ValueError(
                f"len(vc_factors) + len(defer_horizons) = {self.num_vcs + self.num_horizons} "
                f"must equal action_dim={self.action_dim}"
            )
        vc_rel_cf = _compute_vc_rel_cf(vc_factors, vc_capacities)
        h_tensor = torch.as_tensor(defer_horizons, dtype=torch.float32)
        self.register_buffer("vc_rel_cf", vc_rel_cf, persistent=False)
        self.register_buffer("defer_horizons", h_tensor, persistent=False)
        # Precomputed static per-action vectors (avoids per-step allocations)
        is_defer = torch.cat([torch.zeros(self.num_vcs), torch.ones(self.num_horizons)])
        rel_spatial = torch.cat([vc_rel_cf, torch.zeros(self.num_horizons)])
        if self.num_horizons > 0:
            max_h = torch.clamp(h_tensor.max(), min=1.0)
            defer_wait = torch.cat([torch.zeros(self.num_vcs), h_tensor / max_h])
        else:
            defer_wait = torch.zeros(self.num_vcs)
        self.register_buffer("_is_defer", is_defer, persistent=False)
        self.register_buffer("_rel_spatial", rel_spatial, persistent=False)
        self.register_buffer("_defer_wait", defer_wait, persistent=False)
        self.register_buffer("_min_vc_cf", vc_rel_cf.min(), persistent=False)
        self.value = _build_mlp(
            (GLOBAL_CONTEXT_DIM, *heads, 1), activate_last=False, layer_norm=self.layer_norm
        )
        self.action_scorer = _build_mlp(
            (ACTION_FEATURE_DIM, *hidden, 1), activate_last=False, layer_norm=self.layer_norm
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # state: (B, state_dim) -> (B, action_dim)
        action_feats, global_ctx = build_action_and_global_features(
            state,
            self.vc_rel_cf,
            self.defer_horizons,
            is_defer_buf=self._is_defer,
            rel_spatial_buf=self._rel_spatial,
            defer_wait_buf=self._defer_wait,
            min_vc_cf_buf=self._min_vc_cf,
        )
        v = self.value(global_ctx)  # (B, 1)
        a = self.action_scorer(action_feats).squeeze(-1)  # (B, action_dim)
        return v + a - a.mean(dim=-1, keepdim=True)


class BatchedActionConditionedDuelingNetwork(nn.Module):
    """N independent ActionConditionedDuelingNetworks run in one batched pass."""

    def __init__(
        self,
        num_agents: int,
        state_dim: int,
        action_dim: int,
        vc_factors: tuple[float, ...],
        defer_horizons: tuple[float, ...] = (),
        vc_capacities: tuple[int, ...] | None = None,
        hidden: tuple[int, ...] = (64, 64),
        heads: tuple[int, ...] = (64, 32),
        layer_norm: bool = False,
    ):
        super().__init__()
        self.num_agents = int(num_agents)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.num_vcs = len(vc_factors)
        self.num_horizons = len(defer_horizons)
        self.hidden = tuple(hidden)
        self.heads = tuple(heads)
        self.layer_norm = bool(layer_norm)
        if self.num_vcs + self.num_horizons != self.action_dim:
            raise ValueError(
                f"len(vc_factors) + len(defer_horizons) = {self.num_vcs + self.num_horizons} "
                f"must equal action_dim={self.action_dim}"
            )
        vc_rel_cf = _compute_vc_rel_cf(vc_factors, vc_capacities)
        h_tensor = torch.as_tensor(defer_horizons, dtype=torch.float32)
        self.register_buffer("vc_rel_cf", vc_rel_cf, persistent=False)
        self.register_buffer("defer_horizons", h_tensor, persistent=False)
        is_defer = torch.cat([torch.zeros(self.num_vcs), torch.ones(self.num_horizons)])
        rel_spatial = torch.cat([vc_rel_cf, torch.zeros(self.num_horizons)])
        if self.num_horizons > 0:
            max_h = torch.clamp(h_tensor.max(), min=1.0)
            defer_wait = torch.cat([torch.zeros(self.num_vcs), h_tensor / max_h])
        else:
            defer_wait = torch.zeros(self.num_vcs)
        self.register_buffer("_is_defer", is_defer, persistent=False)
        self.register_buffer("_rel_spatial", rel_spatial, persistent=False)
        self.register_buffer("_defer_wait", defer_wait, persistent=False)
        self.register_buffer("_min_vc_cf", vc_rel_cf.min(), persistent=False)
        self.value = _build_batched_mlp(
            num_agents,
            (GLOBAL_CONTEXT_DIM, *heads, 1),
            activate_last=False,
            layer_norm=self.layer_norm,
        )
        self.action_scorer = _build_batched_mlp(
            num_agents,
            (ACTION_FEATURE_DIM, *hidden, 1),
            activate_last=False,
            layer_norm=self.layer_norm,
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # state: (N, B, state_dim) -> (N, B, action_dim)
        n_agents, batch_size, _ = state.shape
        action_feats, global_ctx = build_action_and_global_features(
            state,
            self.vc_rel_cf,
            self.defer_horizons,
            is_defer_buf=self._is_defer,
            rel_spatial_buf=self._rel_spatial,
            defer_wait_buf=self._defer_wait,
            min_vc_cf_buf=self._min_vc_cf,
        )
        v = self.value(global_ctx)  # (N, B, 1)
        flat_af = action_feats.reshape(n_agents, batch_size * self.action_dim, ACTION_FEATURE_DIM)
        a = self.action_scorer(flat_af).view(n_agents, batch_size, self.action_dim)
        return v + a - a.mean(dim=-1, keepdim=True)

    def to_single_state_dicts(self) -> list[dict[str, torch.Tensor]]:
        """Export per-agent CPU state_dicts matching ActionConditionedDuelingNetwork."""
        dicts = [{} for _ in range(self.num_agents)]
        for branch_name in ("value", "action_scorer"):
            seq = getattr(self, branch_name)
            for idx, layer in enumerate(seq):
                if isinstance(layer, BatchedLinear):
                    w_cpu = layer.weight.detach().cpu()
                    b_cpu = layer.bias.detach().cpu()
                    for n in range(self.num_agents):
                        dicts[n][f"{branch_name}.{idx}.weight"] = w_cpu[n].clone()
                        dicts[n][f"{branch_name}.{idx}.bias"] = b_cpu[n, 0].clone()
                elif isinstance(layer, BatchedLayerNorm):
                    w_cpu = layer.weight.detach().cpu()
                    b_cpu = layer.bias.detach().cpu()
                    for n in range(self.num_agents):
                        dicts[n][f"{branch_name}.{idx}.weight"] = w_cpu[n, 0].clone()
                        dicts[n][f"{branch_name}.{idx}.bias"] = b_cpu[n, 0].clone()
        return dicts

    @classmethod
    def from_single_state_dicts(
        cls,
        state_dicts: list[dict[str, torch.Tensor]],
        state_dim: int,
        action_dim: int,
        vc_factors: tuple[float, ...],
        defer_horizons: tuple[float, ...] = (),
        vc_capacities: tuple[int, ...] | None = None,
        hidden: tuple[int, ...] = (64, 64),
        heads: tuple[int, ...] = (64, 32),
        layer_norm: bool = False,
    ) -> "BatchedActionConditionedDuelingNetwork":
        """Stack N single-agent state_dicts into one batched network."""
        n = len(state_dicts)
        net = cls(
            n,
            state_dim,
            action_dim,
            vc_factors=vc_factors,
            defer_horizons=defer_horizons,
            vc_capacities=vc_capacities,
            hidden=hidden,
            heads=heads,
            layer_norm=layer_norm,
        )
        with torch.no_grad():
            for branch_name in ("value", "action_scorer"):
                seq = getattr(net, branch_name)
                for idx, layer in enumerate(seq):
                    if isinstance(layer, BatchedLinear):
                        for i in range(n):
                            layer.weight[i].copy_(state_dicts[i][f"{branch_name}.{idx}.weight"])
                            layer.bias[i, 0].copy_(state_dicts[i][f"{branch_name}.{idx}.bias"])
                    elif isinstance(layer, BatchedLayerNorm):
                        for i in range(n):
                            layer.weight[i, 0].copy_(state_dicts[i][f"{branch_name}.{idx}.weight"])
                            layer.bias[i, 0].copy_(state_dicts[i][f"{branch_name}.{idx}.bias"])
        return net
