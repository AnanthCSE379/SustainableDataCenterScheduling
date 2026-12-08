"""Causal multi-horizon carbon intensity forecasters & non-oracle scheduler evaluators.

Implements strictly causal 72-hour grid carbon intensity forecasters (covering all
7 deferral horizons 1h..48h plus up to 24h job execution windows) with zero future
data leakage, plus clean evaluation wrappers for:
  - Exp10 (Action-Conditioned D3QN + W(s)) under real forecasts
  - Carbon-Aware EASY under real forecasts
  - Spatio-temporal Kubernetes Filter-Score under real forecasts

Forecasters included (zero external ML dependencies beyond numpy + torch):
  1. ``OracleCarbonForecaster``: ground-truth reference for exact parity checks.
  2. ``PersistenceCarbonForecaster``: causal 24h diurnal naive baseline.
  3. ``GBDTCarbonForecaster``: pure-NumPy second-order L2-regularized Gradient
     Boosted Decision Trees (exact XGBoost Newton split-gain formulation with
     quantile histogram binning) trained per future hour with strictly causal lags.
  4. ``LSTMCarbonForecaster``: PyTorch ``nn.LSTM`` sequence-to-72-horizon neural
     forecaster trained on strictly causal 72h historical sequences.

Strict Temporal Causality Guarantee:
  - For any anchor timestamp ``t_k``, input features ONLY read ``carbon`` at
    timestamps ``<= t_k`` (instantaneous ``Gamma(t_k)`` and trailing integrals
    over ``[t_k - L, t_k]``).
  - For training cutoff ``train_end_utc``, every training sample satisfies
    ``t_k + horizon_hours * 3600 <= train_end_utc``, ensuring zero overlap of
    training targets with validation or test dates.
  - Non-oracle scheduler evaluation patches ONLY the forecast table used for
    observations/decisions on a cloned env while billing actual CO2 emissions on
    the true ground-truth ``Carbon`` series.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from .data import Carbon, gpu_branch_cost, profile_cost, timestamp
from .environment import SchedulingEnv
from .filter_score import FilterScoreConfig, FilterScorePolicy
from .rewards import actual_running_time, qos_reward, scaled_carbon_reward, scaled_qos_reward

DEFAULT_HORIZONS_HOURS: tuple[int, ...] = (1, 3, 6, 12, 24, 36, 48)
FORECAST_HOURS: int = 72


@dataclass
class CausalHourlyGrid:
    """Hourly grid derived from a ``Carbon`` trace with strictly causal semantics.

    At index ``k`` (timestamp ``t_k = grid_times[k]``):
      - ``inst_ci[k]``: instantaneous ``Gamma(t_k)`` (strictly causal at ``t_k``).
      - ``trailing_1h[k]``: exact mean CI over ``[t_k - 3600, t_k]`` (strictly
        causal at ``t_k``; index 0 falls back to ``inst_ci[0]``).
      - ``future_1h[k]``: exact mean CI over ``[t_k, t_k + 3600]`` (used ONLY as
        a training/evaluation TARGET for anchors ``<= t_k``, never as an input
        feature at ``t_k``!).
    """

    times: np.ndarray  # shape (T,), hourly UTC timestamps
    inst_ci: np.ndarray  # shape (T,)
    trailing_1h: np.ndarray  # shape (T,)
    future_1h: np.ndarray  # shape (T,)
    start_utc: float

    @classmethod
    def from_carbon(cls, carbon: Carbon) -> "CausalHourlyGrid":
        t0 = math.ceil(carbon.start / 3600.0) * 3600.0
        t_end = math.floor(carbon.end / 3600.0) * 3600.0
        n_hours = int(round((t_end - t0) / 3600.0))
        if n_hours < 48:
            raise ValueError("Carbon trace too short to build causal hourly grid")
        times = t0 + np.arange(n_hours, dtype=np.float64) * 3600.0
        inst = np.array([carbon.at(float(t), allow_wrap=False) for t in times], dtype=np.float64)
        # Future 1h bin [t_k, t_k + 3600]
        future_1h = carbon.integrate_hours(times, times + 3600.0, allow_wrap=False)
        # Trailing 1h bin [t_k - 3600, t_k]: strictly <= t_k!
        trailing_1h = np.empty(n_hours, dtype=np.float64)
        if t0 - 3600.0 >= carbon.start:
            trailing_1h[0] = float(carbon.integrate_hours(t0 - 3600.0, t0, allow_wrap=False))
        else:
            trailing_1h[0] = inst[0]
        trailing_1h[1:] = future_1h[:-1]
        return cls(
            times=times,
            inst_ci=inst,
            trailing_1h=trailing_1h,
            future_1h=future_1h,
            start_utc=float(t0),
        )

    def index_at_or_before(self, t_utc: float) -> int:
        idx = int(math.floor((float(t_utc) - self.start_utc) / 3600.0))
        return max(0, min(idx, len(self.times) - 1))


def _causal_diurnal_persistence_72h(grid: CausalHourlyGrid, idx: int, horizon_hours: int = FORECAST_HOURS) -> np.ndarray:
    """Return strictly causal 24h diurnal persistence forecast for future hours 0..H-1.

    At anchor ``t_k = grid.times[idx]``, the most recent completed 1-hour bucket
    with the same hour-of-day as ``[t_k + m*h, t_k + (m+1)*h]`` is the bucket
    ending at ``t_k - (23 - (m % 24))*h``, i.e. ``grid.trailing_1h[idx - (23 - (m % 24))]``.
    Check:
      - m = 0 ([t_k, t_k+1h]): uses ``trailing_1h[idx - 23]`` = ``[t_k - 24h, t_k - 23h]`` (<= t_k!)
      - m = 23 ([t_k+23h, t_k+24h]): uses ``trailing_1h[idx]`` = ``[t_k - 1h, t_k]`` (<= t_k!)
    Every entry depends ONLY on observations strictly ``<= t_k``.
    """
    out = np.empty(horizon_hours, dtype=np.float64)
    for m in range(horizon_hours):
        lag = 23 - (m % 24)
        src = max(0, idx - lag)
        out[m] = grid.trailing_1h[src]
    return out


class BaseCarbonForecaster:
    """Abstract interface for strictly causal 72-hour carbon intensity forecasters."""

    name: str = "base"
    horizon_hours: int = FORECAST_HOURS

    def fit(self, carbon: Carbon, train_end_utc: float) -> "BaseCarbonForecaster":
        return self

    def predict_72h(self, grid: CausalHourlyGrid, anchor_idx: int) -> np.ndarray:
        """Predict future hourly mean CI over ``[t_k + m*1h, t_k + (m+1)*1h]`` for ``m=0..H-1``."""
        raise NotImplementedError

    def predict_batch_72h(self, grid: CausalHourlyGrid, anchor_indices: Sequence[int]) -> np.ndarray:
        """Vectorized batch prediction returning shape ``(len(anchor_indices), H)``."""
        return np.stack([self.predict_72h(grid, int(i)) for i in anchor_indices], axis=0)


class OracleCarbonForecaster(BaseCarbonForecaster):
    """Ground-truth oracle reference (for exact parity testing only)."""

    name: str = "oracle"

    def predict_72h(self, grid: CausalHourlyGrid, anchor_idx: int) -> np.ndarray:
        n = len(grid.future_1h)
        out = np.empty(self.horizon_hours, dtype=np.float64)
        for m in range(self.horizon_hours):
            j = anchor_idx + m
            if j < n:
                out[m] = grid.future_1h[j]
            else:
                # Diurnal wrap matching Carbon
                out[m] = grid.future_1h[n - 24 + ((j - n) % 24)]
        return out


class PersistenceCarbonForecaster(BaseCarbonForecaster):
    """Strictly causal 24-hour diurnal persistence baseline."""

    name: str = "persistence_24h"

    def predict_72h(self, grid: CausalHourlyGrid, anchor_idx: int) -> np.ndarray:
        return _causal_diurnal_persistence_72h(grid, anchor_idx, self.horizon_hours)


class _NewtonTreeNode:
    __slots__ = ("is_leaf", "value", "feat", "thresh", "left", "right")

    def __init__(
        self,
        is_leaf: bool = True,
        value: float = 0.0,
        feat: int = -1,
        thresh: float = 0.0,
        left: "_NewtonTreeNode | None" = None,
        right: "_NewtonTreeNode | None" = None,
    ):
        self.is_leaf = is_leaf
        self.value = value
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right


class _XGBoostHistogramRegressor:
    """Exact second-order L2-regularized GBDT regressor (XGBoost objective) in NumPy.

    Minimizes squared error with XGBoost leaf weight ``w* = -G / (H + reg_lambda)``
    and split gain ``0.5 * (G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)) - gamma``.
    Uses quantile histogram binning for fast vectorized split finding.
    """

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        reg_lambda: float = 5.0,
        min_child_weight: float = 10.0,
        gamma: float = 0.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        max_bins: int = 32,
        seed: int = 0,
    ):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.min_child_weight = float(min_child_weight)
        self.gamma = float(gamma)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.max_bins = int(max_bins)
        self.seed = int(seed)
        self.base_score: float = 0.0
        self.trees: list[_NewtonTreeNode] = []

    def _fit_tree(
        self,
        X_binned: np.ndarray,
        bin_edges: list[np.ndarray],
        grad: np.ndarray,
        indices: np.ndarray,
        feat_subset: np.ndarray,
        depth: int,
    ) -> _NewtonTreeNode:
        g_sum = float(grad[indices].sum())
        h_sum = float(indices.size)  # hessian = 1.0 for MSE
        leaf_val = -g_sum / (h_sum + self.reg_lambda)
        if depth >= self.max_depth or h_sum < 2.0 * self.min_child_weight:
            return _NewtonTreeNode(is_leaf=True, value=leaf_val)

        parent_score = (g_sum * g_sum) / (h_sum + self.reg_lambda)
        best_gain = 0.0
        best_feat = -1
        best_bin = -1

        g_sub = grad[indices]
        for f in feat_subset:
            edges = bin_edges[f]
            n_bins = edges.size + 1
            if n_bins <= 1:
                continue
            b = X_binned[indices, f]
            g_hist = np.bincount(b, weights=g_sub, minlength=n_bins)
            h_hist = np.bincount(b, minlength=n_bins).astype(np.float64)
            g_left = np.cumsum(g_hist[:-1])
            h_left = np.cumsum(h_hist[:-1])
            g_right = g_sum - g_left
            h_right = h_sum - h_left
            valid = (h_left >= self.min_child_weight) & (h_right >= self.min_child_weight)
            if not valid.any():
                continue
            gains = 0.5 * (
                (g_left * g_left) / (h_left + self.reg_lambda)
                + (g_right * g_right) / (h_right + self.reg_lambda)
                - parent_score
            ) - self.gamma
            gains = np.where(valid, gains, -np.inf)
            k = int(np.argmax(gains))
            if gains[k] > best_gain:
                best_gain = float(gains[k])
                best_feat = int(f)
                best_bin = k

        if best_feat < 0 or best_gain <= 1e-12:
            return _NewtonTreeNode(is_leaf=True, value=leaf_val)

        b_best = X_binned[indices, best_feat]
        left_mask = b_best <= best_bin
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        if left_idx.size == 0 or right_idx.size == 0:
            return _NewtonTreeNode(is_leaf=True, value=leaf_val)

        thresh = float(bin_edges[best_feat][best_bin])
        left_node = self._fit_tree(X_binned, bin_edges, grad, left_idx, feat_subset, depth + 1)
        right_node = self._fit_tree(X_binned, bin_edges, grad, right_idx, feat_subset, depth + 1)
        return _NewtonTreeNode(
            is_leaf=False,
            value=leaf_val,
            feat=best_feat,
            thresh=thresh,
            left=left_node,
            right=right_node,
        )

    @staticmethod
    def _predict_tree_batch(node: _NewtonTreeNode, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)

        def _fill(nd: _NewtonTreeNode, idx: np.ndarray) -> None:
            if idx.size == 0:
                return
            if nd.is_leaf:
                out[idx] = nd.value
                return
            mask = X[idx, nd.feat] <= nd.thresh
            _fill(nd.left, idx[mask])
            _fill(nd.right, idx[~mask])

        _fill(node, np.arange(X.shape[0], dtype=np.int64))
        return out

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        early_stopping_rounds: int = 12,
    ) -> "_XGBoostHistogramRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        rng = np.random.default_rng(self.seed)

        # Quantile bin edges per feature
        qs = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]
        bin_edges: list[np.ndarray] = []
        X_binned = np.empty((n, d), dtype=np.int64)
        for f in range(d):
            col = X[:, f]
            edges = np.unique(np.quantile(col, qs))
            bin_edges.append(edges)
            X_binned[:, f] = np.searchsorted(edges, col, side="left")

        self.base_score = float(np.mean(y))
        pred = np.full(n, self.base_score, dtype=np.float64)
        pred_val = (
            np.full(len(y_val), self.base_score, dtype=np.float64)
            if X_val is not None and y_val is not None and len(y_val) > 0
            else None
        )

        self.trees = []
        best_val_mse = float("inf")
        best_n_trees = 0
        no_improve = 0

        n_sub = max(1, int(round(self.subsample * n)))
        n_col = max(1, int(round(self.colsample_bytree * d)))
        all_idx = np.arange(n, dtype=np.int64)
        all_feats = np.arange(d, dtype=np.int64)

        for _ in range(self.n_estimators):
            grad = pred - y  # d/d_pred 0.5*(pred - y)^2
            sub_idx = rng.choice(all_idx, size=n_sub, replace=False) if n_sub < n else all_idx
            feat_sub = rng.choice(all_feats, size=n_col, replace=False) if n_col < d else all_feats
            tree = self._fit_tree(X_binned, bin_edges, grad, sub_idx, feat_sub, 0)
            self.trees.append(tree)
            pred += self.learning_rate * self._predict_tree_batch(tree, X)

            if pred_val is not None and X_val is not None and y_val is not None:
                pred_val += self.learning_rate * self._predict_tree_batch(tree, X_val)
                val_mse = float(np.mean((pred_val - y_val) ** 2))
                if val_mse < best_val_mse - 1e-9:
                    best_val_mse = val_mse
                    best_n_trees = len(self.trees)
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= early_stopping_rounds:
                        break

        if pred_val is not None and best_n_trees > 0:
            self.trees = self.trees[:best_n_trees]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        out = np.full(X.shape[0], self.base_score, dtype=np.float64)
        lr = self.learning_rate
        for tree in self.trees:
            out += lr * self._predict_tree_batch(tree, X)
        return out


# Causal tabular feature builder for GBDT
_CAUSAL_LAGS_H: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 96, 120, 144, 168)


def _extract_anchor_base_features(grid: CausalHourlyGrid, indices: np.ndarray) -> np.ndarray:
    """Strictly causal tabular features at each anchor index ``idx`` (only uses ``<= t_idx``)."""
    tr = grid.trailing_1h
    inst = grid.inst_ci
    times = grid.times
    n = len(indices)

    feats: list[np.ndarray] = []
    # Current instantaneous CI Gamma(t_k)
    feats.append(inst[indices])
    # Causal trailing 1h lags
    for lag in _CAUSAL_LAGS_H:
        src = np.maximum(0, indices - lag)
        feats.append(tr[src])

    # Causal rolling mean & std over 6h, 24h, 72h, 168h ending at t_k
    for win in (6, 24, 72, 168):
        means = np.empty(n, dtype=np.float64)
        stds = np.empty(n, dtype=np.float64)
        for i, idx in enumerate(indices):
            lo = max(0, int(idx) - win + 1)
            sl = tr[lo : int(idx) + 1]
            means[i] = float(sl.mean())
            stds[i] = float(sl.std())
        feats.append(means)
        feats.append(stds)

    # Causal slopes / differences
    c0 = tr[indices]
    for dlag in (1, 3, 6, 24):
        src = np.maximum(0, indices - dlag)
        feats.append(c0 - tr[src])

    # Cyclical anchor time-of-day & day-of-week encodings (UTC)
    hod = ((times[indices] % 86400.0) / 3600.0)
    dow = (np.floor(times[indices] / 86400.0) + 3.0) % 7.0  # 1970-01-01 was Thursday (3)
    feats.append(np.sin(2.0 * np.pi * hod / 24.0))
    feats.append(np.cos(2.0 * np.pi * hod / 24.0))
    feats.append(np.sin(2.0 * np.pi * dow / 7.0))
    feats.append(np.cos(2.0 * np.pi * dow / 7.0))
    feats.append((dow >= 5.0).astype(np.float64))  # weekend indicator

    return np.column_stack(feats)


def _horizon_specific_features(
    grid: CausalHourlyGrid, indices: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal horizon-aligned features for future bucket ``m`` (``[t_k+m, t_k+m+1]``).

    Returns ``(extra_features, persist_24h)`` where every lag is strictly ``<= idx``.
    """
    tr = grid.trailing_1h
    times = grid.times
    # Most recent completed bucket matching target hour-of-day (strictly <= idx)
    lag_1d = 23 - (m % 24)
    lag_2d = lag_1d + 24
    lag_7d = lag_1d + 144  # 167 - (m % 24) -> exact same hour 7 days earlier (within 1 week)
    p1d = tr[np.maximum(0, indices - lag_1d)]
    p2d = tr[np.maximum(0, indices - lag_2d)]
    p7d = tr[np.maximum(0, indices - lag_7d)]

    target_t = times[indices] + float(m) * 3600.0
    thod = (target_t % 86400.0) / 3600.0
    tdow = (np.floor(target_t / 86400.0) + 3.0) % 7.0
    extra = np.column_stack(
        [
            p1d,
            p2d,
            p7d,
            0.5 * (p1d + p2d),
            np.sin(2.0 * np.pi * thod / 24.0),
            np.cos(2.0 * np.pi * thod / 24.0),
            np.sin(2.0 * np.pi * tdow / 7.0),
            np.cos(2.0 * np.pi * tdow / 7.0),
            (tdow >= 5.0).astype(np.float64),
        ]
    )
    return extra, p1d


class GBDTCarbonForecaster(BaseCarbonForecaster):
    """Causal 72-horizon XGBoost-style regularized GBDT carbon forecaster.

    Predicts the residual ``y(t_k + m) - persist_24h(t_k, m)`` for each future
    hour ``m = 0..71`` using strictly causal historical lags, rolling statistics,
    and target calendar features. Uses chronological internal early stopping
    strictly within ``< train_end_utc``.
    """

    name: str = "gbdt_xgb"

    def __init__(
        self,
        horizon_hours: int = FORECAST_HOURS,
        n_estimators: int = 80,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        reg_lambda: float = 8.0,
        min_child_weight: float = 12.0,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        internal_val_frac: float = 0.12,
        seed: int = 0,
    ):
        self.horizon_hours = int(horizon_hours)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.internal_val_frac = float(internal_val_frac)
        self.seed = int(seed)
        self.models: list[_XGBoostHistogramRegressor] = []
        self.train_end_utc: float = 0.0
        self.n_train_samples: int = 0

    def fit(self, carbon: Carbon, train_end_utc: float) -> "GBDTCarbonForecaster":
        grid = CausalHourlyGrid.from_carbon(carbon)
        self.train_end_utc = float(train_end_utc)
        # Strict zero-leakage anchor bounds:
        # 1) warmup >= 168h for 7-day causal lags (fallback to >= 24h on tiny synthetic traces)
        # 2) target end t_k + horizon_hours*3600 <= train_end_utc
        max_end = float(train_end_utc) - self.horizon_hours * 3600.0
        valid_end = np.where(grid.times <= max_end + 1e-6)[0]
        if valid_end.size == 0:
            raise ValueError("no training anchors satisfy t_k + H <= train_end_utc")
        max_idx = int(valid_end[-1])
        warmup = min(168, max(24, max_idx // 5))
        if max_idx - warmup < 24:
            warmup = min(24, max(1, max_idx // 4))
        anchors = np.arange(warmup, max_idx + 1, dtype=np.int64)
        self.n_train_samples = int(anchors.size)

        # Chronological internal split (strictly within < train_end_utc) for early stopping
        n_val = max(0, int(round(self.internal_val_frac * anchors.size)))
        if n_val >= 24 and anchors.size - n_val >= 48:
            tr_idx = anchors[:-n_val]
            va_idx = anchors[-n_val:]
        else:
            tr_idx = anchors
            va_idx = np.empty(0, dtype=np.int64)

        X_tr_base = _extract_anchor_base_features(grid, tr_idx)
        X_va_base = _extract_anchor_base_features(grid, va_idx) if va_idx.size else None

        self.models = []
        for m in range(self.horizon_hours):
            ext_tr, p1d_tr = _horizon_specific_features(grid, tr_idx, m)
            X_tr = np.hstack([X_tr_base, ext_tr])
            y_tr = grid.future_1h[tr_idx + m] - p1d_tr

            if va_idx.size and X_va_base is not None:
                ext_va, p1d_va = _horizon_specific_features(grid, va_idx, m)
                X_va = np.hstack([X_va_base, ext_va])
                y_va = grid.future_1h[va_idx + m] - p1d_va
            else:
                X_va = None
                y_va = None

            reg = _XGBoostHistogramRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                reg_lambda=self.reg_lambda,
                min_child_weight=self.min_child_weight,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                seed=self.seed + 1009 * m,
            )
            reg.fit(X_tr, y_tr, X_val=X_va, y_val=y_va, early_stopping_rounds=12)
            self.models.append(reg)
        return self

    def predict_batch_72h(
        self, grid: CausalHourlyGrid, anchor_indices: Sequence[int]
    ) -> np.ndarray:
        if not self.models:
            raise RuntimeError("GBDTCarbonForecaster must be fit() before prediction")
        idx_arr = np.asarray(anchor_indices, dtype=np.int64)
        X_base = _extract_anchor_base_features(grid, idx_arr)
        out = np.empty((idx_arr.size, self.horizon_hours), dtype=np.float64)
        for m, reg in enumerate(self.models):
            ext, p1d = _horizon_specific_features(grid, idx_arr, m)
            pred = p1d + reg.predict(np.hstack([X_base, ext]))
            out[:, m] = np.maximum(pred, 1.0)
        return out

    def predict_72h(self, grid: CausalHourlyGrid, anchor_idx: int) -> np.ndarray:
        return self.predict_batch_72h(grid, [int(anchor_idx)])[0]


class _Seq2HorizonLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, horizon_hours: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, horizon_hours),
        )

    def forward(self, seq: torch.Tensor, anchor_ctx: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(seq)
        h_last = out[:, -1, :]
        return self.head(torch.cat([h_last, anchor_ctx], dim=-1))


class LSTMCarbonForecaster(BaseCarbonForecaster):
    """Strictly causal PyTorch LSTM encoder predicting 72 future hourly CI residuals.

    Reads the past ``seq_len`` hours of standardized causal CI, 1h deltas, and
    cyclical calendar features ending at ``t_k``, and predicts the 72-hour
    residual over causal 24h diurnal persistence.
    """

    name: str = "lstm_seq72"

    def __init__(
        self,
        horizon_hours: int = FORECAST_HOURS,
        seq_len: int = 72,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 45,
        batch_size: int = 64,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        internal_val_frac: float = 0.12,
        seed: int = 0,
    ):
        self.horizon_hours = int(horizon_hours)
        self.seq_len = int(seq_len)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.internal_val_frac = float(internal_val_frac)
        self.seed = int(seed)
        self.net: _Seq2HorizonLSTM | None = None
        self.ci_mean: float = 250.0
        self.ci_std: float = 80.0
        self.train_end_utc: float = 0.0
        self.n_train_samples: int = 0

    def _build_sequences(
        self, grid: CausalHourlyGrid, anchor_indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build strictly causal ``(seq, anchor_ctx, persist_72h)`` arrays for anchors."""
        tr = grid.trailing_1h
        inst = grid.inst_ci
        times = grid.times
        L = self.seq_len
        n = anchor_indices.size

        hod_all = (times % 86400.0) / 3600.0
        dow_all = (np.floor(times / 86400.0) + 3.0) % 7.0
        sin_h = np.sin(2.0 * np.pi * hod_all / 24.0)
        cos_h = np.cos(2.0 * np.pi * hod_all / 24.0)
        sin_d = np.sin(2.0 * np.pi * dow_all / 7.0)
        cos_d = np.cos(2.0 * np.pi * dow_all / 7.0)

        norm_tr = (tr - self.ci_mean) / self.ci_std
        diff_tr = np.r_[0.0, np.diff(tr)] / self.ci_std

        seq = np.empty((n, L, 6), dtype=np.float32)
        ctx = np.empty((n, 6), dtype=np.float32)
        persist = np.empty((n, self.horizon_hours), dtype=np.float64)

        offsets = np.arange(-(L - 1), 1, dtype=np.int64)
        for i, idx in enumerate(anchor_indices):
            pos = np.maximum(0, int(idx) + offsets)
            seq[i, :, 0] = norm_tr[pos]
            seq[i, :, 1] = diff_tr[pos]
            seq[i, :, 2] = sin_h[pos]
            seq[i, :, 3] = cos_h[pos]
            seq[i, :, 4] = sin_d[pos]
            seq[i, :, 5] = cos_d[pos]

            ctx[i, 0] = float((inst[idx] - self.ci_mean) / self.ci_std)
            ctx[i, 1] = float(sin_h[idx])
            ctx[i, 2] = float(cos_h[idx])
            ctx[i, 3] = float(sin_d[idx])
            ctx[i, 4] = float(cos_d[idx])
            ctx[i, 5] = 1.0 if dow_all[idx] >= 5.0 else 0.0
            persist[i] = _causal_diurnal_persistence_72h(grid, int(idx), self.horizon_hours)
        return seq, ctx, persist

    def fit(self, carbon: Carbon, train_end_utc: float) -> "LSTMCarbonForecaster":
        grid = CausalHourlyGrid.from_carbon(carbon)
        self.train_end_utc = float(train_end_utc)
        max_end = float(train_end_utc) - self.horizon_hours * 3600.0
        valid_end = np.where(grid.times <= max_end + 1e-6)[0]
        if valid_end.size == 0:
            raise ValueError("no training anchors satisfy t_k + H <= train_end_utc")
        max_idx = int(valid_end[-1])
        warmup = min(self.seq_len, max(24, max_idx // 5))
        if max_idx - warmup < 16:
            warmup = max(1, max_idx // 4)
        anchors = np.arange(warmup, max_idx + 1, dtype=np.int64)
        self.n_train_samples = int(anchors.size)

        # Standardize strictly using causal pre-cutoff training region
        train_slice = grid.trailing_1h[: max_idx + 1]
        self.ci_mean = float(train_slice.mean())
        self.ci_std = max(float(train_slice.std()), 1.0)

        n_val = max(0, int(round(self.internal_val_frac * anchors.size)))
        if n_val >= 24 and anchors.size - n_val >= 48:
            tr_idx = anchors[:-n_val]
            va_idx = anchors[-n_val:]
        else:
            tr_idx = anchors
            va_idx = np.empty(0, dtype=np.int64)

        seq_tr, ctx_tr, pers_tr = self._build_sequences(grid, tr_idx)
        y_tr_abs = np.stack([grid.future_1h[i : i + self.horizon_hours] for i in tr_idx], axis=0)
        y_tr_res = ((y_tr_abs - pers_tr) / self.ci_std).astype(np.float32)

        if va_idx.size:
            seq_va, ctx_va, pers_va = self._build_sequences(grid, va_idx)
            y_va_abs = np.stack([grid.future_1h[i : i + self.horizon_hours] for i in va_idx], axis=0)
            y_va_res = ((y_va_abs - pers_va) / self.ci_std).astype(np.float32)
            t_seq_va = torch.from_numpy(seq_va)
            t_ctx_va = torch.from_numpy(ctx_va)
            t_y_va = torch.from_numpy(y_va_res)
        else:
            t_seq_va = t_ctx_va = t_y_va = None

        torch.manual_seed(self.seed)
        np_rng = np.random.default_rng(self.seed)
        net = _Seq2HorizonLSTM(
            input_dim=6,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            horizon_hours=self.horizon_hours,
            dropout=self.dropout,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
        loss_fn = nn.SmoothL1Loss(beta=0.5)

        t_seq_tr = torch.from_numpy(seq_tr)
        t_ctx_tr = torch.from_numpy(ctx_tr)
        t_y_tr = torch.from_numpy(y_tr_res)
        n_tr = len(tr_idx)

        best_val = float("inf")
        best_state: dict[str, torch.Tensor] | None = None

        for _ in range(self.epochs):
            net.train()
            perm = np_rng.permutation(n_tr)
            for s0 in range(0, n_tr, self.batch_size):
                b = perm[s0 : s0 + self.batch_size]
                opt.zero_grad()
                pred = net(t_seq_tr[b], t_ctx_tr[b])
                loss = loss_fn(pred, t_y_tr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            if t_seq_va is not None and t_ctx_va is not None and t_y_va is not None:
                net.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(net(t_seq_va, t_ctx_va), t_y_va).item())
                if val_loss < best_val - 1e-7:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net = net
        return self

    def predict_batch_72h(
        self, grid: CausalHourlyGrid, anchor_indices: Sequence[int]
    ) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("LSTMCarbonForecaster must be fit() before prediction")
        idx_arr = np.asarray(anchor_indices, dtype=np.int64)
        seq, ctx, persist = self._build_sequences(grid, idx_arr)
        self.net.eval()
        with torch.no_grad():
            res_norm = self.net(torch.from_numpy(seq), torch.from_numpy(ctx)).cpu().numpy()
        pred = persist + res_norm.astype(np.float64) * self.ci_std
        return np.maximum(pred, 1.0)

    def predict_72h(self, grid: CausalHourlyGrid, anchor_idx: int) -> np.ndarray:
        return self.predict_batch_72h(grid, [int(anchor_idx)])[0]


def _integrate_hourly_curve(
    anchor_utc: float,
    hourly_vals: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> np.ndarray:
    """Integrate piecewise-constant 1h forecast ``hourly_vals`` over ``[starts, ends]`` in hours.

    If an interval extends beyond ``anchor_utc + H*3600``, wraps the last 24h
    predicted diurnal cycle (matching ``Carbon`` wrap semantics).
    """
    H = hourly_vals.size
    step = 3600.0
    prefix = np.r_[0.0, np.cumsum(hourly_vals * step)]
    wrap_bins = min(24, H)
    wrap_start_idx = H - wrap_bins
    wrap_dur = wrap_bins * step
    wrap_integral = float(prefix[-1] - prefix[wrap_start_idx])
    end_t = anchor_utc + H * step

    def _prim(t_arr: np.ndarray) -> np.ndarray:
        rel = np.maximum(0.0, t_arr - anchor_utc)
        out = np.empty_like(rel, dtype=np.float64)
        in_rng = (anchor_utc + rel) <= end_t
        if in_rng.any():
            r_in = rel[in_rng]
            idx = np.minimum((r_in // step).astype(np.int64), H - 1)
            out[in_rng] = prefix[idx] + hourly_vals[idx] * (r_in - idx * step)
        if (~in_rng).any():
            excess = (anchor_utc + rel[~in_rng]) - end_t
            cycles = np.floor(excess / wrap_dur)
            rem = excess - cycles * wrap_dur
            r_map = wrap_start_idx * step + rem
            idx = np.minimum((r_map // step).astype(np.int64), H - 1)
            part = prefix[idx] + hourly_vals[idx] * (r_map - idx * step) - prefix[wrap_start_idx]
            out[~in_rng] = prefix[-1] + cycles * wrap_integral + part
        return out

    return (_prim(ends) - _prim(starts)) / 3600.0


def build_predicted_window_table(
    forecaster: BaseCarbonForecaster,
    carbon: Carbon,
    jobs: Sequence,
    defer_horizons: Sequence[float],
    grid: CausalHourlyGrid | None = None,
) -> np.ndarray:
    """Build ``(len(jobs), 1 + len(defer_horizons))`` forecast table ``[base_mean, delta_h...]``.

    - For ``OracleCarbonForecaster``, returns exact ground-truth ``Carbon`` window
      integrals matching ``SchedulingEnv._build_window_forecast_table()`` bit-for-bit.
    - For causal forecasters (``Persistence``, ``GBDT``, ``LSTM``), anchors each
      job at ``floor(submit / 3600) * 3600`` (strictly ``<= submit``) so at most
      24 forecast evaluations run per day, then integrates each job's exact
      ``[submit + h, submit + h + runtime]`` interval over the 72h predicted curve.
    """
    n = len(jobs)
    nh = len(defer_horizons)
    starts = np.array([j.request.submit for j in jobs], dtype=np.float64)
    runtimes = np.array([j.runtime for j in jobs], dtype=np.float64)
    hours = np.maximum(runtimes / 3600.0, 1e-9)

    if isinstance(forecaster, OracleCarbonForecaster):
        base_mean = carbon.integrate_hours(starts, starts + runtimes, allow_wrap=True) / hours
        denom = np.maximum(base_mean, 1.0)
        out = np.empty((n, 1 + nh), dtype=np.float32)
        out[:, 0] = base_mean.astype(np.float32)
        for idx, h in enumerate(defer_horizons):
            fut_mean = (
                carbon.integrate_hours(starts + h, starts + h + runtimes, allow_wrap=True) / hours
            )
            out[:, 1 + idx] = ((fut_mean - base_mean) / denom).astype(np.float32)
        return out

    g = grid if grid is not None else CausalHourlyGrid.from_carbon(carbon)
    anchor_indices = np.array([g.index_at_or_before(float(t)) for t in starts], dtype=np.int64)
    uniq_anchors, inv = np.unique(anchor_indices, return_inverse=True)
    curves = forecaster.predict_batch_72h(g, uniq_anchors.tolist())  # (U, 72)

    out = np.empty((n, 1 + nh), dtype=np.float32)
    for u_i, a_idx in enumerate(uniq_anchors):
        mask = inv == u_i
        st_u = starts[mask]
        rt_u = runtimes[mask]
        hr_u = hours[mask]
        anchor_t = float(g.times[a_idx])
        curve = curves[u_i]
        base_m = _integrate_hourly_curve(anchor_t, curve, st_u, st_u + rt_u) / hr_u
        denom = np.maximum(base_m, 1.0)
        out[mask, 0] = base_m.astype(np.float32)
        for h_i, h in enumerate(defer_horizons):
            fut_m = _integrate_hourly_curve(anchor_t, curve, st_u + h, st_u + h + rt_u) / hr_u
            out[mask, 1 + h_i] = ((fut_m - base_m) / denom).astype(np.float32)
    return out


def evaluate_forecaster_accuracy(
    forecaster: BaseCarbonForecaster,
    carbon: Carbon,
    eval_days: Sequence[str],
    horizons_hours: Sequence[int] = DEFAULT_HORIZONS_HOURS,
    grid: CausalHourlyGrid | None = None,
) -> dict:
    """Evaluate causal forecast accuracy on hourly anchors across ``eval_days``."""
    g = grid if grid is not None else CausalHourlyGrid.from_carbon(carbon)
    anchors: list[int] = []
    for day in eval_days:
        t0 = timestamp(day)
        t1 = t0 + 86400.0
        idxs = np.where((g.times >= t0 - 1e-6) & (g.times < t1 - 1e-6))[0]
        anchors.extend(int(i) for i in idxs)
    if not anchors:
        raise ValueError("no hourly anchors found for eval_days")

    anchor_arr = np.asarray(anchors, dtype=np.int64)
    preds = forecaster.predict_batch_72h(g, anchor_arr.tolist())  # (N, 72)
    oracle = OracleCarbonForecaster().predict_batch_72h(g, anchor_arr.tolist())

    per_horizon: dict[str, dict] = {}
    for h in horizons_hours:
        p_h = preds[:, h]
        y_h = oracle[:, h]
        err = p_h - y_h
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err * err)))
        mape = float(np.mean(np.abs(err) / np.maximum(y_h, 1.0)) * 100.0)
        per_horizon[f"{h}h"] = dict(mae_g=mae, rmse_g=rmse, mape_pct=mape)

    # Overall 1h..48h average error
    err_48 = preds[:, 1:49] - oracle[:, 1:49]
    overall_mae = float(np.mean(np.abs(err_48)))
    overall_rmse = float(np.sqrt(np.mean(err_48 * err_48)))
    overall_mape = float(np.mean(np.abs(err_48) / np.maximum(oracle[:, 1:49], 1.0)) * 100.0)

    # Decision-level argmin quality across {0, 1, 3, 6, 12, 24, 36, 48}h (4h job window proxy)
    cand_h = [0] + list(horizons_hours)
    n = len(anchor_arr)
    true_win = np.empty((n, len(cand_h)), dtype=np.float64)
    pred_win = np.empty((n, len(cand_h)), dtype=np.float64)
    for ci, h in enumerate(cand_h):
        true_win[:, ci] = oracle[:, h : h + 4].mean(axis=1)
        pred_win[:, ci] = preds[:, h : h + 4].mean(axis=1)

    true_best = np.argmin(true_win, axis=1)
    pred_best = np.argmin(pred_win, axis=1)
    rows = np.arange(n)
    true_now = true_win[:, 0]
    oracle_ci = true_win[rows, true_best]
    chosen_true_ci = true_win[rows, pred_best]
    oracle_saving_pct = float(np.mean((true_now - oracle_ci) / np.maximum(true_now, 1.0)) * 100.0)
    achieved_saving_pct = float(np.mean((true_now - chosen_true_ci) / np.maximum(true_now, 1.0)) * 100.0)
    within_5pct = float(
        np.mean((chosen_true_ci - oracle_ci) / np.maximum(oracle_ci, 1.0) <= 0.05) * 100.0
    )

    return dict(
        forecaster=forecaster.name,
        n_anchors=int(n),
        overall_48h=dict(mae_g=overall_mae, rmse_g=overall_rmse, mape_pct=overall_mape),
        per_horizon=per_horizon,
        argmin_4h_window=dict(
            exact_match_pct=float(np.mean(pred_best == true_best) * 100.0),
            within_5pct_of_oracle_pct=within_5pct,
            oracle_mean_ci_drop_pct=oracle_saving_pct,
            achieved_mean_ci_drop_pct=achieved_saving_pct,
            capture_ratio_pct=float(100.0 * achieved_saving_pct / max(oracle_saving_pct, 1e-9)),
        ),
    )


def eval_exp10_with_forecaster(
    sched,
    base_env: SchedulingEnv,
    forecaster: BaseCarbonForecaster,
    policy_specs: Sequence[tuple[str, str, Sequence[float], Sequence[float], float]],
    grid: CausalHourlyGrid | None = None,
) -> dict[str, SchedulingEnv]:
    """Evaluate Exp10 policies under a causal forecaster while billing true CO2.

    Patches ONLY ``clone._window_forecast`` with strictly causal predicted window
    CI values so observations ``obs[11..18]`` use forecasted CI (preserving exact
    causal future occupancy), while ``clone.carbon`` remains ground truth so all
    CO2 billing and ``verify=True`` checks are 100% exact.
    """
    pred_table = build_predicted_window_table(
        forecaster, base_env.carbon, base_env.jobs, base_env._forecast_horizons, grid=grid
    )
    k_pol = len(policy_specs)
    envs: list[SchedulingEnv] = []
    for _ in range(k_pol):
        c = base_env.clone_empty(record_assignments=True)
        c._window_forecast = pred_table
        c._cached_obs_key = None
        c._cached_obs = None
        envs.append(c)

    jobs = envs[0].jobs
    n_jobs = len(jobs)
    state_dim = envs[0].state_dim
    n_agents = len(sched.agents)

    use_running = [a.q_stats.count >= 2 and a.q_stats.std > 1e-8 for a in sched.agents]
    q_means = np.array([a.q_stats.mean for a in sched.agents], dtype=np.float64)
    q_stds = np.array([max(a.q_stats.std, 1e-6) for a in sched.agents], dtype=np.float64)
    obs_buf = np.empty((k_pol, state_dim), dtype=np.float32)
    w_mat = np.empty((k_pol, n_agents), dtype=np.float64)

    parsed = []
    for name, mode, wlo_l, whi_l, thr in policy_specs:
        wlo = np.array(wlo_l, dtype=np.float64)
        wlo = wlo / wlo.sum()
        whi = np.array(whi_l, dtype=np.float64)
        whi = whi / whi.sum()
        parsed.append((name, mode, wlo, whi, float(thr)))

    with torch.no_grad():
        for j_idx in range(n_jobs):
            job = jobs[j_idx]
            gh = float(job.gpus) * (float(job.runtime) / 3600.0)
            mask = envs[0].mask()
            for k, (env, (_, mode, wlo, whi, thr)) in enumerate(zip(envs, parsed)):
                obs_buf[k] = env.observation()
                if mode == "static":
                    w_mat[k] = whi
                elif mode == "step_gh":
                    w_mat[k] = whi if gh >= thr else wlo
                else:
                    raise ValueError(f"Unknown policy mode: {mode}")

            x = torch.from_numpy(obs_buf).to(sched.device)
            x_exp = x.unsqueeze(0).expand(n_agents, k_pol, state_dim)
            raw_q = sched._batched_net(x_exp).cpu().numpy().astype(np.float64)

            z_q = np.empty_like(raw_q)
            for n in range(n_agents):
                if use_running[n]:
                    z_q[n] = (raw_q[n] - q_means[n]) / q_stds[n]
                else:
                    norms = np.linalg.norm(raw_q[n][:, mask], axis=1, keepdims=True)
                    z_q[n] = np.where(norms > 1e-8, raw_q[n] / np.maximum(norms, 1e-8), 0.0)

            scores = np.einsum("kn,nkj->kj", w_mat, z_q)
            scores[:, ~mask] = -np.inf
            actions = scores.argmax(axis=1)
            for k, env in enumerate(envs):
                env.step(int(actions[k]))

    return {spec[0]: env for spec, env in zip(policy_specs, envs)}


def eval_filter_score_with_forecaster(
    base_env: SchedulingEnv,
    config: FilterScoreConfig,
    forecaster: BaseCarbonForecaster,
    grid: CausalHourlyGrid | None = None,
) -> SchedulingEnv:
    """Evaluate a (spatio-temporal) K8s Filter-Score policy under a causal forecaster."""
    pred_table = build_predicted_window_table(
        forecaster, base_env.carbon, base_env.jobs, base_env._forecast_horizons, grid=grid
    )
    env = base_env.clone_empty(record_assignments=True)
    env._window_forecast = pred_table
    env._cached_obs_key = None
    env._cached_obs = None
    policy = FilterScorePolicy(config)
    while True:
        action = policy.act(env)
        _, _, done, truncated, _ = env.step(action)
        if truncated:
            raise RuntimeError("environment truncated unexpectedly during Filter-Score rollout")
        if done:
            break
    return env


def eval_carbon_easy_with_forecaster(
    base_env: SchedulingEnv,
    forecaster: BaseCarbonForecaster,
    hold_threshold_gh: float = 16.0,
    hold_cap_hours: float = 48.0,
    lookahead_horizons: tuple[float, ...] = (
        3600.0,
        10800.0,
        21600.0,
        43200.0,
        86400.0,
        129600.0,
        172800.0,
    ),
    min_hold_runtime: float = 300.0,
    cleanest_vc_first: bool = True,
    grid: CausalHourlyGrid | None = None,
) -> SchedulingEnv:
    """Run Carbon-Aware EASY choosing holds via ``forecaster`` and billing on true ``carbon``.

    Matches ``src.evaluate.run_queue_baseline(..., kind='carbon_easy')`` identically
    when given ``OracleCarbonForecaster()``, and verifies non-overlapping slots with
    ``env.verify_schedule(check_fifo=False)``.
    """
    env = base_env.clone_empty(record_assignments=True)
    jobs = env.jobs
    n_jobs = len(jobs)
    num_vcs = env.num_vcs
    vc_caps = [int(c) for c in env.vc_capacities]

    vc_order = (
        sorted(range(num_vcs), key=lambda v: (float(env.factors[v]), v))
        if cleanest_vc_first
        else list(range(num_vcs))
    )
    cap_s = max(0.0, float(hold_cap_hours) * 3600.0)
    horizons_pos = tuple(float(h) for h in lookahead_horizons if 0.0 < float(h) <= cap_s + 1e-9)
    cand_horizons = (0.0,) + horizons_pos

    # Precompute causal forecasted relative deltas for all jobs at submission
    pred_table = (
        build_predicted_window_table(forecaster, env.carbon, jobs, horizons_pos, grid=grid)
        if horizons_pos
        else None
    )

    free_slots: list[list[int]] = [[] for _ in range(num_vcs)]
    completions: list[tuple[float, int, tuple[int, ...]]] = []
    vc_busy: list[dict[float, int]] = [{} for _ in range(num_vcs)]
    for vc in range(num_vcs):
        by_end: dict[float, list[int]] = {}
        for slot_idx, rel_end in enumerate(env._initial_releases[vc]):
            rel_f = float(rel_end)
            if rel_f <= env.start:
                free_slots[vc].append(slot_idx)
            else:
                by_end.setdefault(rel_f, []).append(slot_idx)
        for end_t, slots in by_end.items():
            heapq.heappush(completions, (end_t, vc, tuple(slots)))
            vc_busy[vc][end_t] = vc_busy[vc].get(end_t, 0) + len(slots)

    def _pick_idle_vc(demand: int) -> int | None:
        for vc in vc_order:
            if len(free_slots[vc]) >= demand:
                return vc
        return None

    def _shadow_reservation(head_gpus: int) -> tuple[int, float, int]:
        best_vc = -1
        best_t = float("inf")
        best_extra = 0
        for vc in vc_order:
            if vc_caps[vc] < head_gpus:
                continue
            acc = len(free_slots[vc])
            if acc >= head_gpus:
                return vc, -1.0, acc - head_gpus
            t_res = float("inf")
            for end_t in sorted(vc_busy[vc]):
                acc += vc_busy[vc][end_t]
                if acc >= head_gpus:
                    t_res = end_t
                    break
            if t_res < best_t - 1e-9:
                best_vc = vc
                best_t = t_res
                best_extra = acc - head_gpus
        if best_vc < 0 or not np.isfinite(best_t):
            raise RuntimeError(f"could not compute shadow reservation for {head_gpus} GPUs")
        return best_vc, best_t, best_extra

    def _pick_carbon_hold(j_idx: int, job) -> float:
        if pred_table is None or len(cand_horizons) <= 1:
            return 0.0
        if job.runtime < min_hold_runtime:
            return 0.0
        gh = float(job.gpus) * (float(job.runtime) / 3600.0)
        if gh < hold_threshold_gh:
            return 0.0
        # Compare [0.0, delta_h0, delta_h1, ...]: argmin selects horizon with lowest forecasted CI
        deltas = pred_table[j_idx, 1:]
        best_h_pos = int(np.argmin(deltas))
        if float(deltas[best_h_pos]) < 0.0:
            return cand_horizons[1 + best_h_pos]
        return 0.0

    def _start_job(job, vc: int, start_t: float) -> None:
        req, out = job.request, job.outcome
        end_t = start_t + job.runtime
        chosen = [free_slots[vc].pop() for _ in range(job.gpus)]
        heapq.heappush(completions, (end_t, vc, tuple(chosen)))
        vc_busy[vc][end_t] = vc_busy[vc].get(end_t, 0) + job.gpus

        if end_t > env.carbon.end:
            env.carbon_extrapolated = True

        env.routes[req.job_id] = vc
        env.starts[req.job_id] = start_t
        env.ends[req.job_id] = end_t
        wait_s = max(0.0, start_t - req.submit)
        env.waits[req.job_id] = wait_s

        if env.record_assignments:
            slot_nodes_vc = env.slot_nodes[vc]
            env.assignments[req.job_id] = [
                (int(slot_nodes_vc[s]), int(s % env.gpus_per_node), start_t, end_t)
                for s in chosen
            ]
            env.vc_slot_assignments[req.job_id] = [
                (vc, int(s), start_t, end_t) for s in chosen
            ]

        j_t = actual_running_time(wait_s, job.runtime)
        r_qos = qos_reward(job.runtime, j_t)
        if env.power_mode == "trace" and out.edges is not None and out.watts is not None:
            energy_kwh, base_kg = profile_cost(
                out,
                env.carbon,
                start_t,
                allow_wrap=env.allow_carbon_wrap,
                pue=env.pue,
            )
            r_ce = base_kg * 1000.0 * float(env.factors[vc])
        else:
            starts_arr = np.full(job.gpus, start_t, dtype=np.float64)
            ends_arr = np.full(job.gpus, end_t, dtype=np.float64)
            energy_kwh, base_g = gpu_branch_cost(
                starts_arr,
                ends_arr,
                env.carbon,
                env.gpu_power_watts,
                allow_wrap=env.allow_carbon_wrap,
                pue=env.pue,
            )
            r_ce = base_g * float(env.factors[vc])

        env.job_energy_kwh[req.job_id] = energy_kwh
        env.job_carbon_g[req.job_id] = r_ce
        env.job_qos[req.job_id] = r_qos
        env.job_vector_rewards.append([scaled_carbon_reward(r_ce), scaled_qos_reward(r_qos)])
        env.cohort_energy_kwh += energy_kwh
        env.cohort_carbon_g += r_ce
        env.action_counts[vc] += 1

    arr_idx = 0
    fifo_queue: list = []
    held_heap: list[tuple[float, float, int, object]] = []

    while arr_idx < n_jobs or fifo_queue or held_heap:
        next_arr = jobs[arr_idx].submit if arr_idx < n_jobs else float("inf")
        next_rel = held_heap[0][0] if held_heap else float("inf")
        next_comp = completions[0][0] if completions else float("inf")
        now = min(next_arr, next_rel, next_comp) if fifo_queue else min(next_arr, next_rel)

        while completions and completions[0][0] <= now:
            end_t, vc, slots = heapq.heappop(completions)
            free_slots[vc].extend(slots)
            rem = vc_busy[vc].get(end_t, 0) - len(slots)
            if rem <= 0:
                vc_busy[vc].pop(end_t, None)
            else:
                vc_busy[vc][end_t] = rem

        while arr_idx < n_jobs and jobs[arr_idx].submit <= now:
            j = jobs[arr_idx]
            hold_s = _pick_carbon_hold(arr_idx, j)
            if hold_s > 0.0:
                env.defer_counts[j.job_id] = 1
                env.total_defer_actions += 1
                heapq.heappush(held_heap, (j.submit + hold_s, j.submit, j.job_id, j))
            else:
                fifo_queue.append(j)
            arr_idx += 1

        while held_heap and held_heap[0][0] <= now:
            _, _, _, j = heapq.heappop(held_heap)
            fifo_queue.append(j)

        while fifo_queue:
            head = fifo_queue[0]
            vc = _pick_idle_vc(head.gpus)
            if vc is None:
                break
            fifo_queue.pop(0)
            _start_job(head, vc, now)

        if len(fifo_queue) > 1 and max(len(s) for s in free_slots) > 0:
            head = fifo_queue[0]
            vc_res, t_res, extra_res = _shadow_reservation(head.gpus)
            i = 1
            while i < len(fifo_queue):
                if max(len(s) for s in free_slots) == 0:
                    break
                cand = fifo_queue[i]
                chosen_vc = None
                for vc in vc_order:
                    avail = len(free_slots[vc])
                    if avail < cand.gpus:
                        continue
                    if vc != vc_res:
                        chosen_vc = vc
                        break
                    if now + cand.runtime <= t_res + 1e-9 or cand.gpus <= extra_res:
                        chosen_vc = vc
                        if now + cand.runtime > t_res + 1e-9:
                            extra_res -= cand.gpus
                        break
                if chosen_vc is not None:
                    fifo_queue.pop(i)
                    _start_job(cand, chosen_vc, now)
                else:
                    i += 1

    env.cursor = n_jobs
    env.steps = n_jobs
    env.verify_schedule(check_fifo=False)
    return env
