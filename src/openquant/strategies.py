"""Ready-to-use quantitative strategy builders combining factors, AI alpha, optimizers, and regimes."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from openquant.alpha import RidgeAlphaModel, signal_to_weights
from openquant.data import MarketData, simple_returns
from openquant.features import (
    build_feature_matrix,
    fixed_horizon_labels,
    mean_reversion_zscore,
    momentum,
)
from openquant.portfolio import (
    equal_weight,
    hierarchical_risk_parity,
    ledoit_wolf_shrinkage,
    mean_variance_optimize,
    minimum_variance,
    risk_parity,
)
from openquant.risk import GaussianHMM

WeightFn = Callable[[int, MarketData, np.ndarray], np.ndarray]


def equal_weight_strategy() -> WeightFn:
    """1/N periodically rebalanced benchmark strategy."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        return equal_weight(market.n_assets)
    return _fn


def momentum_strategy(lookback: int = 60, top_k: int | None = None) -> WeightFn:
    """Cross-sectional momentum selecting top-performing assets."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        mom = momentum(market.close[: t + 1], lookback=lookback)[-1]
        return signal_to_weights(mom, mode="top_k", top_k=top_k)
    return _fn


def mean_reversion_strategy(window: int = 20) -> WeightFn:
    """Short-term contrarian mean-reversion tilted long-only strategy."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        sig = mean_reversion_zscore(market.close[: t + 1], window=window)[-1]
        return signal_to_weights(sig, mode="long_only")
    return _fn


def risk_parity_strategy(cov_window: int = 60) -> WeightFn:
    """Equal Risk Contribution (Risk Parity) using Ledoit-Wolf regularized covariance."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        start = max(0, t - cov_window)
        rets = simple_returns(market.close[start : t + 1])
        cov, _ = ledoit_wolf_shrinkage(rets)
        return risk_parity(cov)
    return _fn


def hrp_strategy(cov_window: int = 60) -> WeightFn:
    """Hierarchical Risk Parity (HRP) strategy using Ledoit-Wolf shrinkage covariance."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        start = max(0, t - cov_window)
        rets = simple_returns(market.close[start : t + 1])
        cov, _ = ledoit_wolf_shrinkage(rets)
        return hierarchical_risk_parity(cov)
    return _fn


def min_variance_strategy(cov_window: int = 60, max_weight: float = 0.4) -> WeightFn:
    """Box-constrained Global Minimum Variance strategy."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        start = max(0, t - cov_window)
        rets = simple_returns(market.close[start : t + 1])
        cov, _ = ledoit_wolf_shrinkage(rets)
        return minimum_variance(cov, max_weight=max_weight)
    return _fn


def ai_alpha_mvo_strategy(
    train_window: int = 120,
    horizon: int = 5,
    risk_aversion: float = 4.0,
    max_weight: float = 0.4,
    turnover_penalty: float = 0.05,
) -> WeightFn:
    """AI-Driven Alpha + Mean-Variance Optimization strategy (strictly causal walk-forward).

    At each rebalance date `t`:
      1. Builds strictly causal technical/momentum/volatility features up to `t`.
      2. Trains a regularized Ridge alpha model on purged past window `[t-train_window, t-horizon]`.
      3. Predicts expected forward returns at `t` and blends into turnover-penalized MVO with
         Ledoit-Wolf regularized covariance.
    """
    cache: dict[str, object] = {}

    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        if "features" not in cache:
            feats, _ = build_feature_matrix(market)
            fwd = fixed_horizon_labels(market.close, horizon=horizon, mode="return")
            cache["features"] = feats
            cache["fwd"] = fwd

        feats = cache["features"]
        fwd = cache["fwd"]
        assert isinstance(feats, np.ndarray) and isinstance(fwd, np.ndarray)

        tr_end = max(0, t - horizon)
        tr_start = max(0, tr_end - train_window)
        X_tr = feats[tr_start:tr_end].reshape(-1, feats.shape[2])
        y_tr = fwd[tr_start:tr_end].reshape(-1)
        valid = (~np.isnan(y_tr)) & (~np.any(np.isnan(X_tr), axis=1))

        cov_start = max(0, t - 60)
        cov, _ = ledoit_wolf_shrinkage(simple_returns(market.close[cov_start : t + 1]))

        if int(valid.sum()) < 40:
            return risk_parity(cov)

        model = RidgeAlphaModel(alpha=10.0).fit(X_tr[valid], y_tr[valid])
        X_now = np.nan_to_num(feats[t], nan=0.0)
        mu_pred = model.predict(X_now) * (252.0 / horizon)  # annualize expected alpha

        prev = current_w if np.sum(np.abs(current_w)) > 0 else None
        return mean_variance_optimize(
            expected_returns=mu_pred,
            cov=cov,
            risk_aversion=risk_aversion,
            min_weight=0.0,
            max_weight=max_weight,
            prev_weights=prev,
            turnover_penalty=turnover_penalty,
        )

    return _fn


def regime_adaptive_strategy(cov_window: int = 90) -> WeightFn:
    """HMM Regime-Adaptive strategy: Momentum+MVO in Calm regimes, Risk Parity / MinVar in Crisis."""
    def _fn(t: int, market: MarketData, current_w: np.ndarray) -> np.ndarray:
        start = max(0, t - cov_window)
        rets = simple_returns(market.close[start : t + 1])
        cov, _ = ledoit_wolf_shrinkage(rets)
        mkt_ret = np.mean(rets, axis=1)

        regime = 1
        if len(mkt_ret) >= 60:
            try:
                hmm = GaussianHMM(n_states=3, max_iter=25).fit(mkt_ret)
                regime = int(hmm.predict(mkt_ret)[-1])
            except ValueError:
                regime = 1

        if regime == 0:  # Calm / Bull: tilt toward momentum
            mom = momentum(market.close[: t + 1], lookback=40)[-1]
            mu = np.nan_to_num(mom, nan=0.0) * (252.0 / 40.0)
            return mean_variance_optimize(mu, cov, risk_aversion=2.5, max_weight=0.35)
        elif regime == 2:  # Crisis / High-Vol: defensive Global Minimum Variance
            return minimum_variance(cov, max_weight=0.40)
        else:  # Normal / Sideways: Risk Parity
            return risk_parity(cov)

    return _fn


STRATEGY_REGISTRY: dict[str, Callable[[], WeightFn]] = {
    "equal_weight": equal_weight_strategy,
    "momentum": momentum_strategy,
    "mean_reversion": mean_reversion_strategy,
    "risk_parity": risk_parity_strategy,
    "hrp": hrp_strategy,
    "min_variance": min_variance_strategy,
    "ai_alpha_mvo": ai_alpha_mvo_strategy,
    "regime_adaptive": regime_adaptive_strategy,
}
