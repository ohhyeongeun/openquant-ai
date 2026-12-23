"""Backtesting engine, walk-forward validation, statistical significance, attribution, and XAI."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from openquant.alpha import walk_forward_splits
from openquant.data import MarketData, simple_returns
from openquant.risk import expected_shortfall, historical_var


@dataclass
class BacktestConfig:
    """Configuration for realistic transaction-cost-aware portfolio backtesting."""

    initial_capital: float = 100_000.0
    commission_bps: float = 5.0
    slippage_bps: float = 3.0
    rebalance_every: int = 5
    max_drawdown_stop: float | None = None  # e.g. 0.20 cuts exposure in half beyond 20% DD
    risk_free_rate: float = 0.02
    annualize: int = 252


@dataclass
class BacktestResult:
    """Container for backtest trajectory, weights, turnover, costs, and performance metrics."""

    dates: list[str]
    symbols: list[str]
    equity_curve: np.ndarray
    returns: np.ndarray
    weights_history: np.ndarray
    turnover: np.ndarray
    costs: np.ndarray
    metrics: dict[str, float] = field(default_factory=dict)


class Backtester:
    """Transaction-cost, slippage, and drawdown-control-aware portfolio backtester.

    Strategies are supplied as a callable `weight_fn(t, market, current_weights) -> target_weights`
    evaluated only on information strictly up to time `t` (preventing lookahead bias).
    """

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        market: MarketData,
        weight_fn: Callable[[int, MarketData, np.ndarray], np.ndarray],
        warmup: int = 60,
        benchmark_returns: np.ndarray | None = None,
    ) -> BacktestResult:
        prices = market.close
        t_len, n_assets = prices.shape
        if t_len <= warmup + 2:
            raise ValueError(f"MarketData too short ({t_len}) for warmup ({warmup}).")

        asset_ret = simple_returns(prices)  # shape (T-1, N); asset_ret[t] is return from t -> t+1
        cost_rate = (self.config.commission_bps + self.config.slippage_bps) / 10_000.0

        n_steps = t_len - 1 - warmup
        equity = np.zeros(n_steps + 1, dtype=float)
        equity[0] = self.config.initial_capital
        port_ret = np.zeros(n_steps, dtype=float)
        weights_hist = np.zeros((n_steps, n_assets), dtype=float)
        turnover_hist = np.zeros(n_steps, dtype=float)
        cost_hist = np.zeros(n_steps, dtype=float)

        current_w = np.zeros(n_assets, dtype=float)
        peak_equity = equity[0]

        for step in range(n_steps):
            t = warmup + step
            if step % self.config.rebalance_every == 0:
                target_w = np.asarray(weight_fn(t, market, current_w), dtype=float)
                target_w = np.nan_to_num(target_w, nan=0.0)
                # Drawdown circuit breaker
                if self.config.max_drawdown_stop is not None:
                    cur_dd = 1.0 - equity[step] / max(peak_equity, 1e-12)
                    if cur_dd >= self.config.max_drawdown_stop:
                        target_w = target_w * 0.5
                to = float(np.sum(np.abs(target_w - current_w)))
                tc = to * cost_rate
                current_w = target_w.copy()
            else:
                to = 0.0
                tc = 0.0

            gross_r = float(np.dot(current_w, asset_ret[t]))
            net_r = gross_r - tc
            port_ret[step] = net_r
            equity[step + 1] = equity[step] * (1.0 + net_r)
            peak_equity = max(peak_equity, equity[step + 1])

            weights_hist[step] = current_w
            turnover_hist[step] = to
            cost_hist[step] = tc * equity[step]

            # Drift weights by realized asset returns
            denom = 1.0 + gross_r
            if abs(denom) > 1e-8:
                current_w = current_w * (1.0 + asset_ret[t]) / denom

        bm_slice = None
        if benchmark_returns is not None:
            bm = np.asarray(benchmark_returns, dtype=float)
            bm_slice = bm[warmup : warmup + n_steps] if len(bm) >= warmup + n_steps else bm[:n_steps]

        metrics = compute_metrics(
            port_ret,
            benchmark_returns=bm_slice,
            risk_free_rate=self.config.risk_free_rate,
            annualize=self.config.annualize,
            turnover=turnover_hist,
            total_cost=float(np.sum(cost_hist)),
            initial_capital=self.config.initial_capital,
        )
        return BacktestResult(
            dates=market.dates[warmup + 1 : warmup + 1 + n_steps],
            symbols=list(market.symbols),
            equity_curve=equity,
            returns=port_ret,
            weights_history=weights_hist,
            turnover=turnover_hist,
            costs=cost_hist,
            metrics=metrics,
        )


class WalkForwardValidator:
    """Out-of-sample Walk-Forward training & evaluation loop for cross-sectional AI alpha models."""

    def __init__(
        self,
        model_factory: Callable[[], object],
        train_window: int = 252,
        test_window: int = 63,
        expanding: bool = False,
        purge: int = 5,
    ) -> None:
        self.model_factory = model_factory
        self.train_window = int(train_window)
        self.test_window = int(test_window)
        self.expanding = bool(expanding)
        self.purge = int(purge)

    def run(
        self, feature_tensor: np.ndarray, forward_returns: np.ndarray
    ) -> tuple[np.ndarray, list[dict[str, float]]]:
        """Train on each walk-forward window and produce strictly out-of-sample alpha predictions (T, N)."""
        t_len, n_assets, n_feat = feature_tensor.shape
        oos_preds = np.full((t_len, n_assets), np.nan, dtype=float)
        fold_stats: list[dict[str, float]] = []

        for fold_id, (tr_idx, te_idx) in enumerate(
            walk_forward_splits(
                t_len,
                train_size=self.train_window,
                test_size=self.test_window,
                expanding=self.expanding,
            )
        ):
            # Purge trailing bars of train window to prevent overlap with forward return horizon
            if len(tr_idx) > self.purge:
                tr_idx = tr_idx[: -self.purge]

            X_tr = feature_tensor[tr_idx].reshape(-1, n_feat)
            y_tr = forward_returns[tr_idx].reshape(-1)
            valid_tr = (~np.isnan(y_tr)) & (~np.any(np.isnan(X_tr), axis=1))
            if int(valid_tr.sum()) < 30:
                continue

            model = self.model_factory()
            model.fit(X_tr[valid_tr], y_tr[valid_tr])

            X_te = feature_tensor[te_idx].reshape(-1, n_feat)
            valid_te = ~np.any(np.isnan(X_te), axis=1)
            preds_flat = np.full(X_te.shape[0], np.nan, dtype=float)
            if int(valid_te.sum()) > 0:
                preds_flat[valid_te] = model.predict(X_te[valid_te])
            preds_panel = preds_flat.reshape(len(te_idx), n_assets)
            oos_preds[te_idx] = preds_panel

            # Compute fold IC
            y_te = forward_returns[te_idx]
            mask = (~np.isnan(preds_panel)) & (~np.isnan(y_te))
            corr = (
                float(np.corrcoef(preds_panel[mask], y_te[mask])[0, 1])
                if int(mask.sum()) > 5 and np.std(preds_panel[mask]) > 1e-12
                else 0.0
            )
            fold_stats.append(
                {
                    "fold": float(fold_id + 1),
                    "train_bars": float(len(tr_idx)),
                    "test_bars": float(len(te_idx)),
                    "oos_corr": round(corr, 4),
                }
            )

        return oos_preds, fold_stats


def compute_metrics(
    returns: np.ndarray,
    benchmark_returns: np.ndarray | None = None,
    risk_free_rate: float = 0.02,
    annualize: int = 252,
    turnover: np.ndarray | None = None,
    total_cost: float = 0.0,
    initial_capital: float = 100_000.0,
) -> dict[str, float]:
    """Compute comprehensive quantitative performance & risk-adjusted evaluation metrics."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)
    if n == 0:
        return {}

    cum = np.cumprod(1.0 + r)
    total_ret = float(cum[-1] - 1.0)
    years = max(n / annualize, 1e-6)
    cagr = float((max(cum[-1], 1e-12)) ** (1.0 / years) - 1.0)

    ann_vol = float(np.std(r, ddof=1) * np.sqrt(annualize)) if n > 1 else 0.0
    rf_daily = risk_free_rate / annualize
    excess = r - rf_daily
    sharpe = float(np.mean(excess) / max(np.std(excess, ddof=1), 1e-12) * np.sqrt(annualize)) if n > 1 else 0.0

    downside = np.minimum(excess, 0.0)
    down_std = float(np.sqrt(np.mean(downside**2)) * np.sqrt(annualize))
    sortino = float((cagr - risk_free_rate) / max(down_std, 1e-12))

    running_max = np.maximum.accumulate(np.concatenate([[1.0], cum]))
    dd = 1.0 - np.concatenate([[1.0], cum]) / np.maximum(running_max, 1e-12)
    mdd = float(np.max(dd))
    calmar = float(cagr / max(mdd, 1e-8))

    # Max drawdown duration in bars
    dd_dur, max_dd_dur = 0, 0
    for d in dd[1:]:
        if d > 1e-9:
            dd_dur += 1
            max_dd_dur = max(max_dd_dur, dd_dur)
        else:
            dd_dur = 0

    win_rate = float(np.mean(r > 0.0))
    gains = float(np.sum(r[r > 0.0]))
    losses = float(np.sum(-r[r < 0.0]))
    profit_factor = float(gains / max(losses, 1e-12))

    var95 = historical_var(r, confidence=0.95)
    cvar95 = expected_shortfall(r, confidence=0.95)

    out: dict[str, float] = {
        "total_return": round(total_ret, 6),
        "cagr": round(cagr, 6),
        "annualized_volatility": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "calmar_ratio": round(calmar, 4),
        "max_drawdown": round(mdd, 6),
        "max_drawdown_days": float(max_dd_dur),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "var_95_daily": round(var95, 6),
        "cvar_95_daily": round(cvar95, 6),
    }

    if turnover is not None:
        out["avg_daily_turnover"] = round(float(np.mean(turnover)), 6)
        out["annualized_turnover"] = round(float(np.mean(turnover) * annualize), 4)
        out["total_cost_pct"] = round(float(total_cost / max(initial_capital, 1.0)), 6)

    if benchmark_returns is not None and len(benchmark_returns) == n:
        bm = np.asarray(benchmark_returns, dtype=float)
        active = r - bm
        te = float(np.std(active, ddof=1) * np.sqrt(annualize)) if n > 1 else 0.0
        active_ann = float(np.mean(active) * annualize)
        ir = float(active_ann / max(te, 1e-12))
        cov_rb = float(np.cov(r, bm, ddof=1)[0, 1]) if n > 1 else 0.0
        var_bm = float(np.var(bm, ddof=1)) if n > 1 else 1e-12
        beta = cov_rb / max(var_bm, 1e-12)
        alpha_ann = float((np.mean(r) - rf_daily - beta * (np.mean(bm) - rf_daily)) * annualize)
        out["active_return"] = round(active_ann, 6)
        out["tracking_error"] = round(te, 6)
        out["information_ratio"] = round(ir, 4)
        out["beta"] = round(beta, 4)
        out["alpha_annualized"] = round(alpha_ann, 6)

    return out


def bootstrap_sharpe_pvalue(
    returns: np.ndarray,
    n_bootstrap: int = 2000,
    risk_free_rate: float = 0.02,
    annualize: int = 252,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap statistical significance test for H0: Sharpe Ratio <= 0."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    rf_d = risk_free_rate / annualize
    excess = r - rf_d
    obs_sr = float(np.mean(excess) / max(np.std(excess, ddof=1), 1e-12) * np.sqrt(annualize))

    # Center under H0 (zero mean excess return) and resample
    centered = excess - np.mean(excess)
    rng = np.random.default_rng(seed)
    n = len(centered)
    boot_srs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sample = centered[rng.integers(0, n, size=n)]
        boot_srs[b] = float(np.mean(sample) / max(np.std(sample, ddof=1), 1e-12) * np.sqrt(annualize))

    p_val = float(np.mean(boot_srs >= obs_sr))
    t_stat = float(np.mean(excess) / max(np.std(excess, ddof=1) / np.sqrt(n), 1e-12))
    return {
        "observed_sharpe": round(obs_sr, 4),
        "t_stat": round(t_stat, 4),
        "p_value": round(p_val, 4),
        "significant_5pct": float(p_val < 0.05),
    }


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 10,
    annualize: int = 252,
) -> float:
    """Deflated Sharpe Ratio (DSR) probability correcting for multiple backtest trials & non-normality."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = len(r)
    if n < 10:
        return 0.0
    sr_bar = float(np.mean(r) / max(np.std(r, ddof=1), 1e-12))
    z = (r - np.mean(r)) / max(np.std(r, ddof=1), 1e-12)
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    # Approximate expected max Sharpe across n_trials independent zero-mean strategies
    gamma_e = 0.5772156649
    sr_std_trials = 1.0 / math.sqrt(max(n - 1, 1))
    if n_trials > 1:
        z1 = math.sqrt(2.0 * math.log(n_trials))
        sr_star = sr_std_trials * ((1.0 - gamma_e) * z1 + gamma_e * math.sqrt(2.0 * math.log(n_trials * math.e)))
    else:
        sr_star = 0.0

    denom = math.sqrt(max(1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar**2), 1e-8))
    z_score = (sr_bar - sr_star) * math.sqrt(n - 1) / denom
    # Normal CDF via erf
    dsr = 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))
    return float(round(dsr, 4))


def brinson_attribution(
    port_weights: np.ndarray,
    bench_weights: np.ndarray,
    port_returns: np.ndarray,
    bench_returns: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """Brinson-Fachler performance attribution decomposing active return into Allocation, Selection, Interaction."""
    wp = np.asarray(port_weights, dtype=float)
    wb = np.asarray(bench_weights, dtype=float)
    rp = np.asarray(port_returns, dtype=float)
    rb = np.asarray(bench_returns, dtype=float)
    total_bm = float(wb @ rb)

    allocation = (wp - wb) * (rb - total_bm)
    selection = wb * (rp - rb)
    interaction = (wp - wb) * (rp - rb)
    return {
        "portfolio_return": float(wp @ rp),
        "benchmark_return": total_bm,
        "active_return": float(wp @ rp - total_bm),
        "allocation_effect": float(np.sum(allocation)),
        "selection_effect": float(np.sum(selection)),
        "interaction_effect": float(np.sum(interaction)),
        "allocation_by_asset": allocation,
        "selection_by_asset": selection,
        "interaction_by_asset": interaction,
    }


def permutation_feature_importance(
    model: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | None = None,
    n_repeats: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Model-agnostic XAI permutation feature importance (MSE increase upon shuffling each feature)."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    base_pred = model.predict(X_arr)
    base_mse = float(np.mean((y_arr - base_pred) ** 2))
    rng = np.random.default_rng(seed)

    n_feat = X_arr.shape[1]
    names = feature_names or [f"f{i}" for i in range(n_feat)]
    importances: dict[str, float] = {}

    for j, name in enumerate(names):
        deltas = []
        for _ in range(n_repeats):
            Xp = X_arr.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            mse = float(np.mean((y_arr - model.predict(Xp)) ** 2))
            deltas.append(mse - base_mse)
        importances[name] = round(float(np.mean(deltas)), 8)

    return dict(sorted(importances.items(), key=lambda kv: -kv[1]))


def linear_shap_values(
    model: object, X: np.ndarray, background: np.ndarray | None = None
) -> np.ndarray:
    """Exact SHAP feature attributions for standardized linear alpha models (Ridge/Lasso/Logistic)."""
    if not (hasattr(model, "coef_") and hasattr(model, "mean_") and hasattr(model, "scale_")):
        raise TypeError("linear_shap_values requires a fitted linear model with coef_, mean_, scale_.")
    X_arr = np.asarray(X, dtype=float)
    bg = X_arr if background is None else np.asarray(background, dtype=float)
    Xs = (X_arr - model.mean_) / model.scale_
    bg_mean = np.mean((bg - model.mean_) / model.scale_, axis=0, keepdims=True)
    return (Xs - bg_mean) * model.coef_[None, :]


def generate_markdown_report(
    title: str,
    result: BacktestResult,
    extra_sections: dict[str, str] | None = None,
) -> str:
    """Render a clean GitHub-ready Markdown performance tearsheet from a BacktestResult."""
    m = result.metrics
    lines = [
        f"# {title}",
        "",
        f"- **Period**: `{result.dates[0]}` to `{result.dates[-1]}` ({len(result.dates)} trading days)",
        f"- **Universe**: {', '.join(result.symbols)}",
        "",
        "## Performance Summary",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Return | {m.get('total_return', 0.0) * 100:.2f}% |",
        f"| CAGR | {m.get('cagr', 0.0) * 100:.2f}% |",
        f"| Annualized Volatility | {m.get('annualized_volatility', 0.0) * 100:.2f}% |",
        f"| Sharpe Ratio | {m.get('sharpe_ratio', 0.0):.3f} |",
        f"| Sortino Ratio | {m.get('sortino_ratio', 0.0):.3f} |",
        f"| Calmar Ratio | {m.get('calmar_ratio', 0.0):.3f} |",
        f"| Max Drawdown (MDD) | {m.get('max_drawdown', 0.0) * 100:.2f}% |",
        f"| Max DD Duration | {int(m.get('max_drawdown_days', 0))} days |",
        f"| Daily VaR (95%) | {m.get('var_95_daily', 0.0) * 100:.2f}% |",
        f"| Daily CVaR / ES (95%) | {m.get('cvar_95_daily', 0.0) * 100:.2f}% |",
        f"| Win Rate | {m.get('win_rate', 0.0) * 100:.2f}% |",
        f"| Profit Factor | {m.get('profit_factor', 0.0):.2f} |",
    ]
    if "information_ratio" in m:
        lines.extend(
            [
                f"| Information Ratio | {m['information_ratio']:.3f} |",
                f"| Annualized Alpha | {m['alpha_annualized'] * 100:.2f}% |",
                f"| Beta | {m['beta']:.3f} |",
            ]
        )
    if "annualized_turnover" in m:
        lines.extend(
            [
                f"| Annualized Turnover | {m['annualized_turnover'] * 100:.1f}% |",
                f"| Total Transaction Costs | {m['total_cost_pct'] * 100:.2f}% of initial capital |",
            ]
        )

    avg_w = np.mean(result.weights_history, axis=0)
    lines.extend(["", "## Average Portfolio Allocation", "", "| Asset | Avg Weight |", "| :--- | ---: |"])
    for sym, w in zip(result.symbols, avg_w):
        lines.append(f"| {sym} | {w * 100:.2f}% |")

    if extra_sections:
        for header, body in extra_sections.items():
            lines.extend(["", f"## {header}", "", body])

    return "\n".join(lines) + "\n"
