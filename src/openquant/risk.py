"""Tail risk modeling (VaR/CVaR), stress testing, HMM regime detection, CUSUM, and drift monitoring."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to standard normal inverse CDF (no SciPy required)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def historical_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Historical Value-at-Risk reported as a positive loss fraction (e.g., 0.025 = 2.5% loss)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    q = float(np.quantile(r, 1.0 - confidence))
    return float(max(-q, 0.0))


def parametric_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Gaussian parametric Value-at-Risk (positive loss fraction)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    z = _norm_ppf(1.0 - confidence)
    return float(max(-(mu + z * sd), 0.0))


def cornish_fisher_var(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Modified (Cornish-Fisher) VaR adjusting for skewness and excess kurtosis (fat tails)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    z_std = (r - mu) / sd
    skew = float(np.mean(z_std**3))
    kurt = float(np.mean(z_std**4) - 3.0)  # excess kurtosis
    z = _norm_ppf(1.0 - confidence)
    z_cf = (
        z
        + (z**2 - 1.0) * skew / 6.0
        + (z**3 - 3.0 * z) * kurt / 24.0
        - (2.0 * z**3 - 5.0 * z) * (skew**2) / 36.0
    )
    return float(max(-(mu + z_cf * sd), 0.0))


def monte_carlo_var(
    returns: np.ndarray,
    confidence: float = 0.95,
    n_sims: int = 10_000,
    horizon: int = 1,
    seed: int = 42,
) -> float:
    """Monte Carlo Value-at-Risk via simulated Gaussian return paths."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    rng = np.random.default_rng(seed)
    sims = rng.normal(mu * horizon, sd * np.sqrt(horizon), size=n_sims)
    return float(max(-np.quantile(sims, 1.0 - confidence), 0.0))


def expected_shortfall(
    returns: np.ndarray, confidence: float = 0.95, method: str = "historical"
) -> float:
    """Expected Shortfall / Conditional VaR (CVaR): expected loss given loss exceeds VaR."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if method == "historical":
        cutoff = float(np.quantile(r, 1.0 - confidence))
        tail = r[r <= cutoff]
        if len(tail) == 0:
            return float(max(-cutoff, 0.0))
        return float(max(-np.mean(tail), 0.0))
    elif method == "parametric":
        mu = float(np.mean(r))
        sd = float(np.std(r, ddof=1))
        alpha = 1.0 - confidence
        z = _norm_ppf(alpha)
        es = -(mu - sd * (_norm_pdf(z) / alpha))
        return float(max(es, 0.0))
    else:
        raise ValueError(f"Unknown CVaR method: {method}")


def run_stress_tests(
    weights: np.ndarray,
    symbols: list[str],
    asset_returns: np.ndarray,
    custom_scenarios: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, float]]:
    """Run historical-style & factor-shock stress tests on a portfolio.

    Applies built-in crisis scenarios (Global Equity Crash, Rate Spike, Stagflation, Liquidity Shock,
    Worst Historical 5-Day Window) plus any user-supplied asset shock dictionary.
    """
    w = np.asarray(weights, dtype=float)
    r = np.asarray(asset_returns, dtype=float)
    port_r = r @ w

    # Empirical worst 1-day and 5-day cumulative returns
    worst_1d = float(np.min(port_r))
    if len(port_r) >= 5:
        cum5 = np.array([float(np.prod(1.0 + port_r[i : i + 5]) - 1.0) for i in range(len(port_r) - 4)])
        worst_5d = float(np.min(cum5))
    else:
        worst_5d = worst_1d

    results: dict[str, dict[str, float]] = {
        "historical_worst_1d": {"portfolio_return": worst_1d, "loss_pct": max(-worst_1d, 0.0) * 100.0},
        "historical_worst_5d": {"portfolio_return": worst_5d, "loss_pct": max(-worst_5d, 0.0) * 100.0},
    }

    # Heuristic factor shocks based on asset class name
    default_shocks: dict[str, dict[str, float]] = {
        "equity_crash_2008_style": {},
        "rate_spike_2022_style": {},
        "stagflation_shock": {},
        "liquidity_freeze": {},
    }
    for sym in symbols:
        su = sym.upper()
        is_bond = any(k in su for k in ("BOND", "TLT", "IEF", "UST", "CASH"))
        is_gold = any(k in su for k in ("GOLD", "GLD", "CMDTY"))
        is_energy = "ENERGY" in su or "OIL" in su
        default_shocks["equity_crash_2008_style"][sym] = 0.06 if is_bond else (0.04 if is_gold else -0.35)
        default_shocks["rate_spike_2022_style"][sym] = -0.18 if is_bond else (-0.03 if is_gold else -0.20)
        default_shocks["stagflation_shock"][sym] = -0.12 if is_bond else (0.12 if (is_gold or is_energy) else -0.22)
        default_shocks["liquidity_freeze"][sym] = -0.04 if is_bond else (-0.06 if is_gold else -0.18)

    if custom_scenarios:
        default_shocks.update(custom_scenarios)

    for scen_name, shock_map in default_shocks.items():
        shock_vec = np.array([shock_map.get(s, -0.15) for s in symbols], dtype=float)
        pnl = float(w @ shock_vec)
        results[scen_name] = {
            "portfolio_return": round(pnl, 6),
            "loss_pct": round(max(-pnl, 0.0) * 100.0, 2),
        }
    return results


class GaussianHMM:
    """1D Gaussian Hidden Markov Model (Baum-Welch EM + Viterbi) for market regime detection.

    States are automatically sorted after fitting from lowest to highest volatility (e.g.,
    for n_states=3: 0=Calm/Bull, 1=Normal/Sideways, 2=High-Vol/Crisis).
    """

    def __init__(self, n_states: int = 3, max_iter: int = 60, tol: float = 1e-5) -> None:
        self.n_states = int(n_states)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.pi_: np.ndarray | None = None
        self.A_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None

    @staticmethod
    def _gaussian_pdf(x: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
        # x: (T,), means/vars_: (K,) -> (T, K)
        diff = x[:, None] - means[None, :]
        v = np.maximum(vars_[None, :], 1e-10)
        return np.exp(-0.5 * (diff * diff) / v) / np.sqrt(2.0 * np.pi * v)

    def _forward_backward(self, B: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        t_len, k = B.shape
        assert self.pi_ is not None and self.A_ is not None
        alpha = np.zeros((t_len, k), dtype=float)
        scales = np.zeros(t_len, dtype=float)

        alpha[0] = self.pi_ * B[0]
        scales[0] = max(float(np.sum(alpha[0])), 1e-300)
        alpha[0] /= scales[0]

        for t in range(1, t_len):
            alpha[t] = (alpha[t - 1] @ self.A_) * B[t]
            scales[t] = max(float(np.sum(alpha[t])), 1e-300)
            alpha[t] /= scales[t]

        beta = np.ones((t_len, k), dtype=float)
        for t in range(t_len - 2, -1, -1):
            beta[t] = self.A_ @ (B[t + 1] * beta[t + 1])
            beta[t] /= max(scales[t + 1], 1e-300)

        gamma = alpha * beta
        gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-300)

        xi_sum = np.zeros((k, k), dtype=float)
        for t in range(t_len - 1):
            xi_t = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * self.A_
            xi_t /= max(float(np.sum(xi_t)), 1e-300)
            xi_sum += xi_t

        ll = float(np.sum(np.log(np.maximum(scales, 1e-300))))
        return gamma, xi_sum, ll

    def fit(self, returns: np.ndarray) -> GaussianHMM:
        x = np.asarray(returns, dtype=float)
        x = x[~np.isnan(x)]
        k = self.n_states
        if len(x) < k * 10:
            raise ValueError("Time series too short to fit GaussianHMM.")

        # Initialize parameters by return quantiles and rolling volatility spread
        self.pi_ = np.full(k, 1.0 / k)
        self.A_ = np.full((k, k), 0.1 / max(k - 1, 1))
        np.fill_diagonal(self.A_, 0.9)
        qs = np.linspace(0.2, 0.8, k)
        self.means_ = np.quantile(x, qs)
        base_var = max(float(np.var(x)), 1e-8)
        self.vars_ = base_var * np.linspace(0.4, 2.2, k)

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            B = np.maximum(self._gaussian_pdf(x, self.means_, self.vars_), 1e-300)
            gamma, xi_sum, ll = self._forward_backward(B)

            # M-step
            self.pi_ = np.maximum(gamma[0], 1e-6)
            self.pi_ /= np.sum(self.pi_)

            row_sums = np.maximum(np.sum(xi_sum, axis=1, keepdims=True), 1e-12)
            self.A_ = np.maximum(xi_sum / row_sums, 1e-6)
            self.A_ /= np.sum(self.A_, axis=1, keepdims=True)

            denom = np.maximum(np.sum(gamma, axis=0), 1e-8)
            self.means_ = (gamma.T @ x) / denom
            diff2 = (x[:, None] - self.means_[None, :]) ** 2
            self.vars_ = np.maximum(np.sum(gamma * diff2, axis=0) / denom, 1e-8)

            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll

        # Sort states by ascending volatility (0 = calmest, k-1 = highest volatility)
        order = np.argsort(self.vars_)
        self.means_ = self.means_[order]
        self.vars_ = self.vars_[order]
        self.pi_ = self.pi_[order]
        self.A_ = self.A_[np.ix_(order, order)]
        return self

    def predict_proba(self, returns: np.ndarray) -> np.ndarray:
        """Posterior state probabilities of shape (T, n_states)."""
        if self.means_ is None or self.vars_ is None:
            raise RuntimeError("GaussianHMM must be fitted first.")
        x = np.asarray(returns, dtype=float)
        B = np.maximum(self._gaussian_pdf(x, self.means_, self.vars_), 1e-300)
        gamma, _, _ = self._forward_backward(B)
        return gamma

    def predict(self, returns: np.ndarray) -> np.ndarray:
        """Most likely hidden state sequence via Viterbi decoding."""
        if self.pi_ is None or self.A_ is None or self.means_ is None or self.vars_ is None:
            raise RuntimeError("GaussianHMM must be fitted first.")
        x = np.asarray(returns, dtype=float)
        t_len = len(x)
        k = self.n_states
        log_B = np.log(np.maximum(self._gaussian_pdf(x, self.means_, self.vars_), 1e-300))
        log_A = np.log(np.maximum(self.A_, 1e-300))
        log_pi = np.log(np.maximum(self.pi_, 1e-300))

        dp = np.zeros((t_len, k), dtype=float)
        ptr = np.zeros((t_len, k), dtype=int)
        dp[0] = log_pi + log_B[0]

        for t in range(1, t_len):
            scores = dp[t - 1][:, None] + log_A
            ptr[t] = np.argmax(scores, axis=0)
            dp[t] = np.max(scores, axis=0) + log_B[t]

        states = np.zeros(t_len, dtype=int)
        states[-1] = int(np.argmax(dp[-1]))
        for t in range(t_len - 2, -1, -1):
            states[t] = ptr[t + 1, states[t + 1]]
        return states


def cusum_change_points(series: np.ndarray, threshold_sigma: float = 3.5) -> list[int]:
    """Symmetric CUSUM structural change-point filter (detects mean/regime shifts)."""
    x = np.asarray(series, dtype=float)
    mu = float(np.nanmean(x))
    sd = max(float(np.nanstd(x, ddof=1)), 1e-12)
    h = threshold_sigma * sd
    s_pos, s_neg = 0.0, 0.0
    events: list[int] = []
    for t in range(len(x)):
        if np.isnan(x[t]):
            continue
        diff = x[t] - mu
        s_pos = max(0.0, s_pos + diff)
        s_neg = min(0.0, s_neg + diff)
        if s_pos > h:
            s_pos = 0.0
            events.append(t)
        elif s_neg < -h:
            s_neg = 0.0
            events.append(t)
    return events


def population_stability_index(
    expected: np.ndarray, actual: np.ndarray, n_bins: int = 10
) -> float:
    """Population Stability Index (PSI) for monitoring feature/prediction drift.

    Rule of thumb: PSI < 0.10 (stable), 0.10–0.25 (moderate drift), > 0.25 (significant drift).
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    edges = np.quantile(exp, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    e_cnt, _ = np.histogram(exp, bins=edges)
    a_cnt, _ = np.histogram(act, bins=edges)
    e_pct = np.maximum(e_cnt / max(len(exp), 1), 1e-6)
    a_pct = np.maximum(a_cnt / max(len(act), 1), 1e-6)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def ks_drift_test(reference: np.ndarray, current: np.ndarray) -> dict[str, float | bool]:
    """Two-sample Kolmogorov-Smirnov (KS) drift statistic with asymptotic p-value."""
    a = np.sort(np.asarray(reference, dtype=float))
    b = np.sort(np.asarray(current, dtype=float))
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return {"ks_stat": 0.0, "p_value": 1.0, "drift_detected": False}

    all_vals = np.concatenate([a, b])
    cdf1 = np.searchsorted(a, all_vals, side="right") / n1
    cdf2 = np.searchsorted(b, all_vals, side="right") / n2
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))

    # Smirnov asymptotic p-value approximation
    en = math.sqrt((n1 * n2) / (n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    p_val = 2.0 * sum(((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam)) for k in range(1, 10))
    p_val = float(np.clip(p_val, 0.0, 1.0))
    return {"ks_stat": d_stat, "p_value": p_val, "drift_detected": bool(p_val < 0.05)}


@dataclass
class DriftMonitor:
    """Monitors live feature/alpha distributions against a training baseline for MLOps retraining."""

    psi_warn: float = 0.10
    psi_alert: float = 0.25

    def evaluate(
        self, baseline: np.ndarray, live: np.ndarray, feature_names: list[str] | None = None
    ) -> dict[str, object]:
        base = np.asarray(baseline, dtype=float)
        cur = np.asarray(live, dtype=float)
        if base.ndim == 1:
            base = base[:, None]
            cur = cur[:, None]
        n_feat = base.shape[1]
        names = feature_names or [f"feature_{i}" for i in range(n_feat)]

        per_feature: dict[str, dict[str, object]] = {}
        needs_retrain = False
        for j, name in enumerate(names):
            psi = population_stability_index(base[:, j], cur[:, j])
            ks = ks_drift_test(base[:, j], cur[:, j])
            status = "ALERT" if psi >= self.psi_alert else ("WARN" if psi >= self.psi_warn else "OK")
            if status == "ALERT":
                needs_retrain = True
            per_feature[name] = {
                "psi": round(psi, 4),
                "ks_stat": round(float(ks["ks_stat"]), 4),
                "ks_p_value": round(float(ks["p_value"]), 4),
                "status": status,
            }

        return {
            "needs_retrain": needs_retrain,
            "features": per_feature,
        }
