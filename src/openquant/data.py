"""Financial market data container, synthetic multi-regime generator, and preprocessing utilities."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np


@dataclass
class MarketData:
    """Multi-asset time-series container backed by 2D NumPy arrays of shape (T, N)."""

    dates: list[str]
    symbols: list[str]
    close: np.ndarray
    open: np.ndarray | None = None
    high: np.ndarray | None = None
    low: np.ndarray | None = None
    volume: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.close = np.asarray(self.close, dtype=float)
        if self.close.ndim == 1:
            self.close = self.close[:, None]
        t_len, n_assets = self.close.shape
        if len(self.dates) != t_len:
            raise ValueError(f"dates length ({len(self.dates)}) != close rows ({t_len})")
        if len(self.symbols) != n_assets:
            raise ValueError(f"symbols length ({len(self.symbols)}) != close cols ({n_assets})")
        for attr in ("open", "high", "low", "volume"):
            val = getattr(self, attr)
            if val is not None:
                arr = np.asarray(val, dtype=float)
                if arr.ndim == 1:
                    arr = arr[:, None]
                if arr.shape != (t_len, n_assets):
                    raise ValueError(f"{attr} shape {arr.shape} != {(t_len, n_assets)}")
                setattr(self, attr, arr)

    @property
    def n_periods(self) -> int:
        return int(self.close.shape[0])

    @property
    def n_assets(self) -> int:
        return int(self.close.shape[1])

    def returns(self, log: bool = False) -> np.ndarray:
        """Compute period-over-period returns of shape (T-1, N)."""
        return log_returns(self.close) if log else simple_returns(self.close)

    def slice(self, start: int = 0, end: int | None = None) -> MarketData:
        """Return a time-sliced view of MarketData."""
        return MarketData(
            dates=self.dates[start:end],
            symbols=list(self.symbols),
            close=self.close[start:end].copy(),
            open=None if self.open is None else self.open[start:end].copy(),
            high=None if self.high is None else self.high[start:end].copy(),
            low=None if self.low is None else self.low[start:end].copy(),
            volume=None if self.volume is None else self.volume[start:end].copy(),
        )

    @classmethod
    def from_csv(cls, path: str | Path, date_col: str = "date") -> MarketData:
        """Load wide-format close prices CSV: `date,SYM1,SYM2,...`."""
        p = Path(path)
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or date_col not in reader.fieldnames:
                raise ValueError(f"CSV must contain '{date_col}' column; got {reader.fieldnames}")
            symbols = [c for c in reader.fieldnames if c != date_col]
            dates: list[str] = []
            rows: list[list[float]] = []
            for row in reader:
                dates.append(row[date_col].strip())
                vals = []
                for s in symbols:
                    raw = (row[s] or "").strip()
                    vals.append(float(raw) if raw != "" else np.nan)
                rows.append(vals)
        close = handle_missing(np.asarray(rows, dtype=float), method="ffill")
        return cls(dates=dates, symbols=symbols, close=close)

    def to_csv(self, path: str | Path, date_col: str = "date") -> Path:
        """Save close prices in wide CSV format."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([date_col, *self.symbols])
            for dt, row in zip(self.dates, self.close):
                writer.writerow([dt, *[f"{v:.6f}" for v in row]])
        return p


def generate_synthetic_market(
    n_days: int = 756,
    symbols: Sequence[str] = ("TECH", "FIN", "HEALTH", "ENERGY", "CONS", "BOND", "GOLD", "EM"),
    seed: int = 42,
    start_date: str = "2023-01-02",
) -> MarketData:
    """Generate realistic multi-asset OHLCV market data with regimes, factor structure, and momentum.

    Simulates a Markov-switching market (Bull, Sideways, Crisis) with cross-asset factor
    loadings, mild momentum/mean-reversion dynamics, volatility clustering, and realistic OHLCV bars.
    """
    rng = np.random.default_rng(seed)
    syms = list(symbols)
    n_assets = len(syms)

    # 3-regime Markov chain: 0=Bull, 1=Neutral, 2=Crisis
    trans = np.array(
        [
            [0.985, 0.012, 0.003],
            [0.025, 0.960, 0.015],
            [0.015, 0.045, 0.940],
        ]
    )
    regime_mu = np.array([0.00055, 0.00010, -0.00140])
    regime_vol = np.array([0.009, 0.013, 0.026])

    regimes = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        regimes[t] = rng.choice(3, p=trans[regimes[t - 1]])

    # Asset-specific betas to market factor and idiosyncratic vols
    base_betas = np.linspace(1.25, 0.25, n_assets)
    # Make defensive assets (e.g. BOND/GOLD if present) lower beta
    for idx, s in enumerate(syms):
        su = s.upper()
        if "BOND" in su or "TLT" in su or "IEF" in su:
            base_betas[idx] = -0.15
        elif "GOLD" in su or "GLD" in su:
            base_betas[idx] = 0.10
        elif "TECH" in su or "QQQ" in su:
            base_betas[idx] = 1.30

    idio_vol = rng.uniform(0.006, 0.015, size=n_assets)
    alpha_drift = rng.normal(0.00008, 0.00012, size=n_assets)

    returns = np.zeros((n_days, n_assets), dtype=float)
    vol_state = np.ones(n_assets, dtype=float)
    mom_state = np.zeros(n_assets, dtype=float)

    for t in range(n_days):
        r = regimes[t]
        mkt_shock = regime_mu[r] + regime_vol[r] * rng.standard_normal()
        eps = rng.standard_normal(n_assets)
        # Mild persistence (momentum) + GARCH-like vol clustering
        returns[t] = (
            alpha_drift
            + base_betas * mkt_shock
            + 0.04 * mom_state
            + idio_vol * np.sqrt(vol_state) * eps
        )
        vol_state = 0.15 + 0.75 * vol_state + 0.10 * (eps**2)
        mom_state = 0.90 * mom_state + 0.10 * returns[t]

    close = 100.0 * np.exp(np.cumsum(returns, axis=0))
    # Construct consistent OHLCV
    prev_close = np.vstack([np.full((1, n_assets), 100.0), close[:-1]])
    open_p = prev_close * (1.0 + rng.normal(0.0, 0.002, size=(n_days, n_assets)))
    intraday_spread = np.abs(rng.normal(0.006, 0.004, size=(n_days, n_assets))) * (
        1.0 + 0.6 * (regimes[:, None] == 2)
    )
    high_p = np.maximum(open_p, close) * (1.0 + intraday_spread)
    low_p = np.minimum(open_p, close) * (1.0 - intraday_spread)
    low_p = np.maximum(low_p, 1e-3)
    volume = rng.lognormal(mean=13.5, sigma=0.4, size=(n_days, n_assets)) * (
        1.0 + 0.5 * np.abs(returns) / 0.01
    )

    # Generate business-day date strings
    cur = date.fromisoformat(start_date)
    dates: list[str] = []
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)

    return MarketData(
        dates=dates,
        symbols=syms,
        close=close,
        open=open_p,
        high=high_p,
        low=low_p,
        volume=volume,
    )


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """Compute simple arithmetic returns r_t = P_t / P_{t-1} - 1."""
    p = np.asarray(prices, dtype=float)
    return p[1:] / p[:-1] - 1.0


def log_returns(prices: np.ndarray) -> np.ndarray:
    """Compute continuously compounded log returns r_t = ln(P_t / P_{t-1})."""
    p = np.asarray(prices, dtype=float)
    return np.diff(np.log(np.maximum(p, 1e-12)), axis=0)


def handle_missing(data: np.ndarray, method: str = "ffill") -> np.ndarray:
    """Handle NaN values in 1D or 2D financial time series without lookahead leakage.

    Supported methods: 'ffill' (forward fill, then back-fill leading NaNs), 'zero', 'mean'.
    """
    arr = np.asarray(data, dtype=float).copy()
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]

    if method == "ffill":
        for j in range(arr.shape[1]):
            col = arr[:, j]
            valid = np.where(~np.isnan(col))[0]
            if len(valid) == 0:
                col[:] = 0.0
                continue
            # Leading NaNs filled with first valid observation
            col[: valid[0]] = col[valid[0]]
            for i in range(valid[0] + 1, len(col)):
                if np.isnan(col[i]):
                    col[i] = col[i - 1]
    elif method == "zero":
        arr = np.nan_to_num(arr, nan=0.0)
    elif method == "mean":
        col_means = np.nanmean(arr, axis=0)
        col_means = np.nan_to_num(col_means, nan=0.0)
        inds = np.where(np.isnan(arr))
        arr[inds] = np.take(col_means, inds[1])
    else:
        raise ValueError(f"Unknown missing value method: {method}")

    return arr[:, 0] if was_1d else arr


def winsorize(data: np.ndarray, lower_pct: float = 1.0, upper_pct: float = 99.0, axis: int = 0) -> np.ndarray:
    """Clip extreme outliers to empirical percentile bounds."""
    arr = np.asarray(data, dtype=float)
    lo = np.nanpercentile(arr, lower_pct, axis=axis, keepdims=True)
    hi = np.nanpercentile(arr, upper_pct, axis=axis, keepdims=True)
    return np.clip(arr, lo, hi)


def zscore_normalize(data: np.ndarray, window: int = 60, eps: float = 1e-8) -> np.ndarray:
    """Rolling time-series Z-score normalization (strictly causal, no lookahead)."""
    arr = np.asarray(data, dtype=float)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]
    t_len, _n_cols = arr.shape
    out = np.full_like(arr, np.nan)
    for t in range(window - 1, t_len):
        sl = arr[t - window + 1 : t + 1]
        mu = np.nanmean(sl, axis=0)
        sd = np.nanstd(sl, axis=0, ddof=1)
        out[t] = (arr[t] - mu) / (sd + eps)
    return out[:, 0] if was_1d else out


def cross_sectional_zscore(panel: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Standardize signals cross-sectionally across assets at each timestamp (axis=1)."""
    arr = np.asarray(panel, dtype=float)
    mu = np.nanmean(arr, axis=1, keepdims=True)
    sd = np.nanstd(arr, axis=1, keepdims=True)
    return (arr - mu) / (sd + eps)


def cross_sectional_rank(panel: np.ndarray) -> np.ndarray:
    """Convert cross-sectional asset signals to uniform percentile ranks in [-1, 1]."""
    arr = np.asarray(panel, dtype=float)
    out = np.full_like(arr, np.nan)
    for t in range(arr.shape[0]):
        row = arr[t]
        valid = ~np.isnan(row)
        k = int(valid.sum())
        if k <= 1:
            out[t, valid] = 0.0
            continue
        order = np.argsort(row[valid])
        ranks = np.empty(k, dtype=float)
        ranks[order] = np.linspace(-1.0, 1.0, k)
        out[t, valid] = ranks
    return out


def fractional_diff(series: np.ndarray, d: float = 0.4, threshold: float = 1e-4) -> np.ndarray:
    """Fixed-width window fractional differentiation (achieves stationarity while retaining memory).

    Args:
        series: 1D price or log-price series.
        d: Differentiation order in (0, 1]. d=0 is original series, d=1 is first difference.
        threshold: Minimum absolute binomial weight cutoff.
    """
    x = np.asarray(series, dtype=float)
    weights = [1.0]
    k = 1
    while True:
        w = -weights[-1] * (d - k + 1) / k
        if abs(w) < threshold or k >= len(x):
            break
        weights.append(w)
        k += 1
    w_arr = np.array(weights[::-1], dtype=float)
    width = len(w_arr)
    out = np.full(len(x), np.nan)
    for t in range(width - 1, len(x)):
        out[t] = float(np.dot(w_arr, x[t - width + 1 : t + 1]))
    return out


def adf_test_stat(series: np.ndarray, max_lag: int = 1) -> dict[str, float | bool]:
    """Compute Augmented Dickey-Fuller (ADF) unit-root test statistic (with constant).

    Returns test statistic and approximate critical values (-3.43 at 1%, -2.86 at 5%, -2.57 at 10%).
    """
    y = np.asarray(series, dtype=float)
    y = y[~np.isnan(y)]
    if len(y) < max_lag + 10:
        raise ValueError("Series too short for ADF test")

    dy = np.diff(y)
    n = len(dy) - max_lag
    dep = dy[max_lag:]
    cols = [np.ones(n), y[max_lag:-1]]
    for lag in range(1, max_lag + 1):
        cols.append(dy[max_lag - lag : len(dy) - lag])
    X = np.column_stack(cols)

    beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
    resid = dep - X @ beta
    dof = max(n - X.shape[1], 1)
    sigma2 = float(np.dot(resid, resid) / dof)
    cov_beta = sigma2 * np.linalg.pinv(X.T @ X)
    se_gamma = float(np.sqrt(max(cov_beta[1, 1], 1e-18)))
    t_stat = float(beta[1] / se_gamma)

    return {
        "adf_stat": t_stat,
        "critical_1pct": -3.43,
        "critical_5pct": -2.86,
        "critical_10pct": -2.57,
        "is_stationary_5pct": bool(t_stat < -2.86),
    }


def realized_volatility(returns: np.ndarray, window: int = 20, annualize: int = 252) -> np.ndarray:
    """Rolling annualized realized volatility."""
    r = np.asarray(returns, dtype=float)
    was_1d = r.ndim == 1
    if was_1d:
        r = r[:, None]
    out = np.full_like(r, np.nan)
    scale = np.sqrt(annualize)
    for t in range(window - 1, r.shape[0]):
        out[t] = np.nanstd(r[t - window + 1 : t + 1], axis=0, ddof=1) * scale
    return out[:, 0] if was_1d else out


def ewma_volatility(returns: np.ndarray, lam: float = 0.94, annualize: int = 252) -> np.ndarray:
    """RiskMetrics exponentially weighted moving average (EWMA) conditional volatility."""
    r = np.asarray(returns, dtype=float)
    was_1d = r.ndim == 1
    if was_1d:
        r = r[:, None]
    t_len, _n_cols = r.shape
    var = np.zeros_like(r)
    init_var = np.nanvar(r[: min(20, t_len)], axis=0)
    var[0] = np.maximum(init_var, 1e-10)
    for t in range(1, t_len):
        var[t] = lam * var[t - 1] + (1.0 - lam) * (r[t - 1] ** 2)
    vol = np.sqrt(np.maximum(var, 1e-12)) * np.sqrt(annualize)
    return vol[:, 0] if was_1d else vol


def garch11_volatility(
    returns: np.ndarray,
    omega: float | None = None,
    alpha: float = 0.08,
    beta: float = 0.88,
    annualize: int = 252,
) -> np.ndarray:
    """GARCH(1,1) conditional volatility: sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2.

    If `omega` is None, sets omega = (1 - alpha - beta) * sample_variance (variance targeting).
    """
    r = np.asarray(returns, dtype=float)
    was_1d = r.ndim == 1
    if was_1d:
        r = r[:, None]
    if alpha < 0 or beta < 0 or alpha + beta >= 1.0:
        raise ValueError("Require alpha >= 0, beta >= 0, and alpha + beta < 1 for covariance stationarity.")

    t_len, n_cols = r.shape
    sample_var = np.maximum(np.nanvar(r, axis=0), 1e-10)
    w = sample_var * (1.0 - alpha - beta) if omega is None else np.full(n_cols, float(omega))

    var = np.zeros_like(r)
    var[0] = sample_var
    for t in range(1, t_len):
        var[t] = w + alpha * (r[t - 1] ** 2) + beta * var[t - 1]
    vol = np.sqrt(np.maximum(var, 1e-12)) * np.sqrt(annualize)
    return vol[:, 0] if was_1d else vol
