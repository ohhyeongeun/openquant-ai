"""Feature engineering, technical indicators, PCA, financial labeling, and news sentiment."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from openquant.data import MarketData, simple_returns


def sma(prices: np.ndarray, window: int = 20) -> np.ndarray:
    """Simple Moving Average (1D or 2D array)."""
    p = np.asarray(prices, dtype=float)
    was_1d = p.ndim == 1
    if was_1d:
        p = p[:, None]
    out = np.full_like(p, np.nan)
    csum = np.cumsum(np.vstack([np.zeros((1, p.shape[1])), p]), axis=0)
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out[:, 0] if was_1d else out


def ema(prices: np.ndarray, span: int = 20) -> np.ndarray:
    """Exponential Moving Average (1D or 2D array)."""
    p = np.asarray(prices, dtype=float)
    was_1d = p.ndim == 1
    if was_1d:
        p = p[:, None]
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(p)
    out[0] = p[0]
    for t in range(1, p.shape[0]):
        out[t] = alpha * p[t] + (1.0 - alpha) * out[t - 1]
    return out[:, 0] if was_1d else out


def rsi(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index in [0, 100] using Wilder smoothing."""
    p = np.asarray(prices, dtype=float)
    was_1d = p.ndim == 1
    if was_1d:
        p = p[:, None]
    t_len, _n_cols = p.shape
    out = np.full_like(p, np.nan)
    delta = np.diff(p, axis=0)
    gains = np.maximum(delta, 0.0)
    losses = np.maximum(-delta, 0.0)

    if t_len <= period:
        return out[:, 0] if was_1d else out

    avg_gain = np.mean(gains[:period], axis=0)
    avg_loss = np.mean(losses[:period], axis=0)
    rs = avg_gain / np.maximum(avg_loss, 1e-12)
    out[period] = 100.0 - 100.0 / (1.0 + rs)

    for t in range(period + 1, t_len):
        avg_gain = (avg_gain * (period - 1) + gains[t - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[t - 1]) / period
        rs = avg_gain / np.maximum(avg_loss, 1e-12)
        out[t] = 100.0 - 100.0 / (1.0 + rs)

    return out[:, 0] if was_1d else out


def macd(
    prices: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Moving Average Convergence Divergence: returns (macd_line, signal_line, histogram)."""
    macd_line = ema(prices, fast) - ema(prices, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger_bands(
    prices: np.ndarray, window: int = 20, num_std: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands: returns (middle_sma, upper_band, lower_band)."""
    p = np.asarray(prices, dtype=float)
    was_1d = p.ndim == 1
    if was_1d:
        p = p[:, None]
    mid = sma(p, window)
    std = np.full_like(p, np.nan)
    for t in range(window - 1, p.shape[0]):
        std[t] = np.std(p[t - window + 1 : t + 1], axis=0, ddof=1)
    upper = mid + num_std * std
    lower = mid - num_std * std
    if was_1d:
        return mid[:, 0], upper[:, 0], lower[:, 0]
    return mid, upper, lower


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Average True Range (volatility indicator)."""
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    was_1d = c.ndim == 1
    if was_1d:
        h, l, c = h[:, None], l[:, None], c[:, None]
    prev_c = np.vstack([c[:1], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    out = np.full_like(tr, np.nan)
    if tr.shape[0] >= period:
        out[period - 1] = np.mean(tr[:period], axis=0)
        for t in range(period, tr.shape[0]):
            out[t] = (out[t - 1] * (period - 1) + tr[t]) / period
    return out[:, 0] if was_1d else out


def momentum(prices: np.ndarray, lookback: int = 20, skip: int = 0) -> np.ndarray:
    """Price momentum: P_{t-skip} / P_{t-lookback} - 1."""
    p = np.asarray(prices, dtype=float)
    was_1d = p.ndim == 1
    if was_1d:
        p = p[:, None]
    out = np.full_like(p, np.nan)
    if lookback > skip and p.shape[0] > lookback:
        end_slice = p[lookback - skip : p.shape[0] - skip] if skip > 0 else p[lookback:]
        start_slice = p[: p.shape[0] - lookback]
        out[lookback:] = end_slice / np.maximum(start_slice, 1e-12) - 1.0
    return out[:, 0] if was_1d else out


def mean_reversion_zscore(prices: np.ndarray, window: int = 20) -> np.ndarray:
    """Negative Z-score relative to rolling SMA (positive when oversold, negative when overbought)."""
    mid, upper, _ = bollinger_bands(prices, window=window, num_std=1.0)
    std = upper - mid
    return -(np.asarray(prices, dtype=float) - mid) / np.maximum(std, 1e-8)


def build_feature_matrix(
    market: MarketData,
    lookbacks: Sequence[int] = (5, 20, 60),
) -> tuple[np.ndarray, list[str]]:
    """Build a strictly causal 3D feature tensor of shape (T, N, F) from MarketData.

    Features include multi-horizon momentum, short-term mean reversion, RSI, MACD histogram,
    rolling realized volatility, volatility ratio, Bollinger %B, and optional volume surprise.
    """
    c = market.close
    t_len, n_assets = c.shape
    ret = np.vstack([np.zeros((1, n_assets)), simple_returns(c)])

    feats: list[np.ndarray] = []
    names: list[str] = []

    for lb in lookbacks:
        feats.append(momentum(c, lookback=lb))
        names.append(f"mom_{lb}d")

    feats.append(mean_reversion_zscore(c, window=20))
    names.append("mr_zscore_20d")

    feats.append((rsi(c, period=14) - 50.0) / 50.0)
    names.append("rsi_14_norm")

    _, _, macd_hist = macd(c, fast=12, slow=26, signal=9)
    feats.append(macd_hist / np.maximum(c, 1e-8))
    names.append("macd_hist_pct")

    vol_20 = np.full_like(c, np.nan)
    vol_60 = np.full_like(c, np.nan)
    for t in range(19, t_len):
        vol_20[t] = np.std(ret[t - 19 : t + 1], axis=0, ddof=1)
    for t in range(59, t_len):
        vol_60[t] = np.std(ret[t - 59 : t + 1], axis=0, ddof=1)
    feats.append(vol_20 * np.sqrt(252))
    names.append("vol_20d")
    feats.append(vol_20 / np.maximum(vol_60, 1e-8) - 1.0)
    names.append("vol_ratio_20_60")

    _mid, upper, lower = bollinger_bands(c, window=20, num_std=2.0)
    bb_pct = (c - lower) / np.maximum(upper - lower, 1e-8) - 0.5
    feats.append(bb_pct)
    names.append("bollinger_pct_b")

    if market.volume is not None:
        v_sma = sma(market.volume, window=20)
        feats.append(np.log(np.maximum(market.volume, 1.0) / np.maximum(v_sma, 1.0)))
        names.append("log_vol_surprise_20d")

    tensor = np.stack(feats, axis=-1)  # (T, N, F)
    return tensor, names


def pca_transform(
    X: np.ndarray, n_components: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal Component Analysis via SVD.

    Returns:
        projected: shape (n_samples, n_components)
        components: principal axes of shape (n_components, n_features)
        explained_variance_ratio: shape (n_components,)
    """
    arr = np.asarray(X, dtype=float)
    mu = np.mean(arr, axis=0, keepdims=True)
    Xc = arr - mu
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_components, vt.shape[0])
    components = vt[:k]
    projected = Xc @ components.T
    var = (s**2) / max(arr.shape[0] - 1, 1)
    total_var = float(np.sum(var))
    evr = var[:k] / max(total_var, 1e-12)
    return projected, components, evr


def fixed_horizon_labels(
    prices: np.ndarray, horizon: int = 5, mode: str = "return"
) -> np.ndarray:
    """Create forward-looking labels at time t using price at t + horizon.

    Args:
        prices: 1D or 2D price array.
        horizon: Forward holding horizon in bars.
        mode: 'return' (raw forward return), 'binary' (1 if >0 else 0), or 'sign' (+1/-1).
    """
    p = np.asarray(prices, dtype=float)
    was_1d = p.ndim == 1
    if was_1d:
        p = p[:, None]
    fwd = np.full_like(p, np.nan)
    if p.shape[0] > horizon:
        fwd[:-horizon] = p[horizon:] / np.maximum(p[:-horizon], 1e-12) - 1.0

    if mode == "return":
        out = fwd
    elif mode == "binary":
        out = np.where(np.isnan(fwd), np.nan, (fwd > 0.0).astype(float))
    elif mode == "sign":
        out = np.where(np.isnan(fwd), np.nan, np.where(fwd > 0.0, 1.0, -1.0))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return out[:, 0] if was_1d else out


def triple_barrier_labels(
    prices: np.ndarray,
    horizon: int = 10,
    pt_mult: float = 2.0,
    sl_mult: float = 2.0,
    vol_window: int = 20,
) -> np.ndarray:
    """Triple-Barrier Method labeling for 1D price series.

    Sets symmetric or asymmetric profit-taking (+pt_mult * vol) and stop-loss (-sl_mult * vol)
    barriers with a vertical expiration at `horizon` bars.
    Returns labels in {-1, 0, +1} (NaN where insufficient lookback/lookahead).
    """
    p = np.asarray(prices, dtype=float)
    if p.ndim != 1:
        raise ValueError("triple_barrier_labels expects a 1D price array")
    n = len(p)
    ret = np.concatenate([[0.0], simple_returns(p)])
    labels = np.full(n, np.nan)

    for t in range(vol_window, n - horizon):
        vol = float(np.std(ret[t - vol_window + 1 : t + 1], ddof=1)) * np.sqrt(horizon)
        vol = max(vol, 1e-4)
        upper = pt_mult * vol
        lower = -sl_mult * vol
        path_ret = p[t + 1 : t + horizon + 1] / p[t] - 1.0

        hit_up = np.where(path_ret >= upper)[0]
        hit_dn = np.where(path_ret <= lower)[0]
        first_up = int(hit_up[0]) if len(hit_up) > 0 else horizon + 1
        first_dn = int(hit_dn[0]) if len(hit_dn) > 0 else horizon + 1

        if first_up < first_dn and first_up < horizon:
            labels[t] = 1.0
        elif first_dn < first_up and first_dn < horizon:
            labels[t] = -1.0
        else:
            # Vertical barrier hit: sign if material, else 0
            final_r = float(path_ret[-1])
            labels[t] = 1.0 if final_r > 0.25 * vol else (-1.0 if final_r < -0.25 * vol else 0.0)
    return labels


class FinancialSentimentAnalyzer:
    """Bilingual (English + Korean) financial lexicon sentiment scorer for news/headline alpha."""

    POSITIVE_WORDS: ClassVar[dict[str, float]] = {
        # English financial positive terms
        "beat": 1.4, "beats": 1.4, "surge": 1.6, "surges": 1.6, "rally": 1.5,
        "growth": 1.2, "strong": 1.2, "bullish": 1.8, "upgrade": 1.6, "upgraded": 1.6,
        "profit": 1.2, "record": 1.3, "outperform": 1.5, "optimistic": 1.3,
        "expansion": 1.2, "recovery": 1.3, "dividend": 1.0, "buyback": 1.3,
        "approval": 1.3, "breakthrough": 1.5, "gain": 1.1, "gains": 1.1, "soar": 1.6,
        # Korean financial positive terms
        "상승": 1.3, "급등": 1.7, "호실적": 1.7, "성장": 1.3, "강세": 1.5,
        "상향": 1.5, "흑자": 1.4, "최고치": 1.5, "반등": 1.3, "호재": 1.6,
        "매수": 1.1, "확대": 1.1, "개선": 1.3, "돌파": 1.3, "긍정": 1.2,
    }

    NEGATIVE_WORDS: ClassVar[dict[str, float]] = {
        # English financial negative terms
        "miss": 1.4, "misses": 1.4, "plunge": 1.7, "crash": 2.0, "selloff": 1.6,
        "bearish": 1.8, "downgrade": 1.6, "downgraded": 1.6, "loss": 1.3, "losses": 1.3,
        "recession": 1.8, "inflation": 1.1, "default": 2.0, "lawsuit": 1.4, "probe": 1.3,
        "warning": 1.4, "cut": 1.1, "decline": 1.2, "weak": 1.2, "drop": 1.2,
        "slump": 1.5, "fear": 1.3, "volatility": 0.9, "risk": 0.8, "layoffs": 1.3,
        # Korean financial negative terms
        "하락": 1.3, "급락": 1.8, "악재": 1.7, "적자": 1.5, "약세": 1.5,
        "하향": 1.5, "침체": 1.7, "우려": 1.3, "부진": 1.4, "리스크": 1.0,
        "위기": 1.8, "충격": 1.5, "매도": 1.1, "감소": 1.1, "손실": 1.4,
    }

    NEGATORS: ClassVar[set[str]] = {"not", "no", "never", "without", "unlikely", "않", "없", "아니"}

    def score_text(self, text: str) -> dict[str, float]:
        """Return sentiment scores {'compound', 'positive', 'negative'} with compound in [-1, 1]."""
        tokens = re.findall(r"[A-Za-z]+|[가-힣]+", text.lower())
        pos_sum = 0.0
        neg_sum = 0.0

        for idx, tok in enumerate(tokens):
            negated = idx > 0 and tokens[idx - 1] in self.NEGATORS
            p_val = self.POSITIVE_WORDS.get(tok, 0.0)
            n_val = self.NEGATIVE_WORDS.get(tok, 0.0)
            # Substring match for Korean compound words (e.g., "호실적을" -> "호실적")
            if p_val == 0.0 and n_val == 0.0 and any("\uac00" <= ch <= "\ud7a3" for ch in tok):
                for kw, w in self.POSITIVE_WORDS.items():
                    if kw in tok:
                        p_val = w
                        break
                if p_val == 0.0:
                    for kw, w in self.NEGATIVE_WORDS.items():
                        if kw in tok:
                            n_val = w
                            break

            if negated:
                p_val, n_val = n_val * 0.8, p_val * 0.8
            pos_sum += p_val
            neg_sum += n_val

        raw = pos_sum - neg_sum
        compound = float(raw / np.sqrt(raw * raw + 9.0))
        return {
            "compound": round(compound, 4),
            "positive": round(pos_sum, 4),
            "negative": round(neg_sum, 4),
        }

    def score_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Compute compound sentiment score array for a list of headlines/texts."""
        return np.array([self.score_text(t)["compound"] for t in texts], dtype=float)
