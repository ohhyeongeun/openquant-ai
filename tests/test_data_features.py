"""Tests for openquant.data and openquant.features."""

from pathlib import Path

import numpy as np

from openquant import (
    FinancialSentimentAnalyzer,
    MarketData,
    adf_test_stat,
    atr,
    bollinger_bands,
    build_feature_matrix,
    cross_sectional_rank,
    cross_sectional_zscore,
    ema,
    ewma_volatility,
    fixed_horizon_labels,
    fractional_diff,
    garch11_volatility,
    generate_synthetic_market,
    handle_missing,
    log_returns,
    macd,
    mean_reversion_zscore,
    momentum,
    pca_transform,
    realized_volatility,
    rsi,
    simple_returns,
    sma,
    triple_barrier_labels,
    winsorize,
    zscore_normalize,
)


def test_market_data_generation_and_csv_roundtrip(tmp_path: Path) -> None:
    m1 = generate_synthetic_market(n_days=120, seed=42)
    m2 = generate_synthetic_market(n_days=120, seed=42)
    assert m1.n_periods == 120
    assert m1.n_assets == 8
    np.testing.assert_allclose(m1.close, m2.close)

    csv_path = tmp_path / "prices.csv"
    m1.to_csv(csv_path)
    loaded = MarketData.from_csv(csv_path)
    assert loaded.symbols == m1.symbols
    assert loaded.dates == m1.dates
    np.testing.assert_allclose(loaded.close, m1.close, rtol=1e-5)


def test_preprocessing_stationarity_and_volatility() -> None:
    m = generate_synthetic_market(n_days=300, seed=99)
    sr = simple_returns(m.close)
    lr = log_returns(m.close)
    assert sr.shape == (299, 8)
    assert lr.shape == (299, 8)

    # Missing value handling
    arr = m.close[:, 0].copy()
    arr[0] = np.nan
    arr[10] = np.nan
    filled = handle_missing(arr, method="ffill")
    assert not np.any(np.isnan(filled))
    assert filled[10] == filled[9]

    # Winsorize & normalization
    w = winsorize(sr, 2.0, 98.0)
    assert np.max(w) <= np.max(sr)
    zs = zscore_normalize(sr[:, 0], window=20)
    assert np.isnan(zs[0]) and not np.isnan(zs[-1])

    cs_z = cross_sectional_zscore(sr)
    np.testing.assert_allclose(np.mean(cs_z, axis=1), 0.0, atol=1e-6)
    cs_r = cross_sectional_rank(sr)
    assert np.nanmin(cs_r) >= -1.0 - 1e-9 and np.nanmax(cs_r) <= 1.0 + 1e-9

    # Fractional diff & ADF
    fd = fractional_diff(np.log(m.close[:, 0]), d=0.5, threshold=1e-3)
    adf_ret = adf_test_stat(sr[:, 0])
    assert adf_ret["is_stationary_5pct"] is True
    assert np.sum(~np.isnan(fd)) > 100

    # Volatility estimators
    rv = realized_volatility(sr, window=20)
    ev = ewma_volatility(sr)
    gv = garch11_volatility(sr)
    assert rv.shape == sr.shape and ev.shape == sr.shape and gv.shape == sr.shape
    assert np.all(ev > 0) and np.all(gv > 0)


def test_technical_indicators_pca_labels_and_sentiment() -> None:
    m = generate_synthetic_market(n_days=200, seed=11)
    assert sma(m.close, 20).shape == m.close.shape
    assert ema(m.close, 20).shape == m.close.shape

    r = rsi(m.close, 14)
    valid_r = r[~np.isnan(r)]
    assert np.all((valid_r >= 0.0) & (valid_r <= 100.0))

    ml, sl, hist = macd(m.close)
    np.testing.assert_allclose(hist, ml - sl)

    mid, up, lo = bollinger_bands(m.close, 20)
    valid = ~np.isnan(mid)
    assert np.all(up[valid] >= mid[valid])
    assert np.all(mid[valid] >= lo[valid])

    a = atr(m.high, m.low, m.close, 14)
    assert np.all(a[~np.isnan(a)] > 0)

    assert momentum(m.close, 20).shape == m.close.shape
    assert mean_reversion_zscore(m.close, 20).shape == m.close.shape

    tensor, names = build_feature_matrix(m)
    assert tensor.shape[:2] == m.close.shape
    assert tensor.shape[2] == len(names)

    X = simple_returns(m.close)
    proj, comps, evr = pca_transform(X, n_components=3)
    assert proj.shape == (X.shape[0], 3)
    assert comps.shape == (3, X.shape[1])
    assert 0.0 < np.sum(evr) <= 1.0 + 1e-9

    # Labels
    y_ret = fixed_horizon_labels(m.close, horizon=5, mode="return")
    y_bin = fixed_horizon_labels(m.close, horizon=5, mode="binary")
    assert np.all(np.isnan(y_ret[-5:]))
    assert set(np.unique(y_bin[~np.isnan(y_bin)])).issubset({0.0, 1.0})

    tb = triple_barrier_labels(m.close[:, 0], horizon=10)
    assert set(np.unique(tb[~np.isnan(tb)])).issubset({-1.0, 0.0, 1.0})

    # Bilingual Sentiment
    sa = FinancialSentimentAnalyzer()
    pos = sa.score_text("Strong earnings beat and bullish growth rally")
    neg = sa.score_text("Recession fear and crash risk trigger plunge")
    ko_pos = sa.score_text("사상 최대 호실적과 강세로 주가 급등")
    ko_neg = sa.score_text("경기 침체 우려와 실적 부진 악재로 급락")
    assert pos["compound"] > 0.3
    assert neg["compound"] < -0.3
    assert ko_pos["compound"] > 0.3
    assert ko_neg["compound"] < -0.3
    batch = sa.score_batch(["bullish rally", "bearish crash"])
    assert batch[0] > 0 and batch[1] < 0
