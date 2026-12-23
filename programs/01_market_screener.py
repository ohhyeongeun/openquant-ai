"""Program 1: Multi-Factor & AI Alpha Asset Screener.

Scores every asset in a CSV file, live Yahoo Finance ticker list, or synthetic universe
using Momentum, Mean-Reversion, RSI, Low-Volatility, and a strictly causal AI Ridge Alpha model.

Usage:
    python programs/01_market_screener.py
    python programs/01_market_screener.py --csv data/sample_etf_prices.csv
    python programs/01_market_screener.py --tickers SPY,QQQ,IWM,EFA,TLT,GLD,USO,VNQ
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from openquant import (
    MarketData,
    RidgeAlphaModel,
    build_feature_matrix,
    cross_sectional_zscore,
    fixed_horizon_labels,
    generate_synthetic_market,
    momentum,
    rsi,
    simple_returns,
)
from openquant.yahoo import fetch_yahoo_prices


def load_universe(csv_path: str | None, tickers: str | None, period: str) -> MarketData:
    if tickers:
        return fetch_yahoo_prices(tickers.split(","), range_period=period)
    if csv_path:
        return MarketData.from_csv(csv_path)
    default_csv = Path(__file__).resolve().parent.parent / "data" / "sample_etf_prices.csv"
    if default_csv.exists():
        return MarketData.from_csv(default_csv)
    return generate_synthetic_market(n_days=504, seed=42)


def screen_assets(market: MarketData, horizon: int = 5) -> list[dict[str, float | str]]:
    close = market.close
    rets = simple_returns(close)
    feats, _ = build_feature_matrix(market)
    fwd = fixed_horizon_labels(close, horizon=horizon, mode="return")

    # Fit causal Ridge alpha model on history excluding last `horizon` bars
    tr_end = max(60, market.n_periods - horizon)
    X_tr = feats[:tr_end].reshape(-1, feats.shape[2])
    y_tr = fwd[:tr_end].reshape(-1)
    valid = (~np.isnan(y_tr)) & (~np.any(np.isnan(X_tr), axis=1))
    model = RidgeAlphaModel(alpha=15.0).fit(X_tr[valid], y_tr[valid])
    ai_pred = model.predict(np.nan_to_num(feats[-1], nan=0.0))

    mom_20 = momentum(close, lookback=20)[-1]
    mom_60 = momentum(close, lookback=60)[-1]
    rsi_14 = rsi(close, period=14)[-1]
    vol_20 = np.std(rets[-20:], axis=0, ddof=1) * np.sqrt(252)

    # Composite cross-sectional z-score (Momentum + AI Alpha + Low-Vol)
    z_mom = cross_sectional_zscore(mom_60[None, :])[0]
    z_ai = cross_sectional_zscore(ai_pred[None, :])[0]
    z_lowvol = -cross_sectional_zscore(vol_20[None, :])[0]
    composite = 0.40 * z_ai + 0.35 * z_mom + 0.25 * z_lowvol

    rows: list[dict[str, float | str]] = []
    for i, sym in enumerate(market.symbols):
        score = float(composite[i])
        signal = "STRONG BUY" if score >= 0.75 else ("BUY" if score >= 0.15 else ("HOLD" if score >= -0.4 else "AVOID"))
        rows.append(
            {
                "symbol": sym,
                "last_price": float(close[-1, i]),
                "mom_20d_pct": float(mom_20[i] * 100.0),
                "mom_60d_pct": float(mom_60[i] * 100.0),
                "rsi_14": float(rsi_14[i]),
                "ann_vol_pct": float(vol_20[i] * 100.0),
                "ai_5d_pred_pct": float(ai_pred[i] * 100.0),
                "composite_score": score,
                "signal": signal,
            }
        )
    rows.sort(key=lambda r: float(r["composite_score"]), reverse=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenQuant AI — Multi-Factor & AI Alpha Screener")
    parser.add_argument("--csv", type=str, default=None, help="Path to wide close-prices CSV")
    parser.add_argument("--tickers", type=str, default=None, help="Comma-separated Yahoo Finance tickers")
    parser.add_argument("--period", type=str, default="2y", help="Yahoo Finance range (e.g. 1y, 2y)")
    args = parser.parse_args()

    market = load_universe(args.csv, args.tickers, args.period)
    rows = screen_assets(market)

    print(f"\n=== OpenQuant AI Factor Screener (As of {market.dates[-1]}) ===")
    print(f"{'Rank':<5} {'Symbol':<8} {'Price':>9} {'Mom20d':>8} {'Mom60d':>8} {'RSI14':>7} {'AnnVol':>8} {'AI 5d':>8} {'Score':>7}  Signal")
    print("-" * 92)
    for rank, r in enumerate(rows, start=1):
        print(
            f"{rank:<5} {r['symbol']:<8} {r['last_price']:>9.2f} {r['mom_20d_pct']:>+7.2f}% "
            f"{r['mom_60d_pct']:>+7.2f}% {r['rsi_14']:>7.1f} {r['ann_vol_pct']:>7.2f}% "
            f"{r['ai_5d_pred_pct']:>+7.2f}% {r['composite_score']:>+7.2f}  {r['signal']}"
        )


if __name__ == "__main__":
    main()
