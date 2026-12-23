"""Program 2: Portfolio Rebalance, Order Sheet & TCA Execution Planner.

Computes optimal target weights (Risk Parity, HRP, Minimum Variance, MVO, or Max Sharpe),
calculates exact BUY/SELL share orders from current holdings + cash, estimates market impact (TCA),
and generates a VWAP intraday slicing schedule.

Usage:
    python programs/02_rebalance_planner.py --capital 100000 --method risk_parity
    python programs/02_rebalance_planner.py --csv data/sample_etf_prices.csv --method hrp --capital 50000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from openquant import (
    MarketData,
    equal_weight,
    estimate_market_impact,
    generate_synthetic_market,
    hierarchical_risk_parity,
    ledoit_wolf_shrinkage,
    max_sharpe_optimize,
    mean_variance_optimize,
    minimum_variance,
    risk_contributions,
    risk_parity,
    simple_returns,
    vwap_schedule,
)
from openquant.yahoo import fetch_yahoo_prices


def build_rebalance_plan(
    market: MarketData,
    method: str = "risk_parity",
    capital: float = 100_000.0,
    current_shares: dict[str, float] | None = None,
    max_weight: float = 0.40,
    vwap_slices: int = 6,
) -> dict[str, object]:
    rets = simple_returns(market.close)
    cov, delta = ledoit_wolf_shrinkage(rets)
    mu = np.mean(rets, axis=0) * 252.0
    daily_vol = np.std(rets[-60:], axis=0, ddof=1)

    optimizers = {
        "equal_weight": lambda: equal_weight(market.n_assets),
        "min_variance": lambda: minimum_variance(cov, max_weight=max_weight),
        "mvo": lambda: mean_variance_optimize(mu, cov, risk_aversion=3.0, max_weight=max_weight),
        "max_sharpe": lambda: max_sharpe_optimize(mu, cov, max_weight=max_weight),
        "risk_parity": lambda: risk_parity(cov),
        "hrp": lambda: hierarchical_risk_parity(cov),
    }
    if method not in optimizers:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(optimizers)}")

    target_w = optimizers[method]()
    rc = risk_contributions(target_w, cov)
    prices = market.close[-1]
    held = current_shares or {}

    orders = []
    total_trade_notional = 0.0
    total_tca_cost = 0.0
    for i, sym in enumerate(market.symbols):
        px = float(prices[i])
        cur_sh = float(held.get(sym, 0.0))
        cur_val = cur_sh * px
        tgt_val = capital * float(target_w[i])
        diff_val = tgt_val - cur_val
        diff_sh = diff_val / max(px, 1e-8)
        action = "BUY" if diff_sh > 0.01 else ("SELL" if diff_sh < -0.01 else "HOLD")

        tca = estimate_market_impact(
            order_notional=abs(diff_val),
            adv_notional=max(capital * 50.0, 10_000_000.0),
            daily_volatility=float(daily_vol[i]),
        )
        total_trade_notional += abs(diff_val)
        total_tca_cost += tca["expected_cost_notional"]

        orders.append(
            {
                "symbol": sym,
                "price": round(px, 2),
                "target_weight_pct": round(float(target_w[i] * 100.0), 2),
                "risk_contrib_pct": round(float(rc["pct_risk_contribution"][i] * 100.0), 2),
                "current_shares": round(cur_sh, 2),
                "target_shares": round(tgt_val / max(px, 1e-8), 2),
                "order_shares": round(diff_sh, 2),
                "order_notional": round(diff_val, 2),
                "action": action,
                "est_tca_bps": round(tca["total_cost_bps"], 2),
                "vwap_slices": [round(float(x), 2) for x in vwap_schedule(abs(diff_sh), n_slices=vwap_slices)],
            }
        )

    return {
        "as_of": market.dates[-1],
        "method": method,
        "capital": capital,
        "shrinkage_intensity": round(delta, 4),
        "expected_annual_vol_pct": round(float(rc["portfolio_volatility"] * 100.0), 2),
        "total_trade_notional": round(total_trade_notional, 2),
        "total_estimated_tca": round(total_tca_cost, 2),
        "orders": orders,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenQuant AI — Rebalance & Execution Planner")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--tickers", type=str, default=None)
    parser.add_argument("--method", type=str, default="risk_parity")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--max-weight", type=float, default=0.40)
    parser.add_argument("--holdings-json", type=str, default=None, help='JSON dict e.g. \'{"SPY": 50}\'')
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if args.tickers:
        market = fetch_yahoo_prices(args.tickers.split(","))
    elif args.csv:
        market = MarketData.from_csv(args.csv)
    else:
        default_csv = Path(__file__).resolve().parent.parent / "data" / "sample_etf_prices.csv"
        market = MarketData.from_csv(default_csv) if default_csv.exists() else generate_synthetic_market(504, seed=42)

    holdings = json.loads(args.holdings_json) if args.holdings_json else {}
    plan = build_rebalance_plan(
        market, method=args.method, capital=args.capital, current_shares=holdings, max_weight=args.max_weight
    )

    print(
        f"\n=== Rebalance Plan ({plan['method']}) | As of {plan['as_of']} | "
        f"Capital=${plan['capital']:,.0f} | Est Vol={plan['expected_annual_vol_pct']:.2f}% ==="
    )
    print(f"{'Symbol':<8} {'Price':>8} {'Weight':>8} {'Risk%':>7} {'Action':<6} {'OrderSh':>9} {'Notional':>11} {'TCA(bps)':>9}")
    print("-" * 76)
    for o in plan["orders"]:
        print(
            f"{o['symbol']:<8} {o['price']:>8.2f} {o['target_weight_pct']:>7.2f}% "
            f"{o['risk_contrib_pct']:>6.2f}% {o['action']:<6} {o['order_shares']:>+9.2f} "
            f"{o['order_notional']:>+11.2f} {o['est_tca_bps']:>9.2f}"
        )
    print(f"\nTotal Trade Notional: ${plan['total_trade_notional']:,.2f} | Est. Execution Cost: ${plan['total_estimated_tca']:,.2f}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"Saved order plan JSON to {args.out_json}")


if __name__ == "__main__":
    main()
