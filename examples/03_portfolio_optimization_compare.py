"""Example 3: Portfolio Optimization Suite — MVO, Risk Parity, HRP, Black-Litterman & TCA."""

import numpy as np

from openquant import (
    black_litterman,
    equal_weight,
    estimate_market_impact,
    generate_synthetic_market,
    hierarchical_risk_parity,
    ledoit_wolf_shrinkage,
    max_sharpe_optimize,
    minimum_variance,
    risk_contributions,
    risk_parity,
    simple_returns,
    vwap_schedule,
)


def main() -> None:
    market = generate_synthetic_market(n_days=504, seed=42)
    rets = simple_returns(market.close)
    cov, delta = ledoit_wolf_shrinkage(rets)
    mu = np.mean(rets, axis=0) * 252.0

    # Black-Litterman with an AI model view: TECH outperforms ENERGY by +4% annualized
    P = np.zeros((1, market.n_assets))
    P[0, market.symbols.index("TECH")] = 1.0
    P[0, market.symbols.index("ENERGY")] = -1.0
    Q = np.array([0.04])
    bl = black_litterman(cov, equal_weight(market.n_assets), P=P, Q=Q, max_weight=0.35)

    portfolios = {
        "Equal Weight": equal_weight(market.n_assets),
        "Min Variance": minimum_variance(cov, max_weight=0.35),
        "Max Sharpe": max_sharpe_optimize(mu, cov, max_weight=0.35),
        "Risk Parity": risk_parity(cov),
        "HRP": hierarchical_risk_parity(cov),
        "Black-Litterman": bl["weights"],
    }

    print(f"Ledoit-Wolf Shrinkage Intensity: {delta:.3f}\n")
    header = f"{'Method':<16} {'Vol':>7}  " + " ".join(f"{s:>7}" for s in market.symbols)
    print(header)
    print("-" * len(header))
    for name, w in portfolios.items():
        rc = risk_contributions(w, cov)
        w_str = " ".join(f"{x*100:>6.1f}%" for x in w)
        print(f"{name:<16} {rc['portfolio_volatility']*100:>6.2f}%  {w_str}")

    # Execution cost (TCA) & VWAP slicing example
    tca = estimate_market_impact(order_notional=500_000, adv_notional=20_000_000, daily_volatility=0.018)
    slices = vwap_schedule(total_shares=10_000, n_slices=6)
    print(f"\nEstimated Market Impact (TCA): {tca['total_cost_bps']:.2f} bps (${tca['expected_cost_notional']:.2f})")
    print("VWAP 6-slice schedule (shares):", np.round(slices, 1).tolist())


if __name__ == "__main__":
    main()
