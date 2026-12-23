"""Example 1: Quickstart — Compare classic and AI quant strategies in 25 lines."""

import numpy as np

from openquant import (
    STRATEGY_REGISTRY,
    BacktestConfig,
    Backtester,
    generate_synthetic_market,
    simple_returns,
)


def main() -> None:
    market = generate_synthetic_market(n_days=756, seed=42)
    bm_returns = np.mean(simple_returns(market.close), axis=1)

    bt = Backtester(
        BacktestConfig(
            initial_capital=100_000.0,
            commission_bps=5.0,
            slippage_bps=3.0,
            rebalance_every=10,
        )
    )

    print(f"{'Strategy':<18} {'CAGR':>8} {'Vol':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8}")
    print("-" * 64)
    for name, factory in STRATEGY_REGISTRY.items():
        res = bt.run(market, factory(), warmup=90, benchmark_returns=bm_returns)
        m = res.metrics
        print(
            f"{name:<18} {m['cagr']*100:>7.2f}% {m['annualized_volatility']*100:>7.2f}% "
            f"{m['sharpe_ratio']:>8.3f} {m['max_drawdown']*100:>7.2f}% {m['calmar_ratio']:>8.3f}"
        )


if __name__ == "__main__":
    main()
