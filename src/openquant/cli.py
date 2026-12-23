"""Command-line interface (`openquant`) for accessible quant research, optimization, and risk analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from openquant.backtest import (
    BacktestConfig,
    Backtester,
    bootstrap_sharpe_pvalue,
    generate_markdown_report,
)
from openquant.data import MarketData, generate_synthetic_market, simple_returns
from openquant.features import FinancialSentimentAnalyzer
from openquant.portfolio import (
    equal_weight,
    hierarchical_risk_parity,
    inverse_volatility,
    ledoit_wolf_shrinkage,
    max_sharpe_optimize,
    mean_variance_optimize,
    minimum_variance,
    risk_contributions,
    risk_parity,
)
from openquant.risk import (
    GaussianHMM,
    cornish_fisher_var,
    expected_shortfall,
    historical_var,
    parametric_var,
    run_stress_tests,
)
from openquant.strategies import STRATEGY_REGISTRY
from openquant.yahoo import fetch_yahoo_prices


def _load_market(csv_path: str | None, days: int = 756, seed: int = 42) -> MarketData:
    if csv_path:
        return MarketData.from_csv(csv_path)
    return generate_synthetic_market(n_days=days, seed=seed)


def _print_table(title: str, headers: list[str], rows: list[list[str]]) -> None:
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title=title, show_lines=False)
        for i, h in enumerate(headers):
            table.add_column(h, justify="left" if i == 0 else "right")
        for r in rows:
            table.add_row(*r)
        console.print(table)
    except ImportError:
        print(f"\n=== {title} ===")
        widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
        fmt = "  ".join(f"{{:{w}}}" if i == 0 else f"{{:>{w}}}" for i, w in enumerate(widths))
        print(fmt.format(*headers))
        print("-" * (sum(widths) + 2 * (len(widths) - 1)))
        for r in rows:
            print(fmt.format(*r))


def cmd_demo(args: argparse.Namespace) -> int:
    market = _load_market(args.csv, days=args.days, seed=args.seed)
    cfg = BacktestConfig(
        initial_capital=args.capital,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        rebalance_every=args.rebalance,
    )
    bt = Backtester(cfg)
    bm_rets = np.mean(simple_returns(market.close), axis=1)

    strategies = ["equal_weight", "momentum", "risk_parity", "hrp", "ai_alpha_mvo", "regime_adaptive"]
    rows: list[list[str]] = []
    results = {}
    for name in strategies:
        res = bt.run(market, STRATEGY_REGISTRY[name](), warmup=90, benchmark_returns=bm_rets)
        results[name] = res
        m = res.metrics
        rows.append(
            [
                name,
                f"{m['cagr']*100:.2f}%",
                f"{m['annualized_volatility']*100:.2f}%",
                f"{m['sharpe_ratio']:.3f}",
                f"{m['sortino_ratio']:.3f}",
                f"{m['max_drawdown']*100:.2f}%",
                f"{m['calmar_ratio']:.3f}",
                f"{m['var_95_daily']*100:.2f}%",
            ]
        )

    _print_table(
        f"OpenQuant AI — Strategy Benchmark ({market.dates[0]} to {market.dates[-1]})",
        ["Strategy", "CAGR", "Ann Vol", "Sharpe", "Sortino", "Max DD", "Calmar", "VaR 95%"],
        rows,
    )

    # HMM Market Regime Summary
    hmm = GaussianHMM(n_states=3).fit(bm_rets)
    states = hmm.predict(bm_rets)
    labels = ["Calm / Bull", "Normal / Sideways", "High-Vol / Crisis"]
    reg_rows = []
    for s in range(3):
        pct = float(np.mean(states == s) * 100.0)
        ann_mu = float(hmm.means_[s] * 252 * 100.0)
        ann_vol = float(np.sqrt(hmm.vars_[s] * 252) * 100.0)
        reg_rows.append([labels[s], f"{pct:.1f}%", f"{ann_mu:+.2f}%", f"{ann_vol:.2f}%"])
    _print_table("HMM Detected Market Regimes", ["Regime", "Share", "Ann Return", "Ann Vol"], reg_rows)

    if args.report:
        best_name = max(results, key=lambda k: results[k].metrics["sharpe_ratio"])
        md = generate_markdown_report(f"OpenQuant AI Tearsheet — {best_name}", results[best_name])
        Path(args.report).write_text(md, encoding="utf-8")
        print(f"\nSaved Markdown tearsheet to {args.report}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    if args.strategy not in STRATEGY_REGISTRY:
        print(f"Unknown strategy '{args.strategy}'. Available: {', '.join(STRATEGY_REGISTRY)}", file=sys.stderr)
        return 1
    market = _load_market(args.csv, days=args.days, seed=args.seed)
    cfg = BacktestConfig(
        initial_capital=args.capital,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        rebalance_every=args.rebalance,
        max_drawdown_stop=args.dd_stop,
    )
    bm_rets = np.mean(simple_returns(market.close), axis=1)
    res = Backtester(cfg).run(market, STRATEGY_REGISTRY[args.strategy](), warmup=args.warmup, benchmark_returns=bm_rets)
    sig = bootstrap_sharpe_pvalue(res.returns)

    rows = [[k, f"{v:.4f}"] for k, v in res.metrics.items()]
    rows.append(["bootstrap_p_value", f"{sig['p_value']:.4f}"])
    _print_table(f"Backtest Result — {args.strategy}", ["Metric", "Value"], rows)

    if args.report:
        md = generate_markdown_report(f"Backtest Report — {args.strategy}", res)
        Path(args.report).write_text(md, encoding="utf-8")
        print(f"Saved report to {args.report}")
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    market = _load_market(args.csv, days=args.days, seed=args.seed)
    rets = simple_returns(market.close)
    cov, delta = ledoit_wolf_shrinkage(rets)
    mu = np.mean(rets, axis=0) * 252.0

    methods = {
        "equal_weight": lambda: equal_weight(market.n_assets),
        "inverse_vol": lambda: inverse_volatility(cov),
        "min_variance": lambda: minimum_variance(cov, max_weight=args.max_weight),
        "mvo": lambda: mean_variance_optimize(mu, cov, risk_aversion=args.risk_aversion, max_weight=args.max_weight),
        "max_sharpe": lambda: max_sharpe_optimize(mu, cov, max_weight=args.max_weight),
        "risk_parity": lambda: risk_parity(cov),
        "hrp": lambda: hierarchical_risk_parity(cov),
    }
    if args.method not in methods:
        print(f"Unknown method '{args.method}'. Choose from: {', '.join(methods)}", file=sys.stderr)
        return 1

    w = methods[args.method]()
    rc = risk_contributions(w, cov)
    rows = []
    for sym, wi, prc in zip(market.symbols, w, rc["pct_risk_contribution"]):
        rows.append([sym, f"{wi*100:.2f}%", f"{prc*100:.2f}%"])
    _print_table(
        f"Portfolio Optimization ({args.method}, LW shrinkage={delta:.2f}, Port Vol={rc['portfolio_volatility']*100:.2f}%)",
        ["Asset", "Weight", "Risk Contrib"],
        rows,
    )
    return 0


def cmd_risk(args: argparse.Namespace) -> int:
    market = _load_market(args.csv, days=args.days, seed=args.seed)
    rets = simple_returns(market.close)
    w = equal_weight(market.n_assets)
    port_r = rets @ w

    risk_rows = [
        ["Historical VaR (95%)", f"{historical_var(port_r, 0.95)*100:.2f}%"],
        ["Parametric VaR (95%)", f"{parametric_var(port_r, 0.95)*100:.2f}%"],
        ["Cornish-Fisher VaR (95%)", f"{cornish_fisher_var(port_r, 0.95)*100:.2f}%"],
        ["Expected Shortfall / CVaR (95%)", f"{expected_shortfall(port_r, 0.95)*100:.2f}%"],
        ["Historical VaR (99%)", f"{historical_var(port_r, 0.99)*100:.2f}%"],
        ["Expected Shortfall / CVaR (99%)", f"{expected_shortfall(port_r, 0.99)*100:.2f}%"],
    ]
    _print_table("Portfolio Tail Risk Analytics", ["Metric", "Daily Loss"], risk_rows)

    stress = run_stress_tests(w, market.symbols, rets)
    s_rows = [[k, f"{v['portfolio_return']*100:+.2f}%", f"{v['loss_pct']:.2f}%"] for k, v in stress.items()]
    _print_table("Stress Testing & Crisis Scenarios", ["Scenario", "Portfolio Return", "Loss"], s_rows)
    return 0


def cmd_sentiment(args: argparse.Namespace) -> int:
    analyzer = FinancialSentimentAnalyzer()
    res = analyzer.score_text(args.text)
    print(json.dumps({"text": args.text, **res}, ensure_ascii=False, indent=2))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    market = fetch_yahoo_prices(args.tickers.split(","), range_period=args.period)
    out = market.to_csv(args.out)
    print(f"Saved {market.n_periods} rows x {market.n_assets} symbols ({', '.join(market.symbols)}) to {out}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn

        from openquant.web import create_app
    except ImportError as exc:
        print("Web dashboard requires optional extras: pip install 'openquant-ai[web]'", file=sys.stderr)
        print(f"Detail: {exc}", file=sys.stderr)
        return 1
    app = create_app()
    print(f"Starting OpenQuant AI Lab at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openquant",
        description="OpenQuant AI — Accessible Quantitative Finance & AI Investing Toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full multi-strategy quant benchmark & HMM regime analysis")
    p_demo.add_argument("--csv", type=str, default=None, help="Path to wide close-prices CSV (date,SYM1,...)")
    p_demo.add_argument("--days", type=int, default=756, help="Synthetic market length in trading days")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--capital", type=float, default=100_000.0)
    p_demo.add_argument("--commission-bps", type=float, default=5.0)
    p_demo.add_argument("--slippage-bps", type=float, default=3.0)
    p_demo.add_argument("--rebalance", type=int, default=10)
    p_demo.add_argument("--report", type=str, default=None, help="Optional output path for Markdown tearsheet")
    p_demo.set_defaults(func=cmd_demo)

    p_bt = sub.add_parser("backtest", help="Backtest a specific quant strategy")
    p_bt.add_argument("--strategy", type=str, default="ai_alpha_mvo", choices=list(STRATEGY_REGISTRY))
    p_bt.add_argument("--csv", type=str, default=None)
    p_bt.add_argument("--days", type=int, default=756)
    p_bt.add_argument("--seed", type=int, default=42)
    p_bt.add_argument("--capital", type=float, default=100_000.0)
    p_bt.add_argument("--commission-bps", type=float, default=5.0)
    p_bt.add_argument("--slippage-bps", type=float, default=3.0)
    p_bt.add_argument("--rebalance", type=int, default=10)
    p_bt.add_argument("--warmup", type=int, default=90)
    p_bt.add_argument("--dd-stop", type=float, default=None, help="Drawdown circuit breaker threshold (e.g. 0.15)")
    p_bt.add_argument("--report", type=str, default=None)
    p_bt.set_defaults(func=cmd_backtest)

    p_opt = sub.add_parser("optimize", help="Optimize portfolio weights & analyze risk contributions")
    p_opt.add_argument(
        "--method",
        type=str,
        default="risk_parity",
        choices=["equal_weight", "inverse_vol", "min_variance", "mvo", "max_sharpe", "risk_parity", "hrp"],
    )
    p_opt.add_argument("--csv", type=str, default=None)
    p_opt.add_argument("--days", type=int, default=504)
    p_opt.add_argument("--seed", type=int, default=42)
    p_opt.add_argument("--max-weight", type=float, default=0.4)
    p_opt.add_argument("--risk-aversion", type=float, default=3.0)
    p_opt.set_defaults(func=cmd_optimize)

    p_risk = sub.add_parser("risk", help="Run VaR/CVaR tail risk & crisis stress tests")
    p_risk.add_argument("--csv", type=str, default=None)
    p_risk.add_argument("--days", type=int, default=504)
    p_risk.add_argument("--seed", type=int, default=42)
    p_risk.set_defaults(func=cmd_risk)

    p_sent = sub.add_parser("sentiment", help="Score financial news headline sentiment (EN/KO)")
    p_sent.add_argument("text", type=str, help="Headline or news text to analyze")
    p_sent.set_defaults(func=cmd_sentiment)

    p_fetch = sub.add_parser("fetch", help="Download real daily prices from Yahoo Finance into CSV")
    p_fetch.add_argument("tickers", type=str, help="Comma-separated tickers e.g. SPY,QQQ,TLT,GLD")
    p_fetch.add_argument("--period", type=str, default="2y", help="Lookback period (6mo, 1y, 2y, 5y)")
    p_fetch.add_argument("--out", type=str, default="prices.csv", help="Output CSV path")
    p_fetch.set_defaults(func=cmd_fetch)

    p_srv = sub.add_parser("serve", help="Launch interactive OpenQuant AI Lab web dashboard")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
