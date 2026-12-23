"""Program 3: Standalone Interactive HTML Quant Tearsheet Generator.

Builds a self-contained HTML performance & risk report (zero external CDN dependencies)
featuring SVG equity curves (strategy vs equal-weight benchmark), drawdown underwater chart,
HMM market regime statistics, VaR/CVaR tail risk, crisis stress tests, and statistical significance.

Usage:
    python programs/03_html_tearsheet.py --strategy hrp --out report_hrp.html
    python programs/03_html_tearsheet.py --csv data/sample_etf_prices.csv --strategy ai_alpha_mvo --out report.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from openquant import (
    STRATEGY_REGISTRY,
    BacktestConfig,
    Backtester,
    GaussianHMM,
    MarketData,
    bootstrap_sharpe_pvalue,
    deflated_sharpe_ratio,
    generate_synthetic_market,
    run_stress_tests,
    simple_returns,
)


def _svg_polyline(values: np.ndarray, width: int = 760, height: int = 210, pad: int = 16) -> str:
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    span = max(vmax - vmin, 1e-9)
    n = max(len(values) - 1, 1)
    pts = []
    for i, v in enumerate(values):
        x = pad + (i / n) * (width - 2 * pad)
        y = (height - pad) - ((float(v) - vmin) / span) * (height - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def generate_html_tearsheet(
    market: MarketData,
    strategy_name: str = "hrp",
    rebalance_every: int = 10,
    commission_bps: float = 5.0,
    slippage_bps: float = 3.0,
) -> str:
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{strategy_name}'")

    cfg = BacktestConfig(
        initial_capital=100_000.0,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        rebalance_every=rebalance_every,
    )
    asset_rets = simple_returns(market.close)
    bm_rets = np.mean(asset_rets, axis=1)

    bt = Backtester(cfg)
    res = bt.run(market, STRATEGY_REGISTRY[strategy_name](), warmup=90, benchmark_returns=bm_rets)
    bm_res = bt.run(market, STRATEGY_REGISTRY["equal_weight"](), warmup=90, benchmark_returns=bm_rets)

    # Normalize both curves to 100
    eq_norm = 100.0 * res.equity_curve / res.equity_curve[0]
    bm_norm = 100.0 * bm_res.equity_curve / bm_res.equity_curve[0]
    y_min = float(min(np.min(eq_norm), np.min(bm_norm)))
    y_max = float(max(np.max(eq_norm), np.max(bm_norm)))
    span = max(y_max - y_min, 1e-6)

    def _pts(arr: np.ndarray) -> str:
        n = max(len(arr) - 1, 1)
        return " ".join(
            f"{16 + (i/n)*728:.1f},{194 - ((float(v)-y_min)/span)*178:.1f}" for i, v in enumerate(arr)
        )

    # Drawdown series
    peak = np.maximum.accumulate(res.equity_curve)
    dd_pct = -(1.0 - res.equity_curve / np.maximum(peak, 1e-12)) * 100.0
    dd_pts = _svg_polyline(dd_pct, width=760, height=130, pad=12)

    sig = bootstrap_sharpe_pvalue(res.returns, n_bootstrap=1000)
    dsr = deflated_sharpe_ratio(res.returns, n_trials=len(STRATEGY_REGISTRY))
    avg_w = np.mean(res.weights_history, axis=0)
    stress = run_stress_tests(avg_w, market.symbols, asset_rets)

    hmm = GaussianHMM(n_states=3, max_iter=35).fit(bm_rets)
    states = hmm.predict(bm_rets)
    regime_labels = ["Calm / Bull", "Normal / Sideways", "High-Vol / Crisis"]

    m = res.metrics
    alloc_rows = "".join(
        f"<tr><td>{s}</td><td>{w*100:.2f}%</td><td><div class='bar' style='width:{min(w*100*2.2, 100):.1f}%'></div></td></tr>"
        for s, w in zip(market.symbols, avg_w)
    )
    stress_rows = "".join(
        f"<tr><td>{k}</td><td style='color:{'#34d399' if v['portfolio_return']>=0 else '#f87171'}'>{v['portfolio_return']*100:+.2f}%</td><td>{v['loss_pct']:.2f}%</td></tr>"
        for k, v in stress.items()
    )
    regime_rows = "".join(
        f"<tr><td>{regime_labels[s]}</td><td>{np.mean(states==s)*100:.1f}%</td><td>{hmm.means_[s]*252*100:+.2f}%</td><td>{np.sqrt(hmm.vars_[s]*252)*100:.2f}%</td></tr>"
        for s in range(3)
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>OpenQuant AI Tearsheet — {strategy_name}</title>
<style>
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0f172a; color:#e2e8f0; }}
  .wrap {{ max-width:980px; margin:0 auto; padding:28px; }}
  h1 {{ margin:0 0 6px; }}
  .meta {{ color:#94a3b8; margin-bottom:20px; font-size:0.95rem; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; }}
  .kpi .lbl {{ color:#94a3b8; font-size:0.8rem; }}
  .kpi .val {{ font-size:1.35rem; font-weight:700; margin-top:4px; color:#38bdf8; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:18px; margin-bottom:16px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  svg {{ width:100%; background:#0b1220; border-radius:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.9rem; }}
  th,td {{ padding:7px 8px; border-bottom:1px solid #334155; text-align:right; }}
  th:first-child,td:first-child {{ text-align:left; }}
  .bar {{ height:10px; background:#38bdf8; border-radius:5px; }}
  .legend {{ font-size:0.85rem; color:#94a3b8; margin-top:6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>OpenQuant AI Performance Tearsheet — {strategy_name}</h1>
  <div class="meta">Period: {res.dates[0]} to {res.dates[-1]} ({len(res.dates)} trading days) | Rebalance: every {rebalance_every}d | Costs: {commission_bps+slippage_bps:.1f} bps</div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">CAGR</div><div class="val">{m['cagr']*100:+.2f}%</div></div>
    <div class="kpi"><div class="lbl">Sharpe Ratio</div><div class="val">{m['sharpe_ratio']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Sortino Ratio</div><div class="val">{m['sortino_ratio']:.3f}</div></div>
    <div class="kpi"><div class="lbl">Max Drawdown</div><div class="val" style="color:#f87171">{m['max_drawdown']*100:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Daily VaR / CVaR (95%)</div><div class="val">{m['var_95_daily']*100:.2f}% / {m['cvar_95_daily']*100:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Bootstrap p / DSR</div><div class="val">{sig['p_value']:.3f} / {dsr:.2f}</div></div>
  </div>

  <div class="card">
    <h3>Equity Curve (Normalized = 100)</h3>
    <svg viewBox="0 0 760 210">
      <polyline fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4,4" points="{_pts(bm_norm)}" />
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{_pts(eq_norm)}" />
    </svg>
    <div class="legend"><span style="color:#38bdf8">━━ {strategy_name}</span> &nbsp;&nbsp; <span style="color:#94a3b8">- - - Equal-Weight Benchmark</span> (Range: {y_min:.1f} to {y_max:.1f})</div>
  </div>

  <div class="card">
    <h3>Underwater Drawdown (%)</h3>
    <svg viewBox="0 0 760 130">
      <polyline fill="none" stroke="#f87171" stroke-width="2" points="{dd_pts}" />
    </svg>
  </div>

  <div class="grid2">
    <div class="card">
      <h3>Average Asset Allocation</h3>
      <table><tr><th>Asset</th><th>Weight</th><th>Share</th></tr>{alloc_rows}</table>
    </div>
    <div class="card">
      <h3>Crisis Stress Tests</h3>
      <table><tr><th>Scenario</th><th>Return</th><th>Loss</th></tr>{stress_rows}</table>
    </div>
  </div>

  <div class="card">
    <h3>HMM Detected Market Regimes (Latest: {regime_labels[int(states[-1])]})</h3>
    <table><tr><th>Regime</th><th>Time Share</th><th>Ann Return</th><th>Ann Volatility</th></tr>{regime_rows}</table>
  </div>
</div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenQuant AI — Standalone HTML Tearsheet Generator")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--strategy", type=str, default="hrp", choices=list(STRATEGY_REGISTRY))
    parser.add_argument("--rebalance", type=int, default=10)
    parser.add_argument("--out", type=str, default="tearsheet.html")
    args = parser.parse_args()

    if args.csv:
        market = MarketData.from_csv(args.csv)
    else:
        default_csv = Path(__file__).resolve().parent.parent / "data" / "sample_etf_prices.csv"
        market = MarketData.from_csv(default_csv) if default_csv.exists() else generate_synthetic_market(756, seed=42)

    html = generate_html_tearsheet(market, strategy_name=args.strategy, rebalance_every=args.rebalance)
    out_path = Path(args.out)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated interactive HTML tearsheet: {out_path.resolve()}")


if __name__ == "__main__":
    main()
