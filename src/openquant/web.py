"""Optional interactive FastAPI web dashboard & REST API for OpenQuant AI."""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from openquant.backtest import BacktestConfig, Backtester
from openquant.data import generate_synthetic_market, simple_returns
from openquant.features import FinancialSentimentAnalyzer
from openquant.portfolio import (
    equal_weight,
    hierarchical_risk_parity,
    ledoit_wolf_shrinkage,
    mean_variance_optimize,
    minimum_variance,
    risk_contributions,
    risk_parity,
)
from openquant.risk import GaussianHMM, expected_shortfall, historical_var, run_stress_tests
from openquant.strategies import STRATEGY_REGISTRY


class BacktestRequest(BaseModel):
    strategy: str = Field(default="ai_alpha_mvo")
    days: int = Field(default=600, ge=180, le=2500)
    seed: int = Field(default=42)
    rebalance_every: int = Field(default=10, ge=1, le=63)
    commission_bps: float = Field(default=5.0, ge=0.0, le=100.0)
    slippage_bps: float = Field(default=3.0, ge=0.0, le=100.0)


class OptimizeRequest(BaseModel):
    method: str = Field(default="risk_parity")
    days: int = Field(default=504, ge=120, le=2500)
    seed: int = Field(default=42)
    max_weight: float = Field(default=0.40, ge=0.15, le=1.0)


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1)


INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OpenQuant AI Lab</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --good:#34d399; --bad:#f87171; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1100px; margin:0 auto; padding:24px; }
  h1 { margin:0 0 6px; font-size:1.75rem; }
  .sub { color:var(--muted); margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:16px; }
  .card { background:var(--card); border-radius:12px; padding:18px; border:1px solid #334155; }
  label { display:block; font-size:0.85rem; color:var(--muted); margin-top:10px; }
  select,input,button { width:100%; box-sizing:border-box; padding:8px 10px; margin-top:4px; border-radius:8px; border:1px solid #475569; background:#0f172a; color:var(--text); }
  button { background:var(--accent); color:#0f172a; font-weight:700; cursor:pointer; border:none; margin-top:14px; }
  button:hover { opacity:0.9; }
  table { width:100%; border-collapse:collapse; margin-top:10px; font-size:0.9rem; }
  th,td { padding:6px 8px; border-bottom:1px solid #334155; text-align:right; }
  th:first-child,td:first-child { text-align:left; }
  .kpi { font-size:1.4rem; font-weight:700; color:var(--good); }
  svg { width:100%; height:220px; background:#0b1220; border-radius:8px; margin-top:10px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>OpenQuant AI Lab</h1>
  <div class="sub">Interactive AI Quantitative Backtesting, Portfolio Optimization, Risk &amp; HMM Regime Explorer</div>
  <div class="grid">
    <div class="card">
      <h3>Backtest Controls</h3>
      <label>Strategy
        <select id="strategy">
          <option value="ai_alpha_mvo">AI Alpha + MVO (Walk-Forward)</option>
          <option value="regime_adaptive">HMM Regime Adaptive</option>
          <option value="risk_parity">Risk Parity (ERC)</option>
          <option value="hrp">Hierarchical Risk Parity (HRP)</option>
          <option value="momentum">Cross-Sectional Momentum</option>
          <option value="mean_reversion">Mean Reversion</option>
          <option value="min_variance">Minimum Variance</option>
          <option value="equal_weight">Equal Weight (1/N)</option>
        </select>
      </label>
      <label>Trading Days <input id="days" type="number" value="600" min="180" max="2000" /></label>
      <label>Rebalance Every (days) <input id="rebal" type="number" value="10" min="1" max="60" /></label>
      <label>Commission + Slippage (bps) <input id="cost" type="number" value="8" min="0" max="50" /></label>
      <button onclick="runBacktest()">Run Backtest</button>
    </div>
    <div class="card" style="grid-column:span 2;">
      <h3>Equity Curve &amp; Key Metrics</h3>
      <svg id="chart" viewBox="0 0 600 220"></svg>
      <table id="metrics"></table>
    </div>
  </div>
  <div class="grid" style="margin-top:16px;">
    <div class="card">
      <h3>News Sentiment (EN / KO)</h3>
      <input id="headline" value="AI semiconductor firm beats earnings with strong growth outlook" />
      <button onclick="runSentiment()">Analyze Sentiment</button>
      <pre id="sentOut" style="margin-top:10px;color:#38bdf8;"></pre>
    </div>
    <div class="card" style="grid-column:span 2;">
      <h3>Crisis Stress Tests &amp; Current HMM Regime</h3>
      <div id="regimeInfo" style="color:#38bdf8;margin-bottom:8px;"></div>
      <table id="stress"></table>
    </div>
  </div>
</div>
<script>
function drawCurve(vals) {
  const svg = document.getElementById('chart');
  const min = Math.min(...vals), max = Math.max(...vals);
  const span = Math.max(max - min, 1e-6);
  const pts = vals.map((v,i) => {
    const x = 10 + (i / (vals.length - 1)) * 580;
    const y = 205 - ((v - min) / span) * 185;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  svg.innerHTML = `<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="${pts}" />`;
}
async function runBacktest() {
  const cost = Number(document.getElementById('cost').value);
  const payload = {
    strategy: document.getElementById('strategy').value,
    days: Number(document.getElementById('days').value),
    rebalance_every: Number(document.getElementById('rebal').value),
    commission_bps: cost * 0.6,
    slippage_bps: cost * 0.4
  };
  const r = await fetch('/api/backtest', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const d = await r.json();
  drawCurve(d.equity_curve);
  const m = d.metrics;
  const rows = [
    ['CAGR', (m.cagr*100).toFixed(2)+'%'],
    ['Annualized Volatility', (m.annualized_volatility*100).toFixed(2)+'%'],
    ['Sharpe Ratio', m.sharpe_ratio.toFixed(3)],
    ['Sortino Ratio', m.sortino_ratio.toFixed(3)],
    ['Max Drawdown', (m.max_drawdown*100).toFixed(2)+'%'],
    ['Calmar Ratio', m.calmar_ratio.toFixed(3)],
    ['Daily VaR (95%) / CVaR (95%)', (m.var_95_daily*100).toFixed(2)+'% / '+(m.cvar_95_daily*100).toFixed(2)+'%']
  ];
  document.getElementById('metrics').innerHTML = '<tr><th>Metric</th><th>Value</th></tr>' + rows.map(x=>`<tr><td>${x[0]}</td><td>${x[1]}</td></tr>`).join('');
  document.getElementById('regimeInfo').textContent = 'Latest HMM Market Regime: ' + d.latest_regime;
  document.getElementById('stress').innerHTML = '<tr><th>Scenario</th><th>Return</th><th>Loss</th></tr>' +
    Object.entries(d.stress_tests).map(([k,v])=>`<tr><td>${k}</td><td>${(v.portfolio_return*100).toFixed(2)}%</td><td>${v.loss_pct.toFixed(2)}%</td></tr>`).join('');
}
async function runSentiment() {
  const r = await fetch('/api/sentiment', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:document.getElementById('headline').value})});
  document.getElementById('sentOut').textContent = JSON.stringify(await r.json(), null, 2);
}
runBacktest();
</script>
</body>
</html>
"""


def create_app() -> FastAPI:
    app = FastAPI(title="OpenQuant AI Lab", version="0.1.0")
    sentiment_analyzer = FinancialSentimentAnalyzer()

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return INDEX_HTML

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": "0.1.0"}

    @app.post("/api/backtest")
    def api_backtest(req: BacktestRequest) -> dict[str, object]:
        if req.strategy not in STRATEGY_REGISTRY:
            raise HTTPException(status_code=400, detail=f"Unknown strategy: {req.strategy}")
        market = generate_synthetic_market(n_days=req.days, seed=req.seed)
        cfg = BacktestConfig(
            commission_bps=req.commission_bps,
            slippage_bps=req.slippage_bps,
            rebalance_every=req.rebalance_every,
        )
        asset_rets = simple_returns(market.close)
        bm_rets = np.mean(asset_rets, axis=1)
        res = Backtester(cfg).run(market, STRATEGY_REGISTRY[req.strategy](), warmup=90, benchmark_returns=bm_rets)

        hmm = GaussianHMM(n_states=3, max_iter=30).fit(bm_rets)
        latest_state = int(hmm.predict(bm_rets)[-1])
        regime_names = ["Calm / Bull", "Normal / Sideways", "High-Vol / Crisis"]

        avg_w = np.mean(res.weights_history, axis=0)
        stress = run_stress_tests(avg_w, market.symbols, asset_rets)

        return {
            "strategy": req.strategy,
            "dates": res.dates,
            "symbols": res.symbols,
            "equity_curve": [round(float(v), 2) for v in res.equity_curve],
            "metrics": res.metrics,
            "avg_weights": {s: round(float(w), 4) for s, w in zip(res.symbols, avg_w)},
            "latest_regime": regime_names[latest_state],
            "stress_tests": stress,
        }

    @app.post("/api/optimize")
    def api_optimize(req: OptimizeRequest) -> dict[str, object]:
        market = generate_synthetic_market(n_days=req.days, seed=req.seed)
        rets = simple_returns(market.close)
        cov, delta = ledoit_wolf_shrinkage(rets)
        mu = np.mean(rets, axis=0) * 252.0
        methods = {
            "equal_weight": lambda: equal_weight(market.n_assets),
            "min_variance": lambda: minimum_variance(cov, max_weight=req.max_weight),
            "mvo": lambda: mean_variance_optimize(mu, cov, max_weight=req.max_weight),
            "risk_parity": lambda: risk_parity(cov),
            "hrp": lambda: hierarchical_risk_parity(cov),
        }
        if req.method not in methods:
            raise HTTPException(status_code=400, detail=f"Unknown method: {req.method}")
        w = methods[req.method]()
        rc = risk_contributions(w, cov)
        port_r = rets @ w
        return {
            "method": req.method,
            "shrinkage_intensity": round(delta, 4),
            "portfolio_volatility": round(float(rc["portfolio_volatility"]), 4),
            "var_95_daily": round(historical_var(port_r, 0.95), 4),
            "cvar_95_daily": round(expected_shortfall(port_r, 0.95), 4),
            "weights": {s: round(float(x), 4) for s, x in zip(market.symbols, w)},
            "pct_risk_contribution": {
                s: round(float(x), 4) for s, x in zip(market.symbols, rc["pct_risk_contribution"])
            },
        }

    @app.post("/api/sentiment")
    def api_sentiment(req: SentimentRequest) -> dict[str, object]:
        return {"text": req.text, **sentiment_analyzer.score_text(req.text)}

    return app
