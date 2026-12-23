"""Integration tests for the 4 standalone quant programs under programs/."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from openquant import MarketData

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = ROOT / "data" / "sample_etf_prices.csv"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sample_csv_and_market_screener() -> None:
    assert SAMPLE_CSV.exists()
    market = MarketData.from_csv(SAMPLE_CSV)
    assert market.n_periods == 756 and market.n_assets == 8

    screener = _load_module("prog_screener", "programs/01_market_screener.py")
    rows = screener.screen_assets(market)
    assert len(rows) == 8
    scores = [r["composite_score"] for r in rows]
    assert scores == sorted(scores, reverse=True)


def test_rebalance_planner() -> None:
    market = MarketData.from_csv(SAMPLE_CSV)
    planner = _load_module("prog_rebal", "programs/02_rebalance_planner.py")
    plan = planner.build_rebalance_plan(
        market,
        method="risk_parity",
        capital=100_000.0,
        current_shares={"SPY": 50.0, "TLT": 40.0},
    )
    assert len(plan["orders"]) == 8
    total_w = sum(o["target_weight_pct"] for o in plan["orders"])
    assert abs(total_w - 100.0) < 0.2
    assert plan["total_estimated_tca"] >= 0.0


def test_html_tearsheet_generator() -> None:
    market = MarketData.from_csv(SAMPLE_CSV).slice(0, 300)
    ts = _load_module("prog_tearsheet", "programs/03_html_tearsheet.py")
    html = ts.generate_html_tearsheet(market, strategy_name="hrp")
    assert "<!DOCTYPE html>" in html
    assert "<svg" in html
    assert "HMM Detected Market Regimes" in html


def test_regime_drift_watchdog() -> None:
    market = MarketData.from_csv(SAMPLE_CSV)
    wd = _load_module("prog_watchdog", "programs/04_regime_drift_watchdog.py")
    report = wd.run_watchdog(market, recent_days=90)
    assert report["current_regime"] in {"Calm / Bull", "Normal / Sideways", "High-Vol / Crisis"}
    assert abs(sum(report["regime_probabilities"].values()) - 1.0) < 0.01
    assert len(report["drift_by_asset"]) == 8
