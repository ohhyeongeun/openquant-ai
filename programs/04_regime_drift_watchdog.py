"""Program 4: Live Market Regime & Model Concept-Drift Watchdog.

Monitors:
  1. Market Regime Shifts via 3-state Gaussian HMM (Calm / Normal / Crisis) + posterior probabilities
  2. Structural Breakpoints via Symmetric CUSUM filter
  3. Feature/Return Concept Drift via PSI & Kolmogorov-Smirnov (KS) two-sample tests
Outputs actionable JSON/console risk alerts for MLOps retraining and risk-budget scaling.

Usage:
    python programs/04_regime_drift_watchdog.py
    python programs/04_regime_drift_watchdog.py --csv data/sample_etf_prices.csv --recent-days 90
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from openquant import (
    DriftMonitor,
    GaussianHMM,
    MarketData,
    cusum_change_points,
    expected_shortfall,
    generate_synthetic_market,
    historical_var,
    simple_returns,
)


def run_watchdog(market: MarketData, recent_days: int = 90) -> dict[str, object]:
    rets = simple_returns(market.close)
    mkt_r = np.mean(rets, axis=1)

    hmm = GaussianHMM(n_states=3, max_iter=40).fit(mkt_r)
    states = hmm.predict(mkt_r)
    proba = hmm.predict_proba(mkt_r)
    labels = ["Calm / Bull", "Normal / Sideways", "High-Vol / Crisis"]

    latest_state = int(states[-1])
    cps = cusum_change_points(mkt_r, threshold_sigma=3.5)
    recent_cps = [market.dates[c + 1] for c in cps if c >= len(mkt_r) - recent_days]

    split = max(60, len(rets) - recent_days)
    monitor = DriftMonitor(psi_warn=0.10, psi_alert=0.25)
    drift_report = monitor.evaluate(rets[:split], rets[split:], feature_names=market.symbols)

    recommended_risk_scale = 1.0 if latest_state == 0 else (0.85 if latest_state == 1 else 0.50)

    return {
        "as_of": market.dates[-1],
        "current_regime": labels[latest_state],
        "regime_probabilities": {labels[i]: round(float(proba[-1, i]), 4) for i in range(3)},
        "recommended_risk_scale": recommended_risk_scale,
        "recent_var_95_pct": round(historical_var(mkt_r[-recent_days:], 0.95) * 100.0, 2),
        "recent_cvar_95_pct": round(expected_shortfall(mkt_r[-recent_days:], 0.95) * 100.0, 2),
        "recent_cusum_breaks": recent_cps[-5:],
        "model_retrain_recommended": bool(drift_report["needs_retrain"]),
        "drift_by_asset": drift_report["features"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenQuant AI — Regime & Drift Watchdog")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--recent-days", type=int, default=90)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    if args.csv:
        market = MarketData.from_csv(args.csv)
    else:
        default_csv = Path(__file__).resolve().parent.parent / "data" / "sample_etf_prices.csv"
        market = MarketData.from_csv(default_csv) if default_csv.exists() else generate_synthetic_market(756, seed=42)

    report = run_watchdog(market, recent_days=args.recent_days)
    print(f"\n=== OpenQuant AI Watchdog Report (As of {report['as_of']}) ===")
    print(f"Current Market Regime   : {report['current_regime']} {report['regime_probabilities']}")
    print(f"Recommended Risk Scale  : {report['recommended_risk_scale']*100:.0f}%")
    print(f"Recent 95% VaR / CVaR   : {report['recent_var_95_pct']:.2f}% / {report['recent_cvar_95_pct']:.2f}%")
    print(f"Recent CUSUM Breaks     : {report['recent_cusum_breaks']}")
    print(f"Model Retrain Alert     : {report['model_retrain_recommended']}")
    print("\nPer-Asset Concept Drift (PSI / KS):")
    for sym, st in report["drift_by_asset"].items():
        print(f"  {sym:<8s} PSI={st['psi']:.4f}  KS={st['ks_stat']:.4f}  p={st['ks_p_value']:.4f}  [{st['status']}]")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved watchdog report to {args.out_json}")


if __name__ == "__main__":
    main()
