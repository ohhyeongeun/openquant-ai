"""Example 4: Tail Risk (VaR/CVaR), Stress Testing, HMM Regimes, CUSUM & Concept Drift."""

import numpy as np

from openquant import (
    DriftMonitor,
    GaussianHMM,
    cornish_fisher_var,
    cusum_change_points,
    equal_weight,
    expected_shortfall,
    generate_synthetic_market,
    historical_var,
    monte_carlo_var,
    parametric_var,
    run_stress_tests,
    simple_returns,
)


def main() -> None:
    market = generate_synthetic_market(n_days=756, seed=42)
    rets = simple_returns(market.close)
    w = equal_weight(market.n_assets)
    port_r = rets @ w

    print("=== Daily Tail Risk (95% Confidence) ===")
    print(f"Historical VaR     : {historical_var(port_r, 0.95)*100:.2f}%")
    print(f"Parametric VaR     : {parametric_var(port_r, 0.95)*100:.2f}%")
    print(f"Cornish-Fisher VaR : {cornish_fisher_var(port_r, 0.95)*100:.2f}%")
    print(f"Monte Carlo VaR    : {monte_carlo_var(port_r, 0.95)*100:.2f}%")
    print(f"Expected Shortfall : {expected_shortfall(port_r, 0.95)*100:.2f}%")

    print("\n=== Stress Tests ===")
    for name, info in run_stress_tests(w, market.symbols, rets).items():
        print(f"  {name:<26s}: {info['portfolio_return']*100:+6.2f}%")

    hmm = GaussianHMM(n_states=3).fit(port_r)
    states = hmm.predict(port_r)
    cps = cusum_change_points(port_r, threshold_sigma=4.0)
    print("\n=== Regime & Structural Break Detection ===")
    print(f"HMM State Counts (Calm/Normal/Crisis): {[int(np.sum(states == s)) for s in range(3)]}")
    print(f"CUSUM Change-Point Events Detected   : {len(cps)}")

    # Concept Drift Monitoring (First half vs Shifted second half)
    monitor = DriftMonitor(psi_warn=0.10, psi_alert=0.25)
    report = monitor.evaluate(rets[:350], rets[350:] * 1.4, feature_names=market.symbols)
    print("\n=== Drift Monitoring ===")
    print(f"Needs Retrain Alert: {report['needs_retrain']}")
    for sym, stat in list(report["features"].items())[:4]:
        print(f"  {sym:<8s}: PSI={stat['psi']:.4f} KS={stat['ks_stat']:.4f} Status={stat['status']}")


if __name__ == "__main__":
    main()
