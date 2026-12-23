"""Tests for openquant.portfolio, openquant.risk, openquant.cli, and openquant.web."""

from pathlib import Path

import numpy as np

from openquant import (
    DriftMonitor,
    GaussianHMM,
    black_litterman,
    cornish_fisher_var,
    cusum_change_points,
    equal_weight,
    estimate_market_impact,
    ewma_covariance,
    expected_shortfall,
    generate_synthetic_market,
    hierarchical_risk_parity,
    historical_var,
    inverse_volatility,
    ks_drift_test,
    ledoit_wolf_shrinkage,
    max_sharpe_optimize,
    mean_variance_optimize,
    minimum_variance,
    monte_carlo_var,
    parametric_var,
    population_stability_index,
    risk_contributions,
    risk_parity,
    run_stress_tests,
    sample_covariance,
    simple_returns,
    twap_schedule,
    vwap_schedule,
)
from openquant.cli import main as cli_main


def test_covariance_and_portfolio_optimizers() -> None:
    m = generate_synthetic_market(n_days=400, seed=42)
    rets = simple_returns(m.close)
    mu = np.mean(rets, axis=0) * 252.0

    c_samp = sample_covariance(rets)
    c_ewma = ewma_covariance(rets)
    c_lw, delta = ledoit_wolf_shrinkage(rets)
    assert c_samp.shape == (8, 8)
    assert c_ewma.shape == (8, 8)
    assert 0.0 <= delta <= 1.0
    np.testing.assert_allclose(c_lw, c_lw.T)

    w_eq = equal_weight(8)
    w_iv = inverse_volatility(c_lw)
    w_mv = minimum_variance(c_lw, max_weight=0.35)
    w_mvo = mean_variance_optimize(mu, c_lw, risk_aversion=3.0, max_weight=0.35)
    w_ms = max_sharpe_optimize(mu, c_lw, max_weight=0.35)
    w_rp = risk_parity(c_lw)
    w_hrp = hierarchical_risk_parity(c_lw)

    for w in (w_eq, w_iv, w_mv, w_mvo, w_ms, w_rp, w_hrp):
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert np.all(w >= -1e-8)

    # Min variance must have lower or equal variance than equal weight
    assert float(w_mv @ c_lw @ w_mv) <= float(w_eq @ c_lw @ w_eq) + 1e-8

    # Risk Parity must produce nearly equal % risk contributions (1/N each)
    rc_rp = risk_contributions(w_rp, c_lw)
    np.testing.assert_allclose(rc_rp["pct_risk_contribution"], np.full(8, 1.0 / 8), atol=1e-3)

    # Black-Litterman view should tilt weight toward outperformed asset
    P = np.zeros((1, 8))
    P[0, 0] = 1.0
    P[0, 1] = -1.0
    bl = black_litterman(c_lw, w_eq, P=P, Q=np.array([0.08]), max_weight=0.5)
    assert np.isclose(np.sum(bl["weights"]), 1.0, atol=1e-6)
    assert bl["posterior_returns"][0] > bl["prior_returns"][0]

    # Execution models
    tca = estimate_market_impact(1_000_000, 25_000_000, 0.02)
    assert tca["total_cost_bps"] > tca["spread_cost_bps"]
    assert np.isclose(np.sum(twap_schedule(1000, 5)), 1000.0)
    assert np.isclose(np.sum(vwap_schedule(1000, n_slices=8)), 1000.0)


def test_risk_hmm_cusum_and_drift() -> None:
    m = generate_synthetic_market(n_days=500, seed=42)
    rets = simple_returns(m.close)
    w = equal_weight(8)
    port_r = rets @ w

    v_hist = historical_var(port_r, 0.95)
    v_para = parametric_var(port_r, 0.95)
    v_cf = cornish_fisher_var(port_r, 0.95)
    v_mc = monte_carlo_var(port_r, 0.95, n_sims=5000, seed=42)
    cvar = expected_shortfall(port_r, 0.95)
    cvar_p = expected_shortfall(port_r, 0.95, method="parametric")

    assert v_hist > 0 and v_para > 0 and v_cf > 0 and v_mc > 0
    assert cvar >= v_hist - 1e-9
    assert cvar_p >= v_para - 1e-9

    stress = run_stress_tests(w, m.symbols, rets)
    assert "equity_crash_2008_style" in stress
    assert stress["equity_crash_2008_style"]["portfolio_return"] < 0

    hmm = GaussianHMM(n_states=3, max_iter=30).fit(port_r)
    states = hmm.predict(port_r)
    proba = hmm.predict_proba(port_r)
    assert states.shape == port_r.shape
    assert proba.shape == (len(port_r), 3)
    np.testing.assert_allclose(np.sum(proba, axis=1), 1.0, atol=1e-6)
    # States sorted by ascending variance
    assert hmm.vars_[0] <= hmm.vars_[1] <= hmm.vars_[2]

    cps = cusum_change_points(port_r, threshold_sigma=3.5)
    assert isinstance(cps, list)

    # Drift monitor detects shifted distribution
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=(300, 2))
    same = rng.normal(0.0, 1.0, size=(300, 2))
    shifted = rng.normal(1.2, 1.5, size=(300, 2))
    assert population_stability_index(base[:, 0], same[:, 0]) < 0.15
    assert population_stability_index(base[:, 0], shifted[:, 0]) > 0.25
    assert ks_drift_test(base[:, 0], shifted[:, 0])["drift_detected"] is True

    mon = DriftMonitor()
    rep = mon.evaluate(base, shifted, feature_names=["f1", "f2"])
    assert rep["needs_retrain"] is True


def test_cli_subcommands(tmp_path: Path) -> None:
    report_path = tmp_path / "tearsheet.md"
    assert cli_main(["demo", "--days", "220", "--report", str(report_path)]) == 0
    assert report_path.exists()
    assert cli_main(["backtest", "--strategy", "risk_parity", "--days", "220"]) == 0
    assert cli_main(["optimize", "--method", "hrp", "--days", "220"]) == 0
    assert cli_main(["risk", "--days", "220"]) == 0
    assert cli_main(["sentiment", "Strong profit growth rally"]) == 0


def test_web_api() -> None:
    from fastapi.testclient import TestClient

    from openquant.web import create_app

    client = TestClient(create_app())
    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    r_bt = client.post("/api/backtest", json={"strategy": "risk_parity", "days": 220})
    assert r_bt.status_code == 200
    body = r_bt.json()
    assert "metrics" in body and "latest_regime" in body

    r_opt = client.post("/api/optimize", json={"method": "hrp", "days": 220})
    assert r_opt.status_code == 200
    assert abs(sum(r_opt.json()["weights"].values()) - 1.0) < 0.01

    r_sent = client.post("/api/sentiment", json={"text": "호실적 달성으로 주가 급등"})
    assert r_sent.status_code == 200
    assert r_sent.json()["compound"] > 0
