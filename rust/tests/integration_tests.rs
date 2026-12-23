//! Integration tests verifying numerical correctness and Lean-proved invariants in Rust.

use std::path::Path;

use openquant_rs::alpha::{purged_kfold_splits, DecisionStumpBooster, RidgeAlphaModel};
use openquant_rs::backtest::{brinson_attribution, run_strategy_backtest, BacktestConfig};
use openquant_rs::data::{fractional_diff, garch11_volatility, generate_synthetic_market, simple_returns, MarketData};
use openquant_rs::features::{analyze_sentiment, build_feature_matrix, triple_barrier_labels};
use openquant_rs::portfolio::{
    black_litterman, equal_weight, estimate_market_impact, hierarchical_risk_parity,
    ledoit_wolf_shrinkage, max_sharpe_optimize, minimum_variance, risk_contributions, risk_parity,
    twap_schedule, vwap_schedule,
};
use openquant_rs::risk::{
    cornish_fisher_var, cusum_change_points, expected_shortfall, historical_var, ks_drift_test,
    monte_carlo_var, parametric_var, population_stability_index, run_stress_tests, GaussianHMM,
};

#[test]
fn test_lean_invariants_in_rust() {
    // 1. Purged K-Fold zero leakage invariant (matches Lean 4 theorems)
    for (tr, te) in purged_kfold_splits(120, 5, 5, 4) {
        let t_min = *te.iter().min().unwrap();
        let t_max = *te.iter().max().unwrap();
        for &i in &tr {
            assert!(!te.contains(&i));
            if i < t_min {
                assert!(i + 5 < t_min);
            } else {
                assert!(i >= t_max + 1 + 4);
            }
        }
    }

    // 2. Brinson-Fachler exact attribution conservation
    let b = brinson_attribution(&[0.5, 0.3, 0.2], &[0.4, 0.4, 0.2], &[0.12, 0.06, 0.04], &[0.10, 0.05, 0.04]);
    let decomp = b.allocation_effect + b.selection_effect + b.interaction_effect;
    assert!((decomp - b.active_return).abs() < 1e-12);

    // 3. TWAP & VWAP exact share conservation
    let tw: f64 = twap_schedule(10_000.0, 6).iter().sum();
    let vw: f64 = vwap_schedule(10_000.0, 6).iter().sum();
    assert!((tw - 10_000.0).abs() < 1e-9);
    assert!((vw - 10_000.0).abs() < 1e-9);
}

#[test]
fn test_portfolio_optimizers_and_risk_parity_erc() {
    let m = generate_synthetic_market(400, &["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "USO", "VNQ"], 42);
    let rets = simple_returns(&m.close);
    let (cov, delta) = ledoit_wolf_shrinkage(&rets, 252.0);
    assert!((0.0..=1.0).contains(&delta));

    let mu: Vec<f64> = (0..8).map(|j| rets.iter().map(|r| r[j]).sum::<f64>() / (rets.len() as f64) * 252.0).collect();
    let w_eq = equal_weight(8);
    let w_mv = minimum_variance(&cov, 0.0, 0.35);
    let w_ms = max_sharpe_optimize(&mu, &cov, 0.02, 0.0, 0.35);
    let w_rp = risk_parity(&cov);
    let w_hrp = hierarchical_risk_parity(&cov);

    for w in [&w_eq, &w_mv, &w_ms, &w_rp, &w_hrp] {
        let s: f64 = w.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(w.iter().all(|&x| x >= -1e-9));
    }

    // Risk parity must achieve equal % risk contribution (1/8 = 12.5%)
    let rc = risk_contributions(&w_rp, &cov);
    for &p in &rc.pct_risk_contribution {
        assert!((p - 0.125).abs() < 1e-3, "PRC={p}");
    }

    // Black-Litterman view
    let mut p_row = vec![0.0; 8];
    p_row[0] = 1.0;
    p_row[1] = -1.0;
    let (_post_mu, w_bl) = black_litterman(&cov, &w_eq, &[p_row], &[0.06], 2.5, 0.05, 0.4);
    assert!((w_bl.iter().sum::<f64>() - 1.0).abs() < 1e-6);

    let tca = estimate_market_impact(500_000.0, 20_000_000.0, 0.018, 0.15, 2.0);
    assert!(tca.total_cost_bps > 2.0);
}

#[test]
fn test_risk_hmm_drift_and_ml_models() {
    let m = generate_synthetic_market(360, &["A", "B", "C", "D"], 7);
    let rets = simple_returns(&m.close);
    let port_r: Vec<f64> = rets.iter().map(|r| r.iter().sum::<f64>() / 4.0).collect();

    let v_h = historical_var(&port_r, 0.95);
    let v_p = parametric_var(&port_r, 0.95);
    let v_cf = cornish_fisher_var(&port_r, 0.95);
    let v_mc = monte_carlo_var(&port_r, 0.95, 4000, 42);
    let cvar = expected_shortfall(&port_r, 0.95);
    assert!(v_h > 0.0 && v_p > 0.0 && v_cf > 0.0 && v_mc > 0.0);
    assert!(cvar >= v_h - 1e-12); // Matches Lean 4 CVaR >= VaR theorem

    let hmm = GaussianHMM::fit(&port_r, 3, 30);
    assert!(hmm.vars[0] <= hmm.vars[1] && hmm.vars[1] <= hmm.vars[2]);
    assert_eq!(hmm.predict(&port_r).len(), port_r.len());

    let _cps = cusum_change_points(&port_r, 3.5);
    let stress = run_stress_tests(&equal_weight(4), &m.symbols, &rets);
    assert!(stress.len() >= 6);

    // Drift detection
    let base: Vec<f64> = (0..200).map(|i| (i as f64) * 0.01).collect();
    let shifted: Vec<f64> = (0..200).map(|i| 1.0 + (i as f64) * 0.01).collect();
    assert!(population_stability_index(&base, &shifted, 10) > 0.25);
    let (_d, pv) = ks_drift_test(&base, &shifted);
    assert!(pv < 0.05);

    // Features, labeling, ML models & sentiment
    let (feats, names) = build_feature_matrix(&m);
    assert_eq!(feats[0][0].len(), names.len());
    let col0: Vec<f64> = m.close.iter().map(|r| r[0]).collect();
    assert_eq!(triple_barrier_labels(&col0, 10, 2.0, 2.0, 20).len(), col0.len());
    assert_eq!(fractional_diff(&col0, 0.4, 1e-3).len(), col0.len());
    assert_eq!(garch11_volatility(&port_r, 0.08, 0.88, 252.0).len(), port_r.len());

    // Ridge & GBDT fit
    let x: Vec<Vec<f64>> = (0..80).map(|i| vec![(i as f64) * 0.1, ((i * 3) % 7) as f64]).collect();
    let y: Vec<f64> = x.iter().map(|r| 2.0 * r[0] - 0.5 * r[1]).collect();
    let mut ridge = RidgeAlphaModel::new(0.1);
    ridge.fit(&x, &y);
    assert!((ridge.predict_one(&x[40]) - y[40]).abs() < 0.5);

    let mut gbdt = DecisionStumpBooster::new(20, 0.1, 42);
    gbdt.fit(&x, &y);
    assert_eq!(gbdt.predict(&x).len(), 80);

    // EN/KO Sentiment
    assert!(analyze_sentiment("Strong profit growth rally").compound > 0.3);
    assert!(analyze_sentiment("경기 침체 우려와 실적 부진 급락").compound < -0.3);
}

#[test]
fn test_all_strategies_on_sample_csv() {
    let csv = Path::new("../data/sample_etf_prices.csv");
    if !csv.exists() {
        return;
    }
    let market = MarketData::from_csv(csv).unwrap();
    let cfg = BacktestConfig::default();
    for s in ["equal_weight", "momentum", "mean_reversion", "risk_parity", "hrp", "min_variance", "ai_alpha_mvo", "regime_adaptive"] {
        let res = run_strategy_backtest(&market, s, &cfg, 90).unwrap();
        assert_eq!(res.equity_curve.len(), res.returns.len() + 1);
        assert!(res.metrics.max_drawdown >= 0.0 && res.metrics.max_drawdown <= 1.0);
    }
}
