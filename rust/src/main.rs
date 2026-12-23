//! Native Rust CLI (`openquant-rs`) implementing all quant workflows at native C-level speed.

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use openquant_rs::alpha::RidgeAlphaModel;
use openquant_rs::backtest::{generate_html_tearsheet, run_strategy_backtest, BacktestConfig};
use openquant_rs::data::{
    cross_sectional_zscore_row, generate_synthetic_market, mean, simple_returns, std_dev, MarketData,
};
use openquant_rs::features::{
    analyze_sentiment, build_feature_matrix, fixed_horizon_labels, momentum_1d, rsi_1d,
};
use openquant_rs::portfolio::{
    equal_weight, estimate_market_impact, hierarchical_risk_parity, ledoit_wolf_shrinkage,
    max_sharpe_optimize, mean_variance_optimize, minimum_variance, risk_contributions, risk_parity,
};
use openquant_rs::risk::{
    cornish_fisher_var, cusum_change_points, expected_shortfall, historical_var, ks_drift_test,
    monte_carlo_var, parametric_var, population_stability_index, run_stress_tests, GaussianHMM,
};

fn load_market(csv_opt: Option<&str>, days: usize) -> MarketData {
    if let Some(p) = csv_opt {
        return MarketData::from_csv(p).expect("Failed to load CSV");
    }
    for candidate in ["data/sample_etf_prices.csv", "../data/sample_etf_prices.csv"] {
        if Path::new(candidate).exists() {
            return MarketData::from_csv(candidate).expect("Failed to load sample CSV");
        }
    }
    generate_synthetic_market(days, &["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD", "USO", "VNQ"], 2026)
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn cmd_demo(args: &[String]) {
    let csv = arg_val(args, "--csv");
    let days = arg_val(args, "--days").and_then(|s| s.parse().ok()).unwrap_or(756);
    let market = load_market(csv.as_deref(), days);
    let cfg = BacktestConfig::default();

    let t0 = Instant::now();
    println!(
        "\n=== OpenQuant RS — Native Rust Strategy Benchmark ({} to {}) ===",
        market.dates.first().unwrap(),
        market.dates.last().unwrap()
    );
    println!("{:<18} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}", "Strategy", "CAGR", "AnnVol", "Sharpe", "Sortino", "MaxDD", "VaR95");
    println!("{}", "-".repeat(72));
    for strat in ["equal_weight", "momentum", "mean_reversion", "risk_parity", "hrp", "min_variance", "ai_alpha_mvo", "regime_adaptive"] {
        let res = run_strategy_backtest(&market, strat, &cfg, 90).expect("backtest failed");
        let m = &res.metrics;
        println!(
            "{:<18} {:>+7.2}% {:>7.2}% {:>8.3} {:>8.3} {:>7.2}% {:>7.2}%",
            strat,
            m.cagr * 100.0,
            m.annualized_volatility * 100.0,
            m.sharpe_ratio,
            m.sortino_ratio,
            m.max_drawdown * 100.0,
            m.var_95_daily * 100.0
        );
    }
    println!("\nCompleted all 8 strategies in {:.2} ms!", t0.elapsed().as_secs_f64() * 1000.0);
}

fn cmd_screen(args: &[String]) {
    let csv = arg_val(args, "--csv");
    let market = load_market(csv.as_deref(), 504);
    let n = market.n_assets();
    let t_len = market.n_periods();
    let rets = simple_returns(&market.close);
    let (feats, _) = build_feature_matrix(&market);
    let fwd = fixed_horizon_labels(&market.close, 5);

    let tr_end = t_len.saturating_sub(5);
    let mut x_tr = Vec::new();
    let mut y_tr = Vec::new();
    for i in 0..tr_end {
        for j in 0..n {
            if !fwd[i][j].is_nan() && feats[i][j].iter().all(|v| !v.is_nan()) {
                x_tr.push(feats[i][j].clone());
                y_tr.push(fwd[i][j]);
            }
        }
    }
    let mut model = RidgeAlphaModel::new(15.0);
    model.fit(&x_tr, &y_tr);

    let mut ai_pred = vec![0.0; n];
    let mut mom20 = vec![0.0; n];
    let mut mom60 = vec![0.0; n];
    let mut rsi14 = vec![0.0; n];
    let mut vol20 = vec![0.0; n];

    for j in 0..n {
        let col: Vec<f64> = (0..t_len).map(|t| market.close[t][j]).collect();
        let r_tail: Vec<f64> = rets[(rets.len() - 20)..].iter().map(|r| r[j]).collect();
        let f_now: Vec<f64> = feats[t_len - 1][j].iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
        ai_pred[j] = model.predict_one(&f_now);
        mom20[j] = *momentum_1d(&col, 20).last().unwrap();
        mom60[j] = *momentum_1d(&col, 60).last().unwrap();
        rsi14[j] = *rsi_1d(&col, 14).last().unwrap();
        vol20[j] = std_dev(&r_tail, 1) * 252.0_f64.sqrt();
    }

    let z_ai = cross_sectional_zscore_row(&ai_pred);
    let z_mom = cross_sectional_zscore_row(&mom60);
    let z_vol = cross_sectional_zscore_row(&vol20);
    let mut order: Vec<(usize, f64)> = (0..n)
        .map(|j| (j, 0.40 * z_ai[j] + 0.35 * z_mom[j] - 0.25 * z_vol[j]))
        .collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));

    println!("\n=== OpenQuant RS Factor Screener (As of {}) ===", market.dates.last().unwrap());
    println!("{:<5} {:<8} {:>9} {:>8} {:>8} {:>7} {:>8} {:>8} {:>7}  Signal", "Rank", "Symbol", "Price", "Mom20d", "Mom60d", "RSI14", "AnnVol", "AI 5d", "Score");
    println!("{}", "-".repeat(92));
    for (rank, (j, sc)) in order.iter().enumerate() {
        let sig = if *sc >= 0.75 { "STRONG BUY" } else if *sc >= 0.15 { "BUY" } else if *sc >= -0.4 { "HOLD" } else { "AVOID" };
        println!(
            "{:<5} {:<8} {:>9.2} {:>+7.2}% {:>+7.2}% {:>7.1} {:>7.2}% {:>+7.2}% {:>+7.2}  {}",
            rank + 1, market.symbols[*j], market.close[t_len - 1][*j],
            mom20[*j] * 100.0, mom60[*j] * 100.0, rsi14[*j], vol20[*j] * 100.0, ai_pred[*j] * 100.0, sc, sig
        );
    }
}

fn cmd_rebalance(args: &[String]) {
    let csv = arg_val(args, "--csv");
    let method = arg_val(args, "--method").unwrap_or_else(|| "risk_parity".into());
    let capital: f64 = arg_val(args, "--capital").and_then(|s| s.parse().ok()).unwrap_or(100_000.0);
    let max_w: f64 = arg_val(args, "--max-weight").and_then(|s| s.parse().ok()).unwrap_or(0.40);
    let market = load_market(csv.as_deref(), 504);
    let rets = simple_returns(&market.close);
    let (cov, delta) = ledoit_wolf_shrinkage(&rets, 252.0);
    let mu: Vec<f64> = (0..market.n_assets())
        .map(|j| mean(&rets.iter().map(|r| r[j]).collect::<Vec<_>>()) * 252.0)
        .collect();

    let w = match method.as_str() {
        "equal_weight" => equal_weight(market.n_assets()),
        "min_variance" => minimum_variance(&cov, 0.0, max_w),
        "mvo" => mean_variance_optimize(&mu, &cov, 3.0, 0.0, max_w, None, 0.0),
        "max_sharpe" => max_sharpe_optimize(&mu, &cov, 0.02, 0.0, max_w),
        "hrp" => hierarchical_risk_parity(&cov),
        _ => risk_parity(&cov),
    };
    let rc = risk_contributions(&w, &cov);
    let prices = market.close.last().unwrap();

    println!(
        "\n=== OpenQuant RS Rebalance ({method}) | LW Shrinkage={delta:.3} | Est Vol={:.2}% ===",
        rc.portfolio_volatility * 100.0
    );
    println!("{:<8} {:>8} {:>8} {:>7} {:>10} {:>11} {:>9}", "Symbol", "Price", "Weight", "Risk%", "Shares", "Notional", "TCA(bps)");
    println!("{}", "-".repeat(68));
    let mut total_tca = 0.0;
    for j in 0..market.n_assets() {
        let notional = capital * w[j];
        let sh = notional / prices[j].max(1e-8);
        let dvol = std_dev(&rets[(rets.len().saturating_sub(60))..].iter().map(|r| r[j]).collect::<Vec<_>>(), 1);
        let tca = estimate_market_impact(notional, (capital * 50.0).max(10_000_000.0), dvol, 0.15, 2.0);
        total_tca += tca.expected_cost_notional;
        println!(
            "{:<8} {:>8.2} {:>7.2}% {:>6.2}% {:>10.2} {:>11.2} {:>9.2}",
            market.symbols[j], prices[j], w[j] * 100.0, rc.pct_risk_contribution[j] * 100.0, sh, notional, tca.total_cost_bps
        );
    }
    println!("\nEstimated Total Execution Cost: ${total_tca:.2}");
}

fn cmd_watchdog(args: &[String]) {
    let csv = arg_val(args, "--csv");
    let recent: usize = arg_val(args, "--recent-days").and_then(|s| s.parse().ok()).unwrap_or(90);
    let market = load_market(csv.as_deref(), 756);
    let rets = simple_returns(&market.close);
    let mkt_r: Vec<f64> = rets.iter().map(|r| mean(r)).collect();

    let hmm = GaussianHMM::fit(&mkt_r, 3, 40);
    let states = hmm.predict(&mkt_r);
    let proba = hmm.predict_proba(&mkt_r);
    let labels = ["Calm / Bull", "Normal / Sideways", "High-Vol / Crisis"];
    let last_s = *states.last().unwrap();
    let cps = cusum_change_points(&mkt_r, 3.5);
    let recent_tail = &mkt_r[mkt_r.len().saturating_sub(recent)..];

    println!("\n=== OpenQuant RS Watchdog (As of {}) ===", market.dates.last().unwrap());
    println!(
        "Current Regime : {} (Calm={:.1}%, Normal={:.1}%, Crisis={:.1}%)",
        labels[last_s],
        proba.last().unwrap()[0] * 100.0,
        proba.last().unwrap()[1] * 100.0,
        proba.last().unwrap()[2] * 100.0
    );
    println!(
        "Recent VaR/CVaR (95%) : {:.2}% / {:.2}% | CUSUM Breaks: {}",
        historical_var(recent_tail, 0.95) * 100.0,
        expected_shortfall(recent_tail, 0.95) * 100.0,
        cps.len()
    );
    let split = rets.len().saturating_sub(recent).max(60);
    println!("\nPer-Asset Concept Drift (PSI / KS):");
    for j in 0..market.n_assets() {
        let base: Vec<f64> = rets[..split].iter().map(|r| r[j]).collect();
        let cur: Vec<f64> = rets[split..].iter().map(|r| r[j]).collect();
        let psi = population_stability_index(&base, &cur, 10);
        let (ks, pv) = ks_drift_test(&base, &cur);
        let st = if psi >= 0.25 { "ALERT" } else if psi >= 0.10 { "WARN" } else { "OK" };
        println!("  {:<8} PSI={:.4}  KS={:.4}  p={:.4}  [{st}]", market.symbols[j], psi, ks, pv);
    }
}

fn cmd_risk(args: &[String]) {
    let csv = arg_val(args, "--csv");
    let market = load_market(csv.as_deref(), 504);
    let rets = simple_returns(&market.close);
    let w = equal_weight(market.n_assets());
    let port_r: Vec<f64> = rets.iter().map(|r| r.iter().zip(w.iter()).map(|(a, b)| a * b).sum()).collect();
    println!("\n=== OpenQuant RS Tail Risk (95%) ===");
    println!("Historical VaR     : {:.2}%", historical_var(&port_r, 0.95) * 100.0);
    println!("Parametric VaR     : {:.2}%", parametric_var(&port_r, 0.95) * 100.0);
    println!("Cornish-Fisher VaR : {:.2}%", cornish_fisher_var(&port_r, 0.95) * 100.0);
    println!("Monte Carlo VaR    : {:.2}%", monte_carlo_var(&port_r, 0.95, 10_000, 42) * 100.0);
    println!("Expected Shortfall : {:.2}%", expected_shortfall(&port_r, 0.95) * 100.0);
    println!("\n=== Stress Tests ===");
    for (name, ret) in run_stress_tests(&w, &market.symbols, &rets) {
        println!("  {:<26} {:>+7.2}%", name, ret * 100.0);
    }
}

fn cmd_tearsheet(args: &[String]) {
    let csv = arg_val(args, "--csv");
    let strat = arg_val(args, "--strategy").unwrap_or_else(|| "hrp".into());
    let out = arg_val(args, "--out").unwrap_or_else(|| "tearsheet_rs.html".into());
    let market = load_market(csv.as_deref(), 756);
    let html = generate_html_tearsheet(&market, &strat, &BacktestConfig::default()).expect("tearsheet failed");
    fs::write(&out, html).expect("failed writing html");
    println!("Generated Rust HTML tearsheet: {out}");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("demo");
    match cmd {
        "demo" => cmd_demo(&args[2..]),
        "screen" => cmd_screen(&args[2..]),
        "rebalance" => cmd_rebalance(&args[2..]),
        "watchdog" => cmd_watchdog(&args[2..]),
        "risk" => cmd_risk(&args[2..]),
        "tearsheet" => cmd_tearsheet(&args[2..]),
        "sentiment" => {
            let text = args[2..].join(" ");
            let s = analyze_sentiment(&text);
            println!("compound={:+.4} positive={:.4} negative={:.4} | {}", s.compound, s.positive, s.negative, text);
        }
        _ => {
            println!("Usage: openquant-rs <demo|screen|rebalance|watchdog|risk|tearsheet|sentiment> [options]");
        }
    }
}
