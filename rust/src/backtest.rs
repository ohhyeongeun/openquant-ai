//! Backtesting engine, 8 built-in strategies, Brinson attribution, HTML tearsheet & metrics.

use crate::alpha::{signal_to_weights_long_only, signal_to_weights_top_k, RidgeAlphaModel};
use crate::data::{mean, simple_returns, std_dev, MarketData};
use crate::features::{build_feature_matrix, fixed_horizon_labels, mean_reversion_zscore_1d, momentum_1d};
use crate::portfolio::{
    equal_weight, hierarchical_risk_parity, ledoit_wolf_shrinkage, mean_variance_optimize,
    minimum_variance, risk_parity,
};
use crate::risk::{expected_shortfall, historical_var, run_stress_tests, GaussianHMM};

#[derive(Clone, Debug)]
pub struct BacktestConfig {
    pub initial_capital: f64,
    pub commission_bps: f64,
    pub slippage_bps: f64,
    pub rebalance_every: usize,
    pub risk_free_rate: f64,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            initial_capital: 100_000.0,
            commission_bps: 5.0,
            slippage_bps: 3.0,
            rebalance_every: 10,
            risk_free_rate: 0.02,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PerfMetrics {
    pub total_return: f64,
    pub cagr: f64,
    pub annualized_volatility: f64,
    pub sharpe_ratio: f64,
    pub sortino_ratio: f64,
    pub calmar_ratio: f64,
    pub max_drawdown: f64,
    pub var_95_daily: f64,
    pub cvar_95_daily: f64,
}

#[derive(Clone, Debug)]
pub struct BacktestResult {
    pub dates: Vec<String>,
    pub equity_curve: Vec<f64>,
    pub returns: Vec<f64>,
    pub weights_history: Vec<Vec<f64>>,
    pub metrics: PerfMetrics,
}

pub fn compute_metrics(returns: &[f64], rf: f64) -> PerfMetrics {
    let n = returns.len();
    let mut eq: f64 = 1.0;
    let mut peak: f64 = 1.0;
    let mut mdd = 0.0_f64;
    for &r in returns {
        eq *= 1.0 + r;
        peak = peak.max(eq);
        mdd = mdd.max(1.0 - eq / peak.max(1e-12));
    }
    let years = ((n as f64) / 252.0).max(1e-6);
    let cagr = eq.max(1e-12).powf(1.0 / years) - 1.0;
    let ann_vol = std_dev(returns, 1) * 252.0_f64.sqrt();
    let rf_d = rf / 252.0;
    let excess: Vec<f64> = returns.iter().map(|&r| r - rf_d).collect();
    let sharpe = (mean(&excess) / std_dev(&excess, 1).max(1e-12)) * 252.0_f64.sqrt();
    let down_ss: f64 = excess.iter().map(|&e| e.min(0.0).powi(2)).sum();
    let down_std = (down_ss / (n.max(1) as f64)).sqrt() * 252.0_f64.sqrt();
    let sortino = (cagr - rf) / down_std.max(1e-12);
    let calmar = cagr / mdd.max(1e-8);

    PerfMetrics {
        total_return: eq - 1.0,
        cagr,
        annualized_volatility: ann_vol,
        sharpe_ratio: sharpe,
        sortino_ratio: sortino,
        calmar_ratio: calmar,
        max_drawdown: mdd,
        var_95_daily: historical_var(returns, 0.95),
        cvar_95_daily: expected_shortfall(returns, 0.95),
    }
}

pub fn run_strategy_backtest(
    market: &MarketData,
    strategy: &str,
    cfg: &BacktestConfig,
    warmup: usize,
) -> Result<BacktestResult, String> {
    let t_len = market.n_periods();
    let n_assets = market.n_assets();
    if t_len <= warmup + 2 {
        return Err(format!("MarketData too short ({t_len}) for warmup ({warmup})"));
    }
    let asset_rets = simple_returns(&market.close);
    let cost_rate = (cfg.commission_bps + cfg.slippage_bps) / 10_000.0;
    let n_steps = t_len - 1 - warmup;

    // Precompute causal features once if AI strategy selected
    let ai_cache = if strategy == "ai_alpha_mvo" {
        let (feats, _) = build_feature_matrix(market);
        let fwd = fixed_horizon_labels(&market.close, 5);
        Some((feats, fwd))
    } else {
        None
    };

    let mut equity = vec![0.0; n_steps + 1];
    equity[0] = cfg.initial_capital;
    let mut port_ret = vec![0.0; n_steps];
    let mut weights_hist = Vec::with_capacity(n_steps);
    let mut current_w = vec![0.0; n_assets];

    for step in 0..n_steps {
        let t = warmup + step;
        let tc = if step % cfg.rebalance_every == 0 {
            let target_w = compute_strategy_weights(market, &asset_rets, strategy, t, &current_w, ai_cache.as_ref())?;
            let to: f64 = target_w.iter().zip(current_w.iter()).map(|(a, b)| (a - b).abs()).sum();
            current_w = target_w;
            to * cost_rate
        } else {
            0.0
        };

        let gross_r: f64 = current_w.iter().zip(asset_rets[t].iter()).map(|(w, r)| w * r).sum();
        let net_r = gross_r - tc;
        port_ret[step] = net_r;
        equity[step + 1] = equity[step] * (1.0 + net_r);
        weights_hist.push(current_w.clone());

        let denom = 1.0 + gross_r;
        if denom.abs() > 1e-8 {
            for j in 0..n_assets {
                current_w[j] = current_w[j] * (1.0 + asset_rets[t][j]) / denom;
            }
        }
    }

    let metrics = compute_metrics(&port_ret, cfg.risk_free_rate);
    let dates = market.dates[(warmup + 1)..(warmup + 1 + n_steps)].to_vec();
    Ok(BacktestResult { dates, equity_curve: equity, returns: port_ret, weights_history: weights_hist, metrics })
}

fn compute_strategy_weights(
    market: &MarketData,
    asset_rets: &[Vec<f64>],
    strategy: &str,
    t: usize,
    current_w: &[f64],
    ai_cache: Option<&(Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>)>,
) -> Result<Vec<f64>, String> {
    let n = market.n_assets();
    match strategy {
        "equal_weight" => Ok(equal_weight(n)),
        "momentum" => {
            let sig: Vec<f64> = (0..n)
                .map(|j| {
                    let col: Vec<f64> = (0..=t).map(|i| market.close[i][j]).collect();
                    *momentum_1d(&col, 60).last().unwrap_or(&0.0)
                })
                .collect();
            Ok(signal_to_weights_top_k(&sig, (n / 3).max(1)))
        }
        "mean_reversion" => {
            let sig: Vec<f64> = (0..n)
                .map(|j| {
                    let col: Vec<f64> = (0..=t).map(|i| market.close[i][j]).collect();
                    *mean_reversion_zscore_1d(&col, 20).last().unwrap_or(&0.0)
                })
                .collect();
            Ok(signal_to_weights_long_only(&sig))
        }
        "risk_parity" => {
            let start = t.saturating_sub(60);
            let (cov, _) = ledoit_wolf_shrinkage(&asset_rets[start..t], 252.0);
            Ok(risk_parity(&cov))
        }
        "hrp" => {
            let start = t.saturating_sub(60);
            let (cov, _) = ledoit_wolf_shrinkage(&asset_rets[start..t], 252.0);
            Ok(hierarchical_risk_parity(&cov))
        }
        "min_variance" => {
            let start = t.saturating_sub(60);
            let (cov, _) = ledoit_wolf_shrinkage(&asset_rets[start..t], 252.0);
            Ok(minimum_variance(&cov, 0.0, 0.40))
        }
        "ai_alpha_mvo" => {
            let start = t.saturating_sub(60);
            let (cov, _) = ledoit_wolf_shrinkage(&asset_rets[start..t], 252.0);
            let Some((feats, fwd)) = ai_cache else {
                return Ok(risk_parity(&cov));
            };
            let tr_end = t.saturating_sub(5);
            let tr_start = tr_end.saturating_sub(120);
            let mut x_tr = Vec::new();
            let mut y_tr = Vec::new();
            for i in tr_start..tr_end {
                for j in 0..n {
                    if !fwd[i][j].is_nan() && feats[i][j].iter().all(|v| !v.is_nan()) {
                        x_tr.push(feats[i][j].clone());
                        y_tr.push(fwd[i][j]);
                    }
                }
            }
            if x_tr.len() < 40 {
                return Ok(risk_parity(&cov));
            }
            let mut model = RidgeAlphaModel::new(10.0);
            model.fit(&x_tr, &y_tr);
            let mu_pred: Vec<f64> = (0..n)
                .map(|j| {
                    let row: Vec<f64> = feats[t][j].iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
                    model.predict_one(&row) * (252.0 / 5.0)
                })
                .collect();
            let prev_opt = if current_w.iter().map(|v| v.abs()).sum::<f64>() > 0.0 {
                Some(current_w)
            } else {
                None
            };
            Ok(mean_variance_optimize(&mu_pred, &cov, 4.0, 0.0, 0.40, prev_opt, 0.05))
        }
        "regime_adaptive" => {
            let start = t.saturating_sub(90);
            let slice = &asset_rets[start..t];
            let (cov, _) = ledoit_wolf_shrinkage(slice, 252.0);
            let mkt: Vec<f64> = slice.iter().map(|row| mean(row)).collect();
            let regime = if mkt.len() >= 60 {
                let hmm = GaussianHMM::fit(&mkt, 3, 25);
                *hmm.predict(&mkt).last().unwrap_or(&1)
            } else {
                1
            };
            match regime {
                0 => {
                    let mu: Vec<f64> = (0..n)
                        .map(|j| {
                            let col: Vec<f64> = (0..=t).map(|i| market.close[i][j]).collect();
                            let m = *momentum_1d(&col, 40).last().unwrap_or(&0.0);
                            (if m.is_nan() { 0.0 } else { m }) * (252.0 / 40.0)
                        })
                        .collect();
                    Ok(mean_variance_optimize(&mu, &cov, 2.5, 0.0, 0.35, None, 0.0))
                }
                2 => Ok(minimum_variance(&cov, 0.0, 0.40)),
                _ => Ok(risk_parity(&cov)),
            }
        }
        other => Err(format!("Unknown strategy: {other}")),
    }
}

/// Brinson-Fachler attribution matching our Lean 4 formally verified theorem.
#[derive(Clone, Debug)]
pub struct BrinsonResult {
    pub portfolio_return: f64,
    pub benchmark_return: f64,
    pub active_return: f64,
    pub allocation_effect: f64,
    pub selection_effect: f64,
    pub interaction_effect: f64,
}

pub fn brinson_attribution(wp: &[f64], wb: &[f64], rp: &[f64], rb: &[f64]) -> BrinsonResult {
    let bm: f64 = wb.iter().zip(rb.iter()).map(|(w, r)| w * r).sum();
    let pr: f64 = wp.iter().zip(rp.iter()).map(|(w, r)| w * r).sum();
    let mut alloc = 0.0;
    let mut sel = 0.0;
    let mut inter = 0.0;
    for i in 0..wp.len() {
        alloc += (wp[i] - wb[i]) * (rb[i] - bm);
        sel += wb[i] * (rp[i] - rb[i]);
        inter += (wp[i] - wb[i]) * (rp[i] - rb[i]);
    }
    BrinsonResult {
        portfolio_return: pr,
        benchmark_return: bm,
        active_return: pr - bm,
        allocation_effect: alloc,
        selection_effect: sel,
        interaction_effect: inter,
    }
}

pub fn generate_html_tearsheet(market: &MarketData, strategy: &str, cfg: &BacktestConfig) -> Result<String, String> {
    let res = run_strategy_backtest(market, strategy, cfg, 90)?;
    let bm = run_strategy_backtest(market, "equal_weight", cfg, 90)?;

    let s0 = res.equity_curve[0];
    let b0 = bm.equity_curve[0];
    let sn: Vec<f64> = res.equity_curve.iter().map(|v| 100.0 * v / s0).collect();
    let bn: Vec<f64> = bm.equity_curve.iter().map(|v| 100.0 * v / b0).collect();
    let y_min = sn.iter().chain(bn.iter()).copied().fold(f64::INFINITY, f64::min);
    let y_max = sn.iter().chain(bn.iter()).copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (y_max - y_min).max(1e-6);

    let to_pts = |arr: &[f64]| -> String {
        let denom = (arr.len().saturating_sub(1)).max(1) as f64;
        arr.iter()
            .enumerate()
            .map(|(i, &v)| format!("{:.1},{:.1}", 16.0 + (i as f64 / denom) * 728.0, 194.0 - ((v - y_min) / span) * 178.0))
            .collect::<Vec<_>>()
            .join(" ")
    };

    let asset_rets = simple_returns(&market.close);
    let avg_w: Vec<f64> = (0..market.n_assets())
        .map(|j| res.weights_history.iter().map(|w| w[j]).sum::<f64>() / (res.weights_history.len() as f64))
        .collect();
    let stress = run_stress_tests(&avg_w, &market.symbols, &asset_rets);

    let stress_rows: String = stress
        .iter()
        .map(|(k, v)| format!("<tr><td>{k}</td><td>{:+.2}%</td></tr>", v * 100.0))
        .collect();
    let alloc_rows: String = market
        .symbols
        .iter()
        .zip(avg_w.iter())
        .map(|(s, w)| format!("<tr><td>{s}</td><td>{:.2}%</td></tr>", w * 100.0))
        .collect();

    let m = &res.metrics;
    Ok(format!(
        r##"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" /><title>OpenQuant RS Tearsheet — {strategy}</title>
<style>body{{background:#0f172a;color:#e2e8f0;font-family:system-ui,sans-serif;margin:0}}.wrap{{max-width:920px;margin:0 auto;padding:24px}}.card{{background:#1e293b;border-radius:12px;padding:18px;margin-bottom:16px;border:1px solid #334155}}svg{{width:100%;background:#0b1220;border-radius:8px}}table{{width:100%;border-collapse:collapse}}th,td{{padding:6px 8px;border-bottom:1px solid #334155;text-align:right}}th:first-child,td:first-child{{text-align:left}}</style>
</head><body><div class="wrap">
<h1>OpenQuant RS Native Tearsheet — {strategy}</h1>
<p>CAGR: <b>{:+.2}%</b> | Ann Vol: <b>{:.2}%</b> | Sharpe: <b>{:.3}</b> | Sortino: <b>{:.3}</b> | MaxDD: <b>{:.2}%</b> | VaR95/CVaR95: <b>{:.2}% / {:.2}%</b></p>
<div class="card"><h3>Equity Curve (Normalized = 100)</h3>
<svg viewBox="0 0 760 210">
<polyline fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4,4" points="{}" />
<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{}" />
</svg></div>
<div class="card"><h3>Average Allocation</h3><table><tr><th>Asset</th><th>Weight</th></tr>{alloc_rows}</table></div>
<div class="card"><h3>Crisis Stress Tests</h3><table><tr><th>Scenario</th><th>Return</th></tr>{stress_rows}</table></div>
</div></body></html>"##,
        m.cagr * 100.0,
        m.annualized_volatility * 100.0,
        m.sharpe_ratio,
        m.sortino_ratio,
        m.max_drawdown * 100.0,
        m.var_95_daily * 100.0,
        m.cvar_95_daily * 100.0,
        to_pts(&bn),
        to_pts(&sn),
    ))
}
