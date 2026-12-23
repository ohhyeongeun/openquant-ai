//! Portfolio optimization (Ledoit-Wolf, MVO, MinVar, MaxSharpe, Risk Parity, HRP, Black-Litterman) & TCA.

use crate::alpha::solve_linear_system;

fn mat_vec(a: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
    a.iter().map(|row| row.iter().zip(v.iter()).map(|(x, y)| x * y).sum()).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn norm2(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn frobenius_norm(a: &[Vec<f64>]) -> f64 {
    a.iter().flat_map(|r| r.iter()).map(|x| x * x).sum::<f64>().sqrt()
}

fn project_simplex_box(v: &[f64], lower: f64, upper: f64, target_sum: f64) -> Vec<f64> {
    let n = v.len();
    let mut lo = v.iter().copied().fold(f64::INFINITY, f64::min) - upper - 1.0;
    let mut hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - lower + 1.0;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let s: f64 = v.iter().map(|&x| (x - mid).clamp(lower, upper)).sum();
        if s > target_sum {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    let mut proj: Vec<f64> = v.iter().map(|&x| (x - mid).clamp(lower, upper)).collect();
    let s: f64 = proj.iter().sum();
    if s > 1e-12 {
        for x in &mut proj {
            *x *= target_sum / s;
        }
        proj
    } else {
        vec![target_sum / (n as f64); n]
    }
}

pub fn sample_covariance(returns: &[Vec<f64>], annualize: f64) -> Vec<Vec<f64>> {
    let t_len = returns.len();
    let n = returns[0].len();
    let mut means = vec![0.0; n];
    for row in returns {
        for j in 0..n {
            means[j] += row[j];
        }
    }
    for m in &mut means {
        *m /= t_len as f64;
    }
    let denom = ((t_len - 1).max(1)) as f64;
    let mut cov = vec![vec![0.0; n]; n];
    for row in returns {
        for i in 0..n {
            let di = row[i] - means[i];
            for j in i..n {
                cov[i][j] += di * (row[j] - means[j]);
            }
        }
    }
    for i in 0..n {
        for j in i..n {
            let val = (cov[i][j] / denom) * annualize;
            cov[i][j] = val;
            cov[j][i] = val;
        }
    }
    cov
}

/// Analytical Ledoit-Wolf shrinkage covariance estimator toward scaled identity.
pub fn ledoit_wolf_shrinkage(returns: &[Vec<f64>], annualize: f64) -> (Vec<Vec<f64>>, f64) {
    let t_len = returns.len();
    let n = returns[0].len();
    let mut means = vec![0.0; n];
    for row in returns {
        for j in 0..n {
            means[j] += row[j];
        }
    }
    for m in &mut means {
        *m /= t_len as f64;
    }

    let mut s = vec![vec![0.0; n]; n];
    for row in returns {
        for i in 0..n {
            let di = row[i] - means[i];
            for j in 0..n {
                s[i][j] += di * (row[j] - means[j]);
            }
        }
    }
    for row in &mut s {
        for x in row {
            *x /= t_len as f64;
        }
    }

    let mu: f64 = (0..n).map(|i| s[i][i]).sum::<f64>() / (n as f64);
    let mut d2 = 0.0;
    for i in 0..n {
        for j in 0..n {
            let targ = if i == j { mu } else { 0.0 };
            d2 += (s[i][j] - targ).powi(2);
        }
    }
    if d2 < 1e-18 {
        let mut out = vec![vec![0.0; n]; n];
        for (i, row) in out.iter_mut().enumerate() {
            row[i] = mu * annualize;
        }
        return (out, 1.0);
    }

    let mut b2_sum = 0.0;
    for row in returns {
        for i in 0..n {
            let di = row[i] - means[i];
            for j in 0..n {
                let diff = di * (row[j] - means[j]) - s[i][j];
                b2_sum += diff * diff;
            }
        }
    }
    let b2 = (b2_sum / ((t_len * t_len) as f64)).min(d2);
    let delta = (b2 / d2).clamp(0.0, 1.0);

    let mut shrunk = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let targ = if i == j { mu } else { 0.0 };
            shrunk[i][j] = (delta * targ + (1.0 - delta) * s[i][j]) * annualize;
        }
    }
    (shrunk, delta)
}

pub fn equal_weight(n: usize) -> Vec<f64> {
    vec![1.0 / (n as f64); n]
}

pub fn inverse_volatility(cov: &[Vec<f64>]) -> Vec<f64> {
    let inv: Vec<f64> = (0..cov.len()).map(|i| 1.0 / cov[i][i].max(1e-12).sqrt()).collect();
    let s: f64 = inv.iter().sum();
    inv.into_iter().map(|x| x / s).collect()
}

pub fn minimum_variance(cov: &[Vec<f64>], min_w: f64, max_w: f64) -> Vec<f64> {
    let mut sigma = cov.to_vec();
    for (i, row) in sigma.iter_mut().enumerate() {
        row[i] += 1e-9;
    }
    let lr = 1.0 / (2.0 * frobenius_norm(&sigma)).max(1e-8);
    let mut w = project_simplex_box(&inverse_volatility(&sigma), min_w, max_w, 1.0);
    for _ in 0..800 {
        let sw = mat_vec(&sigma, &w);
        let cand: Vec<f64> = w.iter().zip(sw.iter()).map(|(wi, g)| wi - 2.0 * lr * g).collect();
        let w_new = project_simplex_box(&cand, min_w, max_w, 1.0);
        let diff: Vec<f64> = w_new.iter().zip(w.iter()).map(|(a, b)| a - b).collect();
        w = w_new;
        if norm2(&diff) < 1e-9 {
            break;
        }
    }
    w
}

pub fn mean_variance_optimize(
    expected_returns: &[f64],
    cov: &[Vec<f64>],
    risk_aversion: f64,
    min_w: f64,
    max_w: f64,
    prev_w: Option<&[f64]>,
    turnover_penalty: f64,
) -> Vec<f64> {
    let n = expected_returns.len();
    let mut sigma = cov.to_vec();
    for (i, row) in sigma.iter_mut().enumerate() {
        row[i] += 1e-9;
    }
    let wp = prev_w.map(|s| s.to_vec()).unwrap_or_else(|| vec![0.0; n]);
    let lip = risk_aversion * frobenius_norm(&sigma) + 2.0 * turnover_penalty;
    let lr = 1.0 / lip.max(1e-8);
    let mut w = project_simplex_box(&equal_weight(n), min_w, max_w, 1.0);

    for _ in 0..800 {
        let sw = mat_vec(&sigma, &w);
        let cand: Vec<f64> = (0..n)
            .map(|i| {
                let grad = risk_aversion * sw[i] - expected_returns[i] + 2.0 * turnover_penalty * (w[i] - wp[i]);
                w[i] - lr * grad
            })
            .collect();
        let w_new = project_simplex_box(&cand, min_w, max_w, 1.0);
        let diff: Vec<f64> = w_new.iter().zip(w.iter()).map(|(a, b)| a - b).collect();
        w = w_new;
        if norm2(&diff) < 1e-9 {
            break;
        }
    }
    w
}

pub fn max_sharpe_optimize(expected_returns: &[f64], cov: &[Vec<f64>], rf: f64, min_w: f64, max_w: f64) -> Vec<f64> {
    let mut best_w = equal_weight(expected_returns.len());
    let mut best_sr = f64::NEG_INFINITY;
    for step in 0..35 {
        let t = (step as f64) / 34.0;
        let gamma = 0.15_f64 * (40.0_f64 / 0.15_f64).powf(t);
        let w = mean_variance_optimize(expected_returns, cov, gamma, min_w, max_w, None, 0.0);
        let ret = dot(&w, expected_returns);
        let vol = dot(&w, &mat_vec(cov, &w)).max(1e-12).sqrt();
        let sr = (ret - rf) / vol;
        if sr > best_sr {
            best_sr = sr;
            best_w = w;
        }
    }
    best_w
}

/// Equal Risk Contribution (Risk Parity) via Spinu / Roncalli CCD exact Newton iterations.
pub fn risk_parity(cov: &[Vec<f64>]) -> Vec<f64> {
    let n = cov.len();
    let mut sigma = cov.to_vec();
    for (i, row) in sigma.iter_mut().enumerate() {
        row[i] += 1e-9;
    }
    let b = 1.0 / (n as f64);
    let mut x = inverse_volatility(&sigma);

    for _ in 0..500 {
        let x_old = x.clone();
        let mut sx = mat_vec(&sigma, &x);
        for i in 0..n {
            let a_ii = sigma[i][i];
            let off_i = sx[i] - a_ii * x[i];
            let disc = (off_i * off_i + 4.0 * a_ii * b).max(1e-18);
            let x_new = ((-off_i + disc.sqrt()) / (2.0 * a_ii)).max(1e-10);
            let delta = x_new - x[i];
            for j in 0..n {
                sx[j] += sigma[j][i] * delta;
            }
            x[i] = x_new;
        }
        let diff: Vec<f64> = x.iter().zip(x_old.iter()).map(|(a, b)| a - b).collect();
        if norm2(&diff) < 1e-9 {
            break;
        }
    }
    let s: f64 = x.iter().sum();
    x.into_iter().map(|v| v / s).collect()
}

#[derive(Clone, Debug)]
pub struct RiskContrib {
    pub portfolio_volatility: f64,
    pub pct_risk_contribution: Vec<f64>,
}

pub fn risk_contributions(weights: &[f64], cov: &[Vec<f64>]) -> RiskContrib {
    let sw = mat_vec(cov, weights);
    let pvar = dot(weights, &sw).max(1e-16);
    let pvol = pvar.sqrt();
    let prc: Vec<f64> = weights.iter().zip(sw.iter()).map(|(w, s)| (w * s) / pvar).collect();
    RiskContrib { portfolio_volatility: pvol, pct_risk_contribution: prc }
}

/// Hierarchical Risk Parity (HRP) — single-linkage quasi-diagonalization + recursive bisection.
pub fn hierarchical_risk_parity(cov: &[Vec<f64>]) -> Vec<f64> {
    let n = cov.len();
    if n <= 1 {
        return vec![1.0; n];
    }
    let vols: Vec<f64> = (0..n).map(|i| cov[i][i].max(1e-12).sqrt()).collect();
    let mut dist = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let corr = (cov[i][j] / (vols[i] * vols[j])).clamp(-1.0, 1.0);
            dist[i][j] = (0.5 * (1.0 - corr)).max(0.0).sqrt();
        }
    }

    // Single-linkage hierarchical clustering
    let mut clusters: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    while clusters.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_d = f64::INFINITY;
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let mut d_ab = f64::INFINITY;
                for &i in &clusters[a] {
                    for &j in &clusters[b] {
                        if dist[i][j] < d_ab {
                            d_ab = dist[i][j];
                        }
                    }
                }
                if d_ab < best_d {
                    best_d = d_ab;
                    best_pair = (a, b);
                }
            }
        }
        let (a, b) = best_pair;
        // Remove higher index first, then lower index, and push merged cluster to match Python ID ordering
        let right = clusters.remove(b);
        let mut merged = clusters.remove(a);
        merged.extend(right);
        clusters.push(merged);
    }
    let order = clusters.remove(0);

    let cluster_var = |indices: &[usize]| -> f64 {
        let m = indices.len();
        let mut sub = vec![vec![0.0; m]; m];
        for (r, &i) in indices.iter().enumerate() {
            for (c, &j) in indices.iter().enumerate() {
                sub[r][c] = cov[i][j];
            }
        }
        let ivp = inverse_volatility(&sub);
        dot(&ivp, &mat_vec(&sub, &ivp)).max(1e-14)
    };

    let mut weights = vec![1.0; n];
    let mut queue = vec![order];
    while let Some(cl) = queue.pop() {
        if cl.len() <= 1 {
            continue;
        }
        let mid = cl.len() / 2;
        let left = cl[..mid].to_vec();
        let right = cl[mid..].to_vec();
        let vl = cluster_var(&left);
        let vr = cluster_var(&right);
        let alpha = 1.0 - vl / (vl + vr);
        for &i in &left {
            weights[i] *= alpha;
        }
        for &i in &right {
            weights[i] *= 1.0 - alpha;
        }
        if left.len() > 1 {
            queue.push(left);
        }
        if right.len() > 1 {
            queue.push(right);
        }
    }
    let s: f64 = weights.iter().sum();
    weights.into_iter().map(|w| w / s).collect()
}

/// Black-Litterman posterior returns and MVO weights (diagonal view uncertainty).
pub fn black_litterman(
    cov: &[Vec<f64>],
    market_weights: &[f64],
    p_mat: &[Vec<f64>],
    q_vec: &[f64],
    risk_aversion: f64,
    tau: f64,
    max_w: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = cov.len();
    let k = p_mat.len();
    let pi: Vec<f64> = mat_vec(cov, market_weights).into_iter().map(|v| risk_aversion * v).collect();

    // Compute (tau * Sigma)^-1 via column-wise linear solves
    let mut tau_sig = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            tau_sig[i][j] = tau * cov[i][j] + if i == j { 1e-9 } else { 0.0 };
        }
    }
    let mut inv_ts = vec![vec![0.0; n]; n];
    for col in 0..n {
        let mut e = vec![0.0; n];
        e[col] = 1.0;
        let sol = solve_linear_system(&tau_sig, &e);
        for r in 0..n {
            inv_ts[r][col] = sol[r];
        }
    }

    // Diagonal Omega_kk = max(P_k (tau Sigma) P_k^T, 1e-8)
    let mut inv_omega = vec![0.0; k];
    for r in 0..k {
        let val = dot(&p_mat[r], &mat_vec(&tau_sig, &p_mat[r])).max(1e-8);
        inv_omega[r] = 1.0 / val;
    }

    // LHS = inv_ts + P^T Omega^-1 P ; RHS = inv_ts * pi + P^T Omega^-1 Q
    let mut lhs = inv_ts.clone();
    let mut rhs = mat_vec(&inv_ts, &pi);
    for r in 0..k {
        for i in 0..n {
            rhs[i] += p_mat[r][i] * inv_omega[r] * q_vec[r];
            for j in 0..n {
                lhs[i][j] += p_mat[r][i] * inv_omega[r] * p_mat[r][j];
            }
        }
    }
    let post_mu = solve_linear_system(&lhs, &rhs);
    let weights = mean_variance_optimize(&post_mu, cov, risk_aversion, 0.0, max_w, None, 0.0);
    (post_mu, weights)
}

#[derive(Clone, Debug)]
pub struct MarketImpact {
    pub spread_cost_bps: f64,
    pub impact_cost_bps: f64,
    pub total_cost_bps: f64,
    pub expected_cost_notional: f64,
}

pub fn estimate_market_impact(
    order_notional: f64,
    adv_notional: f64,
    daily_volatility: f64,
    impact_coeff: f64,
    half_spread_bps: f64,
) -> MarketImpact {
    let participation = order_notional.max(0.0) / adv_notional.max(1.0);
    let impact_bps = impact_coeff * daily_volatility * participation.sqrt() * 10_000.0;
    let total_bps = half_spread_bps + impact_bps;
    MarketImpact {
        spread_cost_bps: half_spread_bps,
        impact_cost_bps: impact_bps,
        total_cost_bps: total_bps,
        expected_cost_notional: order_notional * total_bps / 10_000.0,
    }
}

pub fn twap_schedule(total_shares: f64, n_slices: usize) -> Vec<f64> {
    vec![total_shares / (n_slices.max(1) as f64); n_slices.max(1)]
}

pub fn vwap_schedule(total_shares: f64, n_slices: usize) -> Vec<f64> {
    let n = n_slices.max(1);
    let prof: Vec<f64> = (0..n)
        .map(|i| {
            let x = if n == 1 { 0.0 } else { -1.0 + 2.0 * (i as f64) / ((n - 1) as f64) };
            1.0 + 1.8 * x * x
        })
        .collect();
    let s: f64 = prof.iter().sum();
    prof.into_iter().map(|v| total_shares * v / s).collect()
}
