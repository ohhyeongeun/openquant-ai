//! Tail risk (VaR/CVaR), stress tests, 3-state Gaussian HMM (Baum-Welch + Viterbi), CUSUM & drift.

use crate::data::{mean, quantile, std_dev, Rng};

fn norm_ppf(p: f64) -> f64 {
    let a = [
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ];
    let b = [
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ];
    let c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    ];
    let d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    ];
    let plow = 0.02425;
    let phigh = 1.0 - plow;
    if p < plow {
        let q = (-2.0 * p.ln()).sqrt();
        (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    } else if p > phigh {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    }
}

pub fn historical_var(returns: &[f64], confidence: f64) -> f64 {
    (-quantile(returns, 1.0 - confidence)).max(0.0)
}

pub fn parametric_var(returns: &[f64], confidence: f64) -> f64 {
    let m = mean(returns);
    let sd = std_dev(returns, 1);
    (-(m + norm_ppf(1.0 - confidence) * sd)).max(0.0)
}

pub fn cornish_fisher_var(returns: &[f64], confidence: f64) -> f64 {
    let m = mean(returns);
    let sd = std_dev(returns, 1);
    if sd < 1e-12 {
        return 0.0;
    }
    let n = returns.len() as f64;
    let skew: f64 = returns.iter().map(|&r| ((r - m) / sd).powi(3)).sum::<f64>() / n;
    let kurt: f64 = returns.iter().map(|&r| ((r - m) / sd).powi(4)).sum::<f64>() / n - 3.0;
    let z = norm_ppf(1.0 - confidence);
    let z_cf = z
        + (z * z - 1.0) * skew / 6.0
        + (z.powi(3) - 3.0 * z) * kurt / 24.0
        - (2.0 * z.powi(3) - 5.0 * z) * skew * skew / 36.0;
    (-(m + z_cf * sd)).max(0.0)
}

pub fn monte_carlo_var(returns: &[f64], confidence: f64, n_sims: usize, seed: u64) -> f64 {
    let m = mean(returns);
    let sd = std_dev(returns, 1);
    let mut rng = Rng::new(seed);
    let sims: Vec<f64> = (0..n_sims).map(|_| m + sd * rng.standard_normal()).collect();
    (-quantile(&sims, 1.0 - confidence)).max(0.0)
}

pub fn expected_shortfall(returns: &[f64], confidence: f64) -> f64 {
    let cutoff = quantile(returns, 1.0 - confidence);
    let tail: Vec<f64> = returns.iter().copied().filter(|&r| r <= cutoff).collect();
    if tail.is_empty() {
        (-cutoff).max(0.0)
    } else {
        (-mean(&tail)).max(0.0)
    }
}

pub fn run_stress_tests(weights: &[f64], symbols: &[String], asset_returns: &[Vec<f64>]) -> Vec<(String, f64)> {
    let port_r: Vec<f64> = asset_returns
        .iter()
        .map(|row| row.iter().zip(weights.iter()).map(|(r, w)| r * w).sum())
        .collect();
    let worst_1d = port_r.iter().copied().fold(f64::INFINITY, f64::min);
    let mut worst_5d = worst_1d;
    if port_r.len() >= 5 {
        for i in 0..=(port_r.len() - 5) {
            let c5: f64 = port_r[i..i + 5].iter().fold(1.0, |acc, &r| acc * (1.0 + r)) - 1.0;
            if c5 < worst_5d {
                worst_5d = c5;
            }
        }
    }

    let mut out = vec![
        ("historical_worst_1d".to_string(), worst_1d),
        ("historical_worst_5d".to_string(), worst_5d),
    ];

    let scenarios = [
        ("equity_crash_2008_style", 0.06, 0.04, -0.35, -0.35),
        ("rate_spike_2022_style", -0.18, -0.03, -0.20, -0.20),
        ("stagflation_shock", -0.12, 0.12, 0.12, -0.22),
        ("liquidity_freeze", -0.04, -0.06, -0.18, -0.18),
    ];

    for (name, bond_s, gold_s, energy_s, eq_s) in scenarios {
        let mut pnl = 0.0;
        for (s, &w) in symbols.iter().zip(weights.iter()) {
            let su = s.to_uppercase();
            let shock = if su.contains("BOND") || su.contains("TLT") || su.contains("IEF") {
                bond_s
            } else if su.contains("GOLD") || su.contains("GLD") {
                gold_s
            } else if su.contains("ENERGY") || su.contains("USO") {
                energy_s
            } else {
                eq_s
            };
            pnl += w * shock;
        }
        out.push((name.to_string(), pnl));
    }
    out
}

/// 1D Gaussian Hidden Markov Model (Baum-Welch EM + Viterbi) sorted by ascending volatility.
#[derive(Clone, Debug)]
pub struct GaussianHMM {
    pub n_states: usize,
    pub pi: Vec<f64>,
    pub trans: Vec<Vec<f64>>,
    pub means: Vec<f64>,
    pub vars: Vec<f64>,
}

impl GaussianHMM {
    pub fn fit(returns: &[f64], n_states: usize, max_iter: usize) -> Self {
        let k = n_states.max(2);
        let t_len = returns.len();
        let mut pi = vec![1.0 / (k as f64); k];
        let mut trans = vec![vec![0.1 / ((k - 1) as f64); k]; k];
        for (i, row) in trans.iter_mut().enumerate() {
            row[i] = 0.9;
        }
        let mut means: Vec<f64> = (0..k)
            .map(|i| quantile(returns, 0.2 + 0.6 * (i as f64) / ((k - 1) as f64)))
            .collect();
        let base_var = std_dev(returns, 0).powi(2).max(1e-8);
        let mut vars: Vec<f64> = (0..k)
            .map(|i| base_var * (0.4 + 1.8 * (i as f64) / ((k - 1) as f64)))
            .collect();

        let mut prev_ll = f64::NEG_INFINITY;
        for _ in 0..max_iter {
            let b_mat = Self::emission_probs(returns, &means, &vars);
            let (gamma, xi_sum, ll) = Self::forward_backward(&pi, &trans, &b_mat);

            let pi_sum: f64 = gamma[0].iter().map(|&v| v.max(1e-6)).sum();
            for i in 0..k {
                pi[i] = gamma[0][i].max(1e-6) / pi_sum;
            }
            for i in 0..k {
                let rs: f64 = xi_sum[i].iter().sum::<f64>().max(1e-12);
                let mut norm_s = 0.0;
                for j in 0..k {
                    trans[i][j] = (xi_sum[i][j] / rs).max(1e-6);
                    norm_s += trans[i][j];
                }
                for j in 0..k {
                    trans[i][j] /= norm_s;
                }
            }
            for i in 0..k {
                let denom: f64 = (0..t_len).map(|t| gamma[t][i]).sum::<f64>().max(1e-8);
                let mu: f64 = (0..t_len).map(|t| gamma[t][i] * returns[t]).sum::<f64>() / denom;
                let var: f64 = (0..t_len)
                    .map(|t| gamma[t][i] * (returns[t] - mu).powi(2))
                    .sum::<f64>()
                    / denom;
                means[i] = mu;
                vars[i] = var.max(1e-8);
            }
            if (ll - prev_ll).abs() < 1e-5 {
                break;
            }
            prev_ll = ll;
        }

        // Sort states by ascending volatility (0 = calmest, k-1 = highest vol)
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| vars[a].total_cmp(&vars[b]));
        let s_pi = order.iter().map(|&i| pi[i]).collect();
        let s_means = order.iter().map(|&i| means[i]).collect();
        let s_vars = order.iter().map(|&i| vars[i]).collect();
        let s_trans = order
            .iter()
            .map(|&i| order.iter().map(|&j| trans[i][j]).collect())
            .collect();

        Self { n_states: k, pi: s_pi, trans: s_trans, means: s_means, vars: s_vars }
    }

    fn emission_probs(x: &[f64], means: &[f64], vars: &[f64]) -> Vec<Vec<f64>> {
        let k = means.len();
        x.iter()
            .map(|&xt| {
                (0..k)
                    .map(|j| {
                        let v = vars[j].max(1e-10);
                        let d = xt - means[j];
                        ((-0.5 * d * d / v).exp() / (2.0 * std::f64::consts::PI * v).sqrt()).max(1e-300)
                    })
                    .collect()
            })
            .collect()
    }

    fn forward_backward(
        pi: &[f64],
        trans: &[Vec<f64>],
        b_mat: &[Vec<f64>],
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>, f64) {
        let t_len = b_mat.len();
        let k = pi.len();
        let mut alpha = vec![vec![0.0; k]; t_len];
        let mut scales = vec![1.0; t_len];

        let mut s0 = 0.0;
        for i in 0..k {
            alpha[0][i] = pi[i] * b_mat[0][i];
            s0 += alpha[0][i];
        }
        scales[0] = s0.max(1e-300);
        for i in 0..k {
            alpha[0][i] /= scales[0];
        }

        for t in 1..t_len {
            let mut st = 0.0;
            for j in 0..k {
                let mut acc = 0.0;
                for i in 0..k {
                    acc += alpha[t - 1][i] * trans[i][j];
                }
                alpha[t][j] = acc * b_mat[t][j];
                st += alpha[t][j];
            }
            scales[t] = st.max(1e-300);
            for j in 0..k {
                alpha[t][j] /= scales[t];
            }
        }

        let mut beta = vec![vec![1.0; k]; t_len];
        for t in (0..(t_len - 1)).rev() {
            for i in 0..k {
                let mut acc = 0.0;
                for j in 0..k {
                    acc += trans[i][j] * b_mat[t + 1][j] * beta[t + 1][j];
                }
                beta[t][i] = acc / scales[t + 1].max(1e-300);
            }
        }

        let mut gamma = vec![vec![0.0; k]; t_len];
        for t in 0..t_len {
            let mut s = 0.0;
            for i in 0..k {
                gamma[t][i] = alpha[t][i] * beta[t][i];
                s += gamma[t][i];
            }
            let d = s.max(1e-300);
            for i in 0..k {
                gamma[t][i] /= d;
            }
        }

        let mut xi_sum = vec![vec![0.0; k]; k];
        for t in 0..(t_len - 1) {
            let mut tmp = vec![vec![0.0; k]; k];
            let mut s = 0.0;
            for i in 0..k {
                for j in 0..k {
                    let v = alpha[t][i] * trans[i][j] * b_mat[t + 1][j] * beta[t + 1][j];
                    tmp[i][j] = v;
                    s += v;
                }
            }
            let d = s.max(1e-300);
            for i in 0..k {
                for j in 0..k {
                    xi_sum[i][j] += tmp[i][j] / d;
                }
            }
        }
        let ll: f64 = scales.iter().map(|s| s.max(1e-300).ln()).sum();
        (gamma, xi_sum, ll)
    }

    pub fn predict_proba(&self, returns: &[f64]) -> Vec<Vec<f64>> {
        let b = Self::emission_probs(returns, &self.means, &self.vars);
        Self::forward_backward(&self.pi, &self.trans, &b).0
    }

    pub fn predict(&self, returns: &[f64]) -> Vec<usize> {
        let t_len = returns.len();
        let k = self.n_states;
        let b = Self::emission_probs(returns, &self.means, &self.vars);
        let mut dp = vec![vec![0.0; k]; t_len];
        let mut ptr = vec![vec![0usize; k]; t_len];

        for i in 0..k {
            dp[0][i] = self.pi[i].max(1e-300).ln() + b[0][i].ln();
        }
        for t in 1..t_len {
            for j in 0..k {
                let mut best_i = 0;
                let mut best_v = f64::NEG_INFINITY;
                for i in 0..k {
                    let v = dp[t - 1][i] + self.trans[i][j].max(1e-300).ln();
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                ptr[t][j] = best_i;
                dp[t][j] = best_v + b[t][j].ln();
            }
        }
        let mut states = vec![0usize; t_len];
        let mut best_last = 0;
        let mut best_v = f64::NEG_INFINITY;
        for j in 0..k {
            if dp[t_len - 1][j] > best_v {
                best_v = dp[t_len - 1][j];
                best_last = j;
            }
        }
        states[t_len - 1] = best_last;
        for t in (0..(t_len - 1)).rev() {
            states[t] = ptr[t + 1][states[t + 1]];
        }
        states
    }
}

pub fn cusum_change_points(series: &[f64], threshold_sigma: f64) -> Vec<usize> {
    let m = mean(series);
    let sd = std_dev(series, 1).max(1e-12);
    let h = threshold_sigma * sd;
    let (mut sp, mut sn) = (0.0, 0.0);
    let mut events = Vec::new();
    for (t, &x) in series.iter().enumerate() {
        let d = x - m;
        sp = (sp + d).max(0.0);
        sn = (sn + d).min(0.0);
        if sp > h {
            sp = 0.0;
            events.push(t);
        } else if sn < -h {
            sn = 0.0;
            events.push(t);
        }
    }
    events
}

pub fn population_stability_index(expected: &[f64], actual: &[f64], n_bins: usize) -> f64 {
    let mut edges: Vec<f64> = (0..=n_bins)
        .map(|i| quantile(expected, (i as f64) / (n_bins as f64)))
        .collect();
    edges[0] = f64::NEG_INFINITY;
    edges[n_bins] = f64::INFINITY;
    edges.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if edges.len() < 3 {
        return 0.0;
    }
    let nb = edges.len() - 1;
    let mut ec = vec![0usize; nb];
    let mut ac = vec![0usize; nb];
    for &x in expected {
        for b in 0..nb {
            if x >= edges[b] && x < edges[b + 1] {
                ec[b] += 1;
                break;
            }
        }
    }
    for &x in actual {
        for b in 0..nb {
            if x >= edges[b] && x < edges[b + 1] {
                ac[b] += 1;
                break;
            }
        }
    }
    let ne = expected.len().max(1) as f64;
    let na = actual.len().max(1) as f64;
    (0..nb)
        .map(|b| {
            let ep = ((ec[b] as f64) / ne).max(1e-6);
            let ap = ((ac[b] as f64) / na).max(1e-6);
            (ap - ep) * (ap / ep).ln()
        })
        .sum()
}

pub fn ks_drift_test(reference: &[f64], current: &[f64]) -> (f64, f64) {
    let mut a = reference.to_vec();
    let mut b = current.to_vec();
    a.sort_by(|x, y| x.total_cmp(y));
    b.sort_by(|x, y| x.total_cmp(y));
    let n1 = a.len() as f64;
    let n2 = b.len() as f64;
    if n1 == 0.0 || n2 == 0.0 {
        return (0.0, 1.0);
    }
    let mut all = a.clone();
    all.extend_from_slice(&b);
    let mut d = 0.0_f64;
    for &v in &all {
        let c1 = (a.partition_point(|&x| x <= v) as f64) / n1;
        let c2 = (b.partition_point(|&x| x <= v) as f64) / n2;
        d = d.max((c1 - c2).abs());
    }
    let en = ((n1 * n2) / (n1 + n2)).sqrt();
    let lam = (en + 0.12 + 0.11 / en) * d;
    let mut p = 0.0;
    for k in 1..10 {
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        p += sign * (-2.0 * (k * k) as f64 * lam * lam).exp();
    }
    (d, (2.0 * p).clamp(0.0, 1.0))
}
