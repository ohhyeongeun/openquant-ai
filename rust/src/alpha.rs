//! Pure-Rust AI Alpha models (Ridge, Lasso, GBDT Stumps, Q-Learning RL), IC, and Purged K-Fold.

use crate::data::{mean, quantile, std_dev, Rng};

/// Solve dense linear system A x = b via Gaussian elimination with partial pivoting.
pub fn solve_linear_system(a_in: &[Vec<f64>], b_in: &[f64]) -> Vec<f64> {
    let n = b_in.len();
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for col in 0..n {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_val {
                max_val = row[col].abs();
                pivot = r;
            }
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = if a[col][col].abs() < 1e-12 { 1e-12 } else { a[col][col] };
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            b[r] -= factor * b[col];
            for c in col..n {
                a[r][c] -= factor * a[col][c];
            }
        }
    }

    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n {
            s -= a[r][c] * x[c];
        }
        let diag = if a[r][r].abs() < 1e-12 { 1e-12 } else { a[r][r] };
        x[r] = s / diag;
    }
    x
}

fn standardize_fit(x: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let f = x[0].len();
    let mut mu = vec![0.0; f];
    let mut sd = vec![1.0; f];
    for j in 0..f {
        let col: Vec<f64> = (0..n).map(|i| x[i][j]).collect();
        mu[j] = mean(&col);
        let s = std_dev(&col, 0);
        sd[j] = if s < 1e-12 { 1.0 } else { s };
    }
    let xs: Vec<Vec<f64>> = x
        .iter()
        .map(|row| (0..f).map(|j| (row[j] - mu[j]) / sd[j]).collect())
        .collect();
    (xs, mu, sd)
}

#[derive(Clone, Debug)]
pub struct RidgeAlphaModel {
    pub alpha: f64,
    pub coef: Vec<f64>,
    pub intercept: f64,
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}

impl RidgeAlphaModel {
    pub fn new(alpha: f64) -> Self {
        Self { alpha, coef: Vec::new(), intercept: 0.0, mean: Vec::new(), scale: Vec::new() }
    }

    pub fn fit(&mut self, x: &[Vec<f64>], y: &[f64]) {
        let (xs, mu, sd) = standardize_fit(x);
        let f = xs[0].len();
        let y_mean = mean(y);
        let mut xtx = vec![vec![0.0; f]; f];
        let mut xty = vec![0.0; f];

        for (row, &yi) in xs.iter().zip(y.iter()) {
            let yc = yi - y_mean;
            for j in 0..f {
                xty[j] += row[j] * yc;
                for k in 0..f {
                    xtx[j][k] += row[j] * row[k];
                }
            }
        }
        for (j, row) in xtx.iter_mut().enumerate() {
            row[j] += self.alpha;
        }
        self.coef = solve_linear_system(&xtx, &xty);
        self.intercept = y_mean;
        self.mean = mu;
        self.scale = sd;
    }

    pub fn predict_one(&self, row: &[f64]) -> f64 {
        let mut s = self.intercept;
        for j in 0..self.coef.len() {
            s += ((row[j] - self.mean[j]) / self.scale[j]) * self.coef[j];
        }
        s
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Vec<f64> {
        x.iter().map(|r| self.predict_one(r)).collect()
    }
}

#[derive(Clone, Debug)]
struct Stump {
    feature_idx: usize,
    threshold: f64,
    left_val: f64,
    right_val: f64,
}

/// Pure-Rust Gradient Boosted Decision Stumps (nonlinear tree ensemble).
#[derive(Clone, Debug)]
pub struct DecisionStumpBooster {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub seed: u64,
    base_pred: f64,
    stumps: Vec<Stump>,
}

impl DecisionStumpBooster {
    pub fn new(n_estimators: usize, learning_rate: f64, seed: u64) -> Self {
        Self { n_estimators, learning_rate, seed, base_pred: 0.0, stumps: Vec::new() }
    }

    pub fn fit(&mut self, x: &[Vec<f64>], y: &[f64]) {
        let n = x.len();
        let f = x[0].len();
        let mut rng = Rng::new(self.seed);
        self.base_pred = mean(y);
        let mut preds = vec![self.base_pred; n];
        self.stumps.clear();

        for _ in 0..self.n_estimators {
            let resid: Vec<f64> = y.iter().zip(preds.iter()).map(|(a, b)| a - b).collect();
            let sub_n = ((n as f64) * 0.8).round().max(10.0) as usize;
            let idx: Vec<usize> = (0..sub_n.min(n)).map(|_| rng.next_usize(n)).collect();

            let r_sub: Vec<f64> = idx.iter().map(|&i| resid[i]).collect();
            let r_mean = mean(&r_sub);
            let mut best_sse: f64 = r_sub.iter().map(|&r| (r - r_mean).powi(2)).sum();
            let mut best: Option<Stump> = None;

            for j in 0..f {
                let col: Vec<f64> = idx.iter().map(|&i| x[i][j]).collect();
                for q_step in 1..=9 {
                    let thr = quantile(&col, (q_step as f64) * 0.1);
                    let (mut l_sum, mut r_sum, mut nl, mut nr) = (0.0, 0.0, 0usize, 0usize);
                    for (&c, &r) in col.iter().zip(r_sub.iter()) {
                        if c <= thr {
                            l_sum += r;
                            nl += 1;
                        } else {
                            r_sum += r;
                            nr += 1;
                        }
                    }
                    if nl < 3 || nr < 3 {
                        continue;
                    }
                    let lv = l_sum / (nl as f64);
                    let rv = r_sum / (nr as f64);
                    let sse: f64 = col
                        .iter()
                        .zip(r_sub.iter())
                        .map(|(&c, &r)| if c <= thr { (r - lv).powi(2) } else { (r - rv).powi(2) })
                        .sum();
                    if sse < best_sse {
                        best_sse = sse;
                        best = Some(Stump { feature_idx: j, threshold: thr, left_val: lv, right_val: rv });
                    }
                }
            }
            let Some(stump) = best else { break };
            for i in 0..n {
                preds[i] += self.learning_rate
                    * if x[i][stump.feature_idx] <= stump.threshold {
                        stump.left_val
                    } else {
                        stump.right_val
                    };
            }
            self.stumps.push(stump);
        }
    }

    pub fn predict(&self, x: &[Vec<f64>]) -> Vec<f64> {
        x.iter()
            .map(|row| {
                let mut p = self.base_pred;
                for s in &self.stumps {
                    p += self.learning_rate
                        * if row[s.feature_idx] <= s.threshold { s.left_val } else { s.right_val };
                }
                p
            })
            .collect()
    }
}

/// Purged & Embargoed K-Fold splits matching the Lean 4 verified zero-leakage specification.
pub fn purged_kfold_splits(
    n_samples: usize,
    n_splits: usize,
    purge: usize,
    embargo: usize,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut splits = Vec::with_capacity(n_splits);
    let base = n_samples / n_splits;
    let rem = n_samples % n_splits;
    let mut cur = 0usize;
    for k in 0..n_splits {
        let fsize = base + usize::from(k < rem);
        let test_start = cur;
        let test_end = cur + fsize;
        let test_idx: Vec<usize> = (test_start..test_end).collect();
        let train_idx: Vec<usize> = (0..n_samples)
            .filter(|&i| (i + purge < test_start) || (i >= test_end + embargo))
            .collect();
        splits.push((train_idx, test_idx));
        cur = test_end;
    }
    splits
}

pub fn signal_to_weights_top_k(signal: &[f64], top_k: usize) -> Vec<f64> {
    let n = signal.len();
    let k = top_k.clamp(1, n);
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        let va = if signal[a].is_nan() { f64::NEG_INFINITY } else { signal[a] };
        let vb = if signal[b].is_nan() { f64::NEG_INFINITY } else { signal[b] };
        va.total_cmp(&vb)
    });
    let mut w = vec![0.0; n];
    for &i in &idx[(n - k)..] {
        w[i] = 1.0 / (k as f64);
    }
    w
}

pub fn signal_to_weights_long_only(signal: &[f64]) -> Vec<f64> {
    let n = signal.len();
    let clean: Vec<f64> = signal.iter().map(|&x| if x.is_nan() { 0.0 } else { x }).collect();
    let min_v = clean.iter().copied().fold(f64::INFINITY, f64::min);
    let shifted: Vec<f64> = clean.iter().map(|&x| x - min_v).collect();
    let s: f64 = shifted.iter().sum();
    if s < 1e-12 {
        vec![1.0 / (n as f64); n]
    } else {
        shifted.into_iter().map(|x| x / s).collect()
    }
}
