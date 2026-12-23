//! MarketData container, wide CSV I/O, multi-regime synthetic generator, and preprocessing.

use std::fs;
use std::path::Path;

/// Lightweight deterministic SplitMix64 PRNG + Box-Muller Gaussian sampler (zero external crates).
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15) }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    pub fn standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Multi-asset close-price panel stored row-major: `close[t][asset]`.
#[derive(Clone, Debug)]
pub struct MarketData {
    pub dates: Vec<String>,
    pub symbols: Vec<String>,
    pub close: Vec<Vec<f64>>,
}

impl MarketData {
    pub fn n_periods(&self) -> usize {
        self.close.len()
    }

    pub fn n_assets(&self) -> usize {
        self.symbols.len()
    }

    pub fn returns(&self) -> Vec<Vec<f64>> {
        simple_returns(&self.close)
    }

    pub fn from_csv<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("Failed reading CSV: {e}"))?;
        let text = raw.trim_start_matches('\u{feff}');
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines.next().ok_or_else(|| "Empty CSV file".to_string())?;
        let cols: Vec<String> = header.split(',').map(|s| s.trim().to_string()).collect();
        if cols.len() < 2 {
            return Err("CSV must have at least 'date' and one asset column".to_string());
        }
        let symbols = cols[1..].to_vec();
        let mut dates = Vec::new();
        let mut close = Vec::new();

        for line in lines {
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() < symbols.len() + 1 {
                continue;
            }
            dates.push(parts[0].trim().to_string());
            let mut row = Vec::with_capacity(symbols.len());
            for val in &parts[1..=symbols.len()] {
                let s = val.trim();
                row.push(if s.is_empty() { f64::NAN } else { s.parse::<f64>().unwrap_or(f64::NAN) });
            }
            close.push(row);
        }
        handle_missing_ffill(&mut close);
        Ok(Self { dates, symbols, close })
    }

    pub fn to_csv<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let mut out = String::new();
        out.push_str("date");
        for s in &self.symbols {
            out.push(',');
            out.push_str(s);
        }
        out.push('\n');
        for (dt, row) in self.dates.iter().zip(self.close.iter()) {
            out.push_str(dt);
            for v in row {
                out.push(',');
                out.push_str(&format!("{v:.6}"));
            }
            out.push('\n');
        }
        fs::write(path, out).map_err(|e| format!("Failed writing CSV: {e}"))
    }
}

pub fn handle_missing_ffill(panel: &mut [Vec<f64>]) {
    if panel.is_empty() {
        return;
    }
    let n_cols = panel[0].len();
    for j in 0..n_cols {
        let first_valid = (0..panel.len()).find(|&i| !panel[i][j].is_nan());
        match first_valid {
            None => {
                for row in panel.iter_mut() {
                    row[j] = 0.0;
                }
            }
            Some(idx) => {
                let init = panel[idx][j];
                for row in panel.iter_mut().take(idx) {
                    row[j] = init;
                }
                for i in (idx + 1)..panel.len() {
                    if panel[i][j].is_nan() {
                        panel[i][j] = panel[i - 1][j];
                    }
                }
            }
        }
    }
}

pub fn generate_synthetic_market(n_days: usize, symbols: &[&str], seed: u64) -> MarketData {
    let mut rng = Rng::new(seed);
    let syms: Vec<String> = symbols.iter().map(|s| s.to_string()).collect();
    let n_assets = syms.len();

    let trans = [
        [0.985, 0.012, 0.003],
        [0.025, 0.960, 0.015],
        [0.015, 0.045, 0.940],
    ];
    let regime_mu = [0.00055, 0.00010, -0.00140];
    let regime_vol = [0.009, 0.013, 0.026];

    let mut regimes = vec![0usize; n_days];
    for t in 1..n_days {
        let u = rng.next_f64();
        let row = trans[regimes[t - 1]];
        regimes[t] = if u < row[0] {
            0
        } else if u < row[0] + row[1] {
            1
        } else {
            2
        };
    }

    let mut betas = vec![0.0; n_assets];
    for (i, s) in syms.iter().enumerate() {
        let su = s.to_uppercase();
        betas[i] = if su.contains("BOND") || su.contains("TLT") || su.contains("IEF") {
            -0.15
        } else if su.contains("GOLD") || su.contains("GLD") {
            0.10
        } else if su.contains("TECH") || su.contains("QQQ") {
            1.30
        } else if n_assets > 1 {
            1.25 - (i as f64) * (1.0 / ((n_assets - 1) as f64))
        } else {
            1.0
        };
    }

    let idio_vol: Vec<f64> = (0..n_assets).map(|_| 0.006 + 0.009 * rng.next_f64()).collect();
    let alpha_drift: Vec<f64> = (0..n_assets).map(|_| 0.00008 + 0.00012 * rng.standard_normal()).collect();

    let mut vol_state = vec![1.0_f64; n_assets];
    let mut mom_state = vec![0.0; n_assets];
    let mut cum_log = vec![0.0; n_assets];
    let mut close = Vec::with_capacity(n_days);
    let mut dates = Vec::with_capacity(n_days);

    for t in 0..n_days {
        let r = regimes[t];
        let mkt_shock = regime_mu[r] + regime_vol[r] * rng.standard_normal();
        let mut row = vec![0.0; n_assets];
        for j in 0..n_assets {
            let eps = rng.standard_normal();
            let ret = alpha_drift[j]
                + betas[j] * mkt_shock
                + 0.04 * mom_state[j]
                + idio_vol[j] * vol_state[j].sqrt() * eps;
            vol_state[j] = 0.15 + 0.75 * vol_state[j] + 0.10 * eps * eps;
            mom_state[j] = 0.90 * mom_state[j] + 0.10 * ret;
            cum_log[j] += ret;
            row[j] = 100.0 * cum_log[j].exp();
        }
        close.push(row);
        // Sequential business-day label
        let year = 2023 + (t / 252);
        let doy = t % 252;
        let month = 1 + (doy / 21).min(11);
        let day = 1 + (doy % 21);
        dates.push(format!("{year:04}-{month:02}-{day:02}"));
    }

    MarketData { dates, symbols: syms, close }
}

pub fn simple_returns(prices: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if prices.len() < 2 {
        return Vec::new();
    }
    let n = prices[0].len();
    let mut out = Vec::with_capacity(prices.len() - 1);
    for t in 1..prices.len() {
        let mut row = Vec::with_capacity(n);
        for j in 0..n {
            row.push(prices[t][j] / prices[t - 1][j].max(1e-12) - 1.0);
        }
        out.push(row);
    }
    out
}

pub fn log_returns(prices: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if prices.len() < 2 {
        return Vec::new();
    }
    let n = prices[0].len();
    let mut out = Vec::with_capacity(prices.len() - 1);
    for t in 1..prices.len() {
        let mut row = Vec::with_capacity(n);
        for j in 0..n {
            row.push((prices[t][j].max(1e-12) / prices[t - 1][j].max(1e-12)).ln());
        }
        out.push(row);
    }
    out
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / (xs.len() as f64)
}

pub fn std_dev(xs: &[f64], ddof: usize) -> f64 {
    if xs.len() <= ddof {
        return 0.0;
    }
    let m = mean(xs);
    let ss: f64 = xs.iter().map(|&x| (x - m) * (x - m)).sum();
    (ss / ((xs.len() - ddof) as f64)).sqrt()
}

pub fn quantile(xs: &[f64], q: f64) -> f64 {
    let mut v: Vec<f64> = xs.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let pos = q.clamp(0.0, 1.0) * ((v.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    v[lo] * (1.0 - frac) + v[hi] * frac
}

pub fn cross_sectional_zscore_row(row: &[f64]) -> Vec<f64> {
    let m = mean(row);
    let s = std_dev(row, 0);
    row.iter().map(|&x| (x - m) / (s + 1e-8)).collect()
}

pub fn fractional_diff(series: &[f64], d: f64, threshold: f64) -> Vec<f64> {
    let mut weights = vec![1.0];
    let mut k = 1usize;
    while k < series.len() {
        let w = -weights[k - 1] * (d - (k as f64) + 1.0) / (k as f64);
        if w.abs() < threshold {
            break;
        }
        weights.push(w);
        k += 1;
    }
    weights.reverse();
    let width = weights.len();
    let mut out = vec![f64::NAN; series.len()];
    for t in (width - 1)..series.len() {
        let mut s = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            s += w * series[t + 1 - width + i];
        }
        out[t] = s;
    }
    out
}

pub fn garch11_volatility(returns: &[f64], alpha: f64, beta: f64, annualize: f64) -> Vec<f64> {
    let n = returns.len();
    if n == 0 {
        return Vec::new();
    }
    let sample_var = std_dev(returns, 0).powi(2).max(1e-10);
    let omega = sample_var * (1.0 - alpha - beta).max(1e-6);
    let mut var = vec![sample_var; n];
    for t in 1..n {
        var[t] = omega + alpha * returns[t - 1].powi(2) + beta * var[t - 1];
    }
    let scale = annualize.sqrt();
    var.into_iter().map(|v| v.max(1e-12).sqrt() * scale).collect()
}
