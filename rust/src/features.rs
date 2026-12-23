//! Technical indicators, causal 3D feature tensor, Triple-Barrier labeling, and EN/KO sentiment.

use crate::data::{simple_returns, std_dev, MarketData};

pub fn sma_1d(prices: &[f64], window: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; prices.len()];
    if window == 0 || prices.len() < window {
        return out;
    }
    let mut sum: f64 = prices[..window].iter().sum();
    out[window - 1] = sum / (window as f64);
    for t in window..prices.len() {
        sum += prices[t] - prices[t - window];
        out[t] = sum / (window as f64);
    }
    out
}

pub fn ema_1d(prices: &[f64], span: usize) -> Vec<f64> {
    if prices.is_empty() {
        return Vec::new();
    }
    let alpha = 2.0 / ((span as f64) + 1.0);
    let mut out = vec![prices[0]; prices.len()];
    for t in 1..prices.len() {
        out[t] = alpha * prices[t] + (1.0 - alpha) * out[t - 1];
    }
    out
}

pub fn rsi_1d(prices: &[f64], period: usize) -> Vec<f64> {
    let n = prices.len();
    let mut out = vec![f64::NAN; n];
    if n <= period || period == 0 {
        return out;
    }
    let mut avg_g = 0.0;
    let mut avg_l = 0.0;
    for t in 1..=period {
        let d = prices[t] - prices[t - 1];
        if d > 0.0 {
            avg_g += d;
        } else {
            avg_l -= d;
        }
    }
    avg_g /= period as f64;
    avg_l /= period as f64;
    out[period] = 100.0 - 100.0 / (1.0 + avg_g / avg_l.max(1e-12));

    for t in (period + 1)..n {
        let d = prices[t] - prices[t - 1];
        let g = d.max(0.0);
        let l = (-d).max(0.0);
        avg_g = (avg_g * ((period - 1) as f64) + g) / (period as f64);
        avg_l = (avg_l * ((period - 1) as f64) + l) / (period as f64);
        out[t] = 100.0 - 100.0 / (1.0 + avg_g / avg_l.max(1e-12));
    }
    out
}

pub fn macd_1d(prices: &[f64], fast: usize, slow: usize, signal: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let e_fast = ema_1d(prices, fast);
    let e_slow = ema_1d(prices, slow);
    let macd_line: Vec<f64> = e_fast.iter().zip(e_slow.iter()).map(|(a, b)| a - b).collect();
    let sig_line = ema_1d(&macd_line, signal);
    let hist: Vec<f64> = macd_line.iter().zip(sig_line.iter()).map(|(a, b)| a - b).collect();
    (macd_line, sig_line, hist)
}

pub fn momentum_1d(prices: &[f64], lookback: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; prices.len()];
    for t in lookback..prices.len() {
        out[t] = prices[t] / prices[t - lookback].max(1e-12) - 1.0;
    }
    out
}

pub fn mean_reversion_zscore_1d(prices: &[f64], window: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; prices.len()];
    if prices.len() < window || window < 2 {
        return out;
    }
    for t in (window - 1)..prices.len() {
        let sl = &prices[t + 1 - window..=t];
        let m: f64 = sl.iter().sum::<f64>() / (window as f64);
        let sd = std_dev(sl, 1);
        out[t] = -(prices[t] - m) / sd.max(1e-8);
    }
    out
}

/// Builds a strictly causal 3D feature tensor `[t][asset][feature]` (9 features per asset).
pub fn build_feature_matrix(market: &MarketData) -> (Vec<Vec<Vec<f64>>>, Vec<String>) {
    let t_len = market.n_periods();
    let n_assets = market.n_assets();
    let rets = simple_returns(&market.close);
    let names = vec![
        "mom_5d".into(),
        "mom_20d".into(),
        "mom_60d".into(),
        "mr_zscore_20d".into(),
        "rsi_14_norm".into(),
        "macd_hist_pct".into(),
        "vol_20d".into(),
        "vol_ratio_20_60".into(),
        "bollinger_pct_b".into(),
    ];

    let mut tensor = vec![vec![vec![f64::NAN; names.len()]; n_assets]; t_len];

    for j in 0..n_assets {
        let col: Vec<f64> = (0..t_len).map(|t| market.close[t][j]).collect();
        let mut r_col = vec![0.0; t_len];
        for t in 1..t_len {
            r_col[t] = rets[t - 1][j];
        }

        let m5 = momentum_1d(&col, 5);
        let m20 = momentum_1d(&col, 20);
        let m60 = momentum_1d(&col, 60);
        let mr20 = mean_reversion_zscore_1d(&col, 20);
        let rsi14 = rsi_1d(&col, 14);
        let (_, _, mhist) = macd_1d(&col, 12, 26, 9);
        let sma20 = sma_1d(&col, 20);

        for t in 0..t_len {
            let v20 = if t >= 19 { std_dev(&r_col[t - 19..=t], 1) } else { f64::NAN };
            let v60 = if t >= 59 { std_dev(&r_col[t - 59..=t], 1) } else { f64::NAN };
            let bb = if t >= 19 {
                let p_sd = std_dev(&col[t - 19..=t], 1);
                let up = sma20[t] + 2.0 * p_sd;
                let lo = sma20[t] - 2.0 * p_sd;
                (col[t] - lo) / (up - lo).max(1e-8) - 0.5
            } else {
                f64::NAN
            };

            tensor[t][j] = vec![
                m5[t],
                m20[t],
                m60[t],
                mr20[t],
                (rsi14[t] - 50.0) / 50.0,
                mhist[t] / col[t].max(1e-8),
                v20 * 252.0_f64.sqrt(),
                v20 / v60.max(1e-8) - 1.0,
                bb,
            ];
        }
    }
    (tensor, names)
}

pub fn fixed_horizon_labels(close: &[Vec<f64>], horizon: usize) -> Vec<Vec<f64>> {
    let t_len = close.len();
    let n = if t_len > 0 { close[0].len() } else { 0 };
    let mut out = vec![vec![f64::NAN; n]; t_len];
    if t_len <= horizon {
        return out;
    }
    for t in 0..(t_len - horizon) {
        for j in 0..n {
            out[t][j] = close[t + horizon][j] / close[t][j].max(1e-12) - 1.0;
        }
    }
    out
}

pub fn triple_barrier_labels(prices: &[f64], horizon: usize, pt_mult: f64, sl_mult: f64, vol_window: usize) -> Vec<f64> {
    let n = prices.len();
    let mut labels = vec![f64::NAN; n];
    if n <= vol_window + horizon {
        return labels;
    }
    let mut ret = vec![0.0; n];
    for t in 1..n {
        ret[t] = prices[t] / prices[t - 1].max(1e-12) - 1.0;
    }
    for t in vol_window..(n - horizon) {
        let vol = (std_dev(&ret[t + 1 - vol_window..=t], 1) * (horizon as f64).sqrt()).max(1e-4);
        let upper = pt_mult * vol;
        let lower = -sl_mult * vol;
        let mut first_up = horizon + 1;
        let mut first_dn = horizon + 1;
        for step in 1..=horizon {
            let pr = prices[t + step] / prices[t].max(1e-12) - 1.0;
            if pr >= upper && first_up > horizon {
                first_up = step;
            }
            if pr <= lower && first_dn > horizon {
                first_dn = step;
            }
        }
        labels[t] = if first_up < first_dn && first_up <= horizon {
            1.0
        } else if first_dn < first_up && first_dn <= horizon {
            -1.0
        } else {
            let final_r = prices[t + horizon] / prices[t].max(1e-12) - 1.0;
            if final_r > 0.25 * vol {
                1.0
            } else if final_r < -0.25 * vol {
                -1.0
            } else {
                0.0
            }
        };
    }
    labels
}

#[derive(Clone, Debug)]
pub struct SentimentScore {
    pub compound: f64,
    pub positive: f64,
    pub negative: f64,
}

/// Bilingual English + Korean financial sentiment lexicon analyzer.
pub fn analyze_sentiment(text: &str) -> SentimentScore {
    const POS: &[(&str, f64)] = &[
        ("beat", 1.4), ("beats", 1.4), ("surge", 1.6), ("surges", 1.6), ("rally", 1.5),
        ("growth", 1.2), ("strong", 1.2), ("bullish", 1.8), ("upgrade", 1.6), ("profit", 1.2),
        ("record", 1.3), ("outperform", 1.5), ("optimistic", 1.3), ("recovery", 1.3),
        ("상승", 1.3), ("급등", 1.7), ("호실적", 1.7), ("성장", 1.3), ("강세", 1.5),
        ("상향", 1.5), ("흑자", 1.4), ("최고치", 1.5), ("반등", 1.3), ("호재", 1.6),
    ];
    const NEG: &[(&str, f64)] = &[
        ("miss", 1.4), ("misses", 1.4), ("plunge", 1.7), ("crash", 2.0), ("selloff", 1.6),
        ("bearish", 1.8), ("downgrade", 1.6), ("loss", 1.3), ("recession", 1.8), ("default", 2.0),
        ("warning", 1.4), ("decline", 1.2), ("weak", 1.2), ("fear", 1.3), ("risk", 0.8),
        ("하락", 1.3), ("급락", 1.8), ("악재", 1.7), ("적자", 1.5), ("약세", 1.5),
        ("하향", 1.5), ("침체", 1.7), ("우려", 1.3), ("부진", 1.4), ("위기", 1.8), ("손실", 1.4),
    ];
    const NEGATORS: &[&str] = &["not", "no", "never", "without", "unlikely", "않", "없", "아니"];

    let lower = text.to_lowercase();
    let tokens: Vec<String> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();

    let mut pos_sum = 0.0;
    let mut neg_sum = 0.0;

    for (i, tok) in tokens.iter().enumerate() {
        let negated = i > 0 && NEGATORS.contains(&tokens[i - 1].as_str());
        let mut pv = POS.iter().find(|&&(w, _)| w == tok).map(|&(_, v)| v).unwrap_or(0.0);
        let mut nv = NEG.iter().find(|&&(w, _)| w == tok).map(|&(_, v)| v).unwrap_or(0.0);

        if pv == 0.0 && nv == 0.0 && tok.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c)) {
            if let Some(&(_, v)) = POS.iter().find(|&&(w, _)| tok.contains(w)) {
                pv = v;
            } else if let Some(&(_, v)) = NEG.iter().find(|&&(w, _)| tok.contains(w)) {
                nv = v;
            }
        }
        if negated {
            std::mem::swap(&mut pv, &mut nv);
            pv *= 0.8;
            nv *= 0.8;
        }
        pos_sum += pv;
        neg_sum += nv;
    }

    let raw = pos_sum - neg_sum;
    let compound = raw / (raw * raw + 9.0).sqrt();
    SentimentScore {
        compound: (compound * 10_000.0).round() / 10_000.0,
        positive: (pos_sum * 10_000.0).round() / 10_000.0,
        negative: (neg_sum * 10_000.0).round() / 10_000.0,
    }
}
