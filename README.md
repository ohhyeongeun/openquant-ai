# OpenQuant AI (`openquant-ai`)

> **Accessible, zero-bloat AI Quantitative Investment Toolkit in pure NumPy.**
> 누구나 쉽게 퀀트 투자·AI 알파·포트폴리오 최적화·리스크 관리를 실험하고 적용할 수 있는 오픈소스 파이썬 퀀트 프레임워크입니다.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Rust 1.75+](https://img.shields.io/badge/rust-zero%20deps-orange.svg)](rust/)
[![Lean 4 Verified](https://img.shields.io/badge/Lean%204-formally%20verified-purple.svg)](lean/)
[![Core Dependency: NumPy Only](https://img.shields.io/badge/core%20deps-numpy%20only-brightgreen.svg)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why OpenQuant AI?

Most quantitative finance stacks require juggling 10+ heavy C/CUDA dependencies before running a single backtest. **OpenQuant AI** distills the full end-to-end AI quantitative investment pipeline into a clean, transparent, **pure-NumPy core**—complete with a **Python API**, **CLI (`openquant`)**, and optional **interactive web lab (`openquant serve`)**.

```mermaid
flowchart LR
    A["Market Data & Preprocessing<br/>(CSV, Synthetic, FracDiff, ADF, GARCH)"] --> B["Features & Labeling<br/>(RSI/MACD/PCA, Triple-Barrier, Sentiment)"]
    B --> C["AI Alpha & CV<br/>(Ridge/Lasso/GBDT/RL, Purged K-Fold, Walk-Forward)"]
    C --> D["Portfolio Optimization & TCA<br/>(Ledoit-Wolf, MVO, Risk Parity, HRP, Black-Litterman)"]
    D --> E["Backtesting & XAI<br/>(Slippage/Costs, DSR, Brinson, SHAP)"]
    E --> F["Risk, Regimes & MLOps<br/>(VaR/CVaR, Stress Tests, HMM, CUSUM, PSI/KS Drift)"]
```

---

## Feature Catalog

| Module | Quantitative Techniques Implemented |
| :--- | :--- |
| **`openquant.data`** | `MarketData` (wide CSV + multi-regime synthetic market generator), `simple_returns`, `log_returns`, `handle_missing`, `winsorize`, `zscore_normalize`, `cross_sectional_rank`, `cross_sectional_zscore`, `fractional_diff`, `adf_test_stat`, `realized_volatility`, `ewma_volatility`, `garch11_volatility` |
| **`openquant.features`** | `sma`, `ema`, `rsi`, `macd`, `bollinger_bands`, `atr`, `momentum`, `mean_reversion_zscore`, `build_feature_matrix` (strictly causal 3D tensor), `pca_transform`, `fixed_horizon_labels`, `triple_barrier_labels`, `FinancialSentimentAnalyzer` (English + Korean news lexicon) |
| **`openquant.alpha`** | `RidgeAlphaModel`, `LassoAlphaModel`, `LogisticAlphaModel`, `DecisionStumpBooster` (pure-NumPy GBDT), `RandomSubspaceEnsemble`, `QLearningTradingAgent` (RL tactical timing), `combine_alphas` (equal / IC-weighted / orthogonalized), `information_coefficient` (IC, Rank IC, ICIR), `signal_to_weights`, `purged_kfold_splits`, `walk_forward_splits` |
| **`openquant.portfolio`** | `sample_covariance`, `ewma_covariance`, `ledoit_wolf_shrinkage`, `equal_weight`, `inverse_volatility`, `minimum_variance`, `mean_variance_optimize` (box + turnover constraints), `max_sharpe_optimize`, `risk_parity` (Equal Risk Contribution), `black_litterman` (AI views + equilibrium), `hierarchical_risk_parity` (HRP), `risk_contributions`, `estimate_market_impact` (Almgren-Chriss TCA), `twap_schedule`, `vwap_schedule` |
| **`openquant.risk`** | `historical_var`, `parametric_var`, `cornish_fisher_var`, `monte_carlo_var`, `expected_shortfall` (CVaR), `run_stress_tests` (2008 Crash, 2022 Rate Spike, Stagflation, Liquidity Freeze, custom shocks), `GaussianHMM` (Baum-Welch EM + Viterbi market regime detection), `cusum_change_points`, `population_stability_index` (PSI), `ks_drift_test`, `DriftMonitor` |
| **`openquant.backtest`** | `Backtester` (commission, slippage, rebalance schedule, drawdown circuit breaker), `WalkForwardValidator`, `compute_metrics` (CAGR, Sharpe, Sortino, Calmar, MDD, Information Ratio, Alpha, Beta, Turnover), `bootstrap_sharpe_pvalue`, `deflated_sharpe_ratio`, `brinson_attribution`, `permutation_feature_importance`, `linear_shap_values`, `generate_markdown_report` |
| **`openquant.strategies`** | Plug-and-play strategies: `equal_weight`, `momentum`, `mean_reversion`, `risk_parity`, `hrp`, `min_variance`, `ai_alpha_mvo`, `regime_adaptive` |

---

## Installation

```bash
git clone https://github.com/ohhyeongeun/openquant-ai.git
cd openquant-ai

# Core library (requires only NumPy!)
pip install -e .

# With Rich CLI tables + interactive FastAPI web lab + dev tools
pip install -e ".[all]"
```

---

## Quickstart (Python)

```python
import numpy as np
from openquant import (
    BacktestConfig,
    Backtester,
    STRATEGY_REGISTRY,
    generate_synthetic_market,
    simple_returns,
)

# 1. Load your own wide CSV (`MarketData.from_csv("prices.csv")`) or generate a multi-regime market
market = generate_synthetic_market(n_days=756, seed=42)
bm_returns = np.mean(simple_returns(market.close), axis=1)

# 2. Configure realistic transaction costs & slippage
bt = Backtester(BacktestConfig(commission_bps=5.0, slippage_bps=3.0, rebalance_every=10))

# 3. Run any built-in strategy or pass your own `weight_fn(t, market, current_w)`
for name in ("equal_weight", "risk_parity", "hrp", "ai_alpha_mvo", "regime_adaptive"):
    res = bt.run(market, STRATEGY_REGISTRY[name](), warmup=90, benchmark_returns=bm_returns)
    m = res.metrics
    print(f"{name:<16} CAGR={m['cagr']*100:5.2f}%  Sharpe={m['sharpe_ratio']:.3f}  MDD={m['max_drawdown']*100:5.2f}%")
```

---

## Ready-to-Run Quant Programs (`programs/`)

In addition to the Python library, OpenQuant AI ships with **ready-to-run standalone quant programs** backed by the bundled [`data/sample_etf_prices.csv`](data/sample_etf_prices.csv) dataset (or live tickers via Yahoo Finance / your own CSV):

| Program | What It Does | Quick Run |
| :--- | :--- | :--- |
| **1. AI Factor Screener** | Ranks assets by Momentum, Low-Volatility, RSI, and causal AI Ridge Alpha (`STRONG BUY`..`AVOID`) | `python programs/01_market_screener.py` (or `--tickers SPY,QQQ,TLT,GLD,005930.KS`) |
| **2. Rebalance & TCA Planner** | Computes optimal weights (Risk Parity / HRP / MVO / MinVar), exact BUY/SELL share orders, Almgren-Chriss TCA impact, and VWAP slicing | `python programs/02_rebalance_planner.py --capital 100000 --method risk_parity` |
| **3. Interactive HTML Tearsheet** | Generates a self-contained HTML dashboard with SVG equity & drawdown charts, HMM regimes, VaR/CVaR, DSR, and stress tests | `python programs/03_html_tearsheet.py --strategy hrp --out tearsheet.html` |
| **4. Regime & Drift Watchdog** | Monitors HMM market regimes, CUSUM structural breaks, and PSI/KS concept drift with retrain alerts & risk scaling | `python programs/04_regime_drift_watchdog.py --recent-days 90` |
| **5. OpenQuant AI Web Studio** | Local FastAPI web app with interactive backtester, CSV paste input, portfolio optimizer, stress tester, and EN/KO sentiment | `openquant serve` → `http://127.0.0.1:8000` |

---

## CLI Usage

```bash
# Download live daily adjusted prices from Yahoo Finance into a wide CSV (zero extra deps!)
openquant fetch SPY,QQQ,IWM,TLT,GLD,VNQ --period 2y --out my_prices.csv

# Run multi-strategy benchmark + HMM market regime summary + save Markdown tearsheet
openquant demo --csv data/sample_etf_prices.csv --report tearsheet.md

# Backtest a specific strategy on your own CSV (wide format: date,AAPL,MSFT,TLT,GLD,...)
openquant backtest --csv data/sample_etf_prices.csv --strategy hrp --rebalance 20 --dd-stop 0.15

# Optimize portfolio weights & inspect % risk contributions
openquant optimize --csv data/sample_etf_prices.csv --method risk_parity --max-weight 0.35

# Run VaR / CVaR tail risk & crisis stress tests
openquant risk --csv data/sample_etf_prices.csv

# Score English or Korean financial news sentiment
openquant sentiment "반도체 기업 사상 최대 호실적 달성하며 주가 급등"

# Launch the local interactive OpenQuant AI Studio web dashboard (http://127.0.0.1:8000)
openquant serve
```

---

## Examples & Guides

- [examples/01_quickstart_backtest.py](examples/01_quickstart_backtest.py) — Compare 8 quant strategies with transaction costs
- [examples/02_ai_alpha_walkforward.py](examples/02_ai_alpha_walkforward.py) — Purged Walk-Forward ML/GBDT alpha, orthogonal combination & SHAP/XAI
- [examples/03_portfolio_optimization_compare.py](examples/03_portfolio_optimization_compare.py) — Ledoit-Wolf, MinVar, MaxSharpe, Risk Parity, HRP, Black-Litterman & VWAP/TCA
- [examples/04_risk_regime_and_drift.py](examples/04_risk_regime_and_drift.py) — VaR/CVaR, Stress Testing, Gaussian HMM Regimes, CUSUM & PSI/KS Drift Monitoring
- [examples/05_rl_trading_agent.py](examples/05_rl_trading_agent.py) — Q-Learning RL tactical timing & EN/KO news sentiment signals
- **[한국어 실전 퀀트 가이드 (docs/QUANT_GUIDE_KO.md)](docs/QUANT_GUIDE_KO.md)** — 단계별 퀀트 기법 설명 및 실전 활용법

---

## High-Performance Pure-Rust Engine (`rust/`)

For production speed and zero runtime dependencies, OpenQuant AI includes a full native **Rust** implementation (`openquant-rs`, `std`-only — **zero external crates**!) implementing the same quant engine and standalone CLI commands:

```bash
cd rust
cargo test --release
cargo build --release

# Run native Rust quant programs
./target/release/openquant-rs demo --csv ../data/sample_etf_prices.csv
./target/release/openquant-rs screen --csv ../data/sample_etf_prices.csv
./target/release/openquant-rs rebalance --csv ../data/sample_etf_prices.csv --method risk_parity --capital 100000
./target/release/openquant-rs watchdog --csv ../data/sample_etf_prices.csv --recent-days 90
./target/release/openquant-rs tearsheet --csv ../data/sample_etf_prices.csv --strategy hrp --out tearsheet_rs.html
./target/release/openquant-rs risk --csv ../data/sample_etf_prices.csv
./target/release/openquant-rs sentiment "반도체 기업 사상 최대 호실적 달성하며 주가 급등"
```

---

## Formal Verification in Lean 4 (`lean/`)

Core mathematical invariants shared by the Python and Rust engines are **kernel-verified in Lean 4** ([`lean/OpenQuantVerify.lean`](lean/OpenQuantVerify.lean)) with **zero `sorry` and zero custom axioms**:

- **Purged & Embargoed K-Fold CV**: `purged_kfold_disjoint`, `purged_kfold_before_gap`, `purged_kfold_embargo_gap` (proves zero train/test overlap and strict purge/embargo buffers)
- **Brinson-Fachler Attribution**: `brinson_exact_decomposition` (proves `Allocation + Selection + Interaction = Active Return` identically for any `N` assets)
- **Linear SHAP Explainability**: `linear_shap_efficiency` (proves exact additivity `∑ SHAP_i = f(x) - E[f(bg)]`)
- **Tail Risk Monotonicity**: `cvar_ge_var` (proves Expected Shortfall ≥ VaR universally)
- **Portfolio & Execution Mechanics**: `running_peak_ge_both`, `drawdown_bounds`, `turnover_nonneg`, `turnover_self_zero`, `twap_exact_conservation`, `sumSqDev_nonneg`

```bash
cd lean
lake build
lake env lean --run Main.lean
```

Cross-verify numerical parity and benchmark speed between Python and Rust:

```bash
python scripts/cross_verify.py
```

Verified on `data/sample_etf_prices.csv` (756 trading days × 8 ETFs, 8 full backtest strategies):

| Metric | Python (`openquant`) | Rust (`openquant-rs`) | Parity / Speedup |
| :--- | ---: | ---: | ---: |
| 8-Strategy Full Benchmark Runtime | `13,346.8 ms` | `206.4 ms` | **64.7x faster** |
| Equal Weight / Momentum / Mean Reversion CAGR | `+19.82%` / `+7.21%` / `+20.99%` | `+19.82%` / `+7.21%` / `+20.99%` | **≤ 0.004% diff** |
| Risk Parity / HRP / Min Variance CAGR | `+13.90%` / `+15.05%` / `+9.58%` | `+13.90%` / `+15.05%` / `+9.58%` | **≤ 0.005% diff** |
| Risk Parity / HRP Sharpe Ratio | `0.936` / `1.089` | `0.936` / `1.089` | **Exact match** |

---

## Running Tests

```bash
pytest -v
ruff check src programs examples scripts tests
```

### Cross-check against GS Quant (optional)

`tests/test_gs_quant_crosscheck.py` compares returns, SMA, Bollinger Bands, MACD, RSI, volatility and drawdown with
[GS Quant](https://github.com/goldmansachs/gs-quant). It needs no Goldman Sachs account and blocks network access.
RSI is compared after the warm-up period because the two libraries seed the first average differently.

```bash
pip install -e ".[dev,crosscheck]"
pytest -v tests/test_gs_quant_crosscheck.py
```

---

## Disclaimer

This software is provided strictly for **educational, research, and analytical purposes**. Nothing in this repository constitutes investment advice, financial recommendation, or an offer to buy or sell any security. Past or simulated backtest performance does not guarantee future results.
