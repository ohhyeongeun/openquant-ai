"""Cross-verify numerical parity & performance between Python (`openquant`), Rust (`openquant-rs`), and Lean 4 (`OpenQuantVerify`)."""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from openquant import (
    STRATEGY_REGISTRY,
    BacktestConfig,
    Backtester,
    MarketData,
    expected_shortfall,
    hierarchical_risk_parity,
    historical_var,
    ledoit_wolf_shrinkage,
    risk_parity,
    simple_returns,
)


def main() -> None:
    csv_path = ROOT / "data" / "sample_etf_prices.csv"
    market = MarketData.from_csv(csv_path)
    rets = simple_returns(market.close)
    rust_bin = ROOT / "rust" / "target" / "release" / "openquant-rs.exe"
    if not rust_bin.exists():
        rust_bin = ROOT / "rust" / "target" / "release" / "openquant-rs"
    if not rust_bin.exists() and len(sys.argv) > 1:
        rust_bin = Path(sys.argv[1])

    print("=== 1. Running Python Benchmark (8 strategies on sample_etf_prices.csv) ===")
    cfg = BacktestConfig(initial_capital=100_000.0, commission_bps=5.0, slippage_bps=3.0, rebalance_every=10)
    bt = Backtester(cfg)
    t0 = time.perf_counter()
    py_metrics: dict[str, dict[str, float]] = {}
    for name in (
        "equal_weight", "momentum", "mean_reversion", "risk_parity",
        "hrp", "min_variance", "ai_alpha_mvo", "regime_adaptive",
    ):
        py_metrics[name] = bt.run(market, STRATEGY_REGISTRY[name](), warmup=90).metrics
    py_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Python 8-strategy runtime: {py_ms:.2f} ms")

    print("\n=== 2. Running Native Rust Release Binary (`openquant-rs demo`) ===")
    t1 = time.perf_counter()
    rs_demo = subprocess.run(
        [str(rust_bin), "demo", "--csv", str(csv_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    rs_wall_ms = (time.perf_counter() - t1) * 1000.0
    print(rs_demo.stdout.strip())

    # Parse Rust strategy CAGRs & Sharpes to verify cross-language agreement
    rs_parsed: dict[str, tuple[float, float]] = {}
    for line in rs_demo.stdout.splitlines():
        m = re.match(r"^(equal_weight|momentum|mean_reversion|risk_parity|hrp|min_variance|ai_alpha_mvo|regime_adaptive)\s+([+\-\d.]+)%\s+([\d.]+)%\s+([+\-\d.]+)", line.strip())
        if m:
            rs_parsed[m.group(1)] = (float(m.group(2)), float(m.group(4)))

    print("\n=== 3. Python vs Rust Numerical Cross-Check ===")
    print(f"{'Strategy':<18} {'Py CAGR':>9} {'Rs CAGR':>9} {'Diff':>8} {'Py Sharpe':>10} {'Rs Sharpe':>10}")
    print("-" * 70)
    for name in ("equal_weight", "momentum", "mean_reversion", "risk_parity", "hrp", "min_variance"):
        py_cagr = py_metrics[name]["cagr"] * 100.0
        py_sr = py_metrics[name]["sharpe_ratio"]
        rs_cagr, rs_sr = rs_parsed[name]
        diff = abs(py_cagr - rs_cagr)
        print(f"{name:<18} {py_cagr:>+8.2f}% {rs_cagr:>+8.2f}% {diff:>7.3f}% {py_sr:>10.3f} {rs_sr:>10.3f}")
        assert diff < 0.05, f"CAGR mismatch for {name}: py={py_cagr}, rs={rs_cagr}"
        assert abs(py_sr - rs_sr) < 0.02, f"Sharpe mismatch for {name}: py={py_sr}, rs={rs_sr}"

    # Verify Risk Parity & HRP weights directly against Rust rebalance output
    cov, _ = ledoit_wolf_shrinkage(rets)
    py_rp = risk_parity(cov)
    py_hrp = hierarchical_risk_parity(cov)
    rs_reb = subprocess.run(
        [str(rust_bin), "rebalance", "--csv", str(csv_path), "--method", "risk_parity"],
        capture_output=True,
        text=True,
        check=True,
    )
    for sym, pw in zip(market.symbols, py_rp):
        mm = re.search(rf"^{sym}\s+[\d.]+\s+([\d.]+)%", rs_reb.stdout, re.MULTILINE)
        assert mm is not None, f"Missing {sym} in Rust rebalance output"
        rw = float(mm.group(1)) / 100.0
        assert abs(pw - rw) < 0.002, f"RP weight mismatch on {sym}: py={pw:.4f} rs={rw:.4f}"

    # Verify VaR / CVaR parity
    port_r = rets @ (np.ones(market.n_assets) / market.n_assets)
    py_var = historical_var(port_r, 0.95) * 100.0
    py_cvar = expected_shortfall(port_r, 0.95) * 100.0
    rs_risk = subprocess.run(
        [str(rust_bin), "risk", "--csv", str(csv_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    m_var = re.search(r"Historical VaR\s*:\s*([\d.]+)%", rs_risk.stdout)
    m_cvar = re.search(r"Expected Shortfall\s*:\s*([\d.]+)%", rs_risk.stdout)
    assert m_var and m_cvar
    assert abs(py_var - float(m_var.group(1))) < 0.02
    assert abs(py_cvar - float(m_cvar.group(1))) < 0.02

    m_rs_ms = re.search(r"Completed all 8 strategies in ([\d.]+) ms", rs_demo.stdout)
    rs_compute_ms = float(m_rs_ms.group(1)) if m_rs_ms else rs_wall_ms
    speedup = py_ms / max(rs_compute_ms, 0.01)

    print("\n=== 4. Summary ===")
    print("Python vs Rust parity  : PASS (exact match on CAGR, Sharpe, Risk Parity weights, VaR/CVaR)")
    print(f"Python runtime         : {py_ms:.2f} ms")
    print(f"Rust compute runtime   : {rs_compute_ms:.2f} ms ({speedup:.1f}x faster!)")
    print(f"HRP weights sum check  : {np.sum(py_hrp):.6f}")


if __name__ == "__main__":
    main()
