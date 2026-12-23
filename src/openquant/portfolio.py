"""Portfolio optimization, regularized covariance estimation, risk budgeting, and execution scheduling."""

from __future__ import annotations

import numpy as np


def _project_simplex_box(
    w: np.ndarray, lower: float = 0.0, upper: float = 1.0, target_sum: float = 1.0
) -> np.ndarray:
    """Project vector onto {w : sum(w) = target_sum, lower <= w_i <= upper} via bisection."""
    v = np.asarray(w, dtype=float)
    n = len(v)
    if lower * n > target_sum + 1e-12 or upper * n < target_sum - 1e-12:
        raise ValueError("Infeasible box constraints for target_sum.")
    lo = float(np.min(v) - upper - 1.0)
    hi = float(np.max(v) - lower + 1.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        proj = np.clip(v - mid, lower, upper)
        if float(np.sum(proj)) > target_sum:
            lo = mid
        else:
            hi = mid
    proj = np.clip(v - 0.5 * (lo + hi), lower, upper)
    s = float(np.sum(proj))
    return proj * (target_sum / s) if s > 1e-12 else np.full(n, target_sum / n)


def sample_covariance(returns: np.ndarray, annualize: int = 252) -> np.ndarray:
    """Standard annualized sample covariance matrix of shape (N, N)."""
    r = np.asarray(returns, dtype=float)
    cov = np.cov(r, rowvar=False, ddof=1)
    cov = np.atleast_2d(cov)
    return 0.5 * (cov + cov.T) * annualize


def ewma_covariance(returns: np.ndarray, lam: float = 0.94, annualize: int = 252) -> np.ndarray:
    """RiskMetrics time-varying EWMA covariance matrix (latest estimate, annualized)."""
    r = np.asarray(returns, dtype=float)
    t_len, _n_assets = r.shape
    rc = r - np.mean(r, axis=0, keepdims=True)
    cov = np.cov(rc[: min(30, t_len)], rowvar=False, ddof=1)
    cov = np.atleast_2d(cov).astype(float)
    for t in range(t_len):
        x = rc[t : t + 1].T
        cov = lam * cov + (1.0 - lam) * (x @ x.T)
    return 0.5 * (cov + cov.T) * annualize


def ledoit_wolf_shrinkage(
    returns: np.ndarray, annualize: int = 252
) -> tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage covariance estimator toward scaled identity.

    Regularizes high-dimensional noisy sample covariance matrices:
        Sigma_shrunk = delta * mu * I + (1 - delta) * S
    Returns (shrunk_annualized_cov, shrinkage_intensity_delta).
    """
    X = np.asarray(returns, dtype=float)
    t_len, n = X.shape
    Xc = X - np.mean(X, axis=0, keepdims=True)
    S = (Xc.T @ Xc) / t_len

    mu = float(np.trace(S) / n)
    target = mu * np.eye(n)
    d2 = float(np.sum((S - target) ** 2))

    if d2 < 1e-18:
        return target * annualize, 1.0

    # Estimate sum of asymptotic variances of entries of S
    b2_sum = 0.0
    for t in range(t_len):
        xt = Xc[t : t + 1].T
        diff = (xt @ xt.T) - S
        b2_sum += float(np.sum(diff * diff))
    b2 = min(b2_sum / (t_len * t_len), d2)
    delta = float(np.clip(b2 / d2, 0.0, 1.0))

    shrunk = delta * target + (1.0 - delta) * S
    shrunk = 0.5 * (shrunk + shrunk.T) * annualize
    return shrunk, delta


def equal_weight(n_assets: int) -> np.ndarray:
    """1/N naive diversification portfolio."""
    return np.full(n_assets, 1.0 / n_assets, dtype=float)


def inverse_volatility(cov: np.ndarray) -> np.ndarray:
    """Inverse-volatility weighted portfolio (w_i proportional to 1 / sigma_i)."""
    vols = np.sqrt(np.maximum(np.diag(np.asarray(cov, dtype=float)), 1e-12))
    inv_v = 1.0 / vols
    return inv_v / np.sum(inv_v)


def minimum_variance(
    cov: np.ndarray,
    max_weight: float = 1.0,
    min_weight: float = 0.0,
    max_iter: int = 600,
) -> np.ndarray:
    """Long-only / box-constrained Global Minimum Variance (GMV) portfolio."""
    sigma = np.asarray(cov, dtype=float)
    n = sigma.shape[0]
    sigma = 0.5 * (sigma + sigma.T) + 1e-9 * np.eye(n)
    lip = float(np.linalg.norm(sigma, ord=2))
    lr = 1.0 / max(2.0 * lip, 1e-8)

    w = _project_simplex_box(inverse_volatility(sigma), lower=min_weight, upper=max_weight)
    for _ in range(max_iter):
        grad = 2.0 * (sigma @ w)
        w_new = _project_simplex_box(w - lr * grad, lower=min_weight, upper=max_weight)
        if np.linalg.norm(w_new - w) < 1e-9:
            w = w_new
            break
        w = w_new
    return w


def mean_variance_optimize(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 3.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    prev_weights: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
    max_iter: int = 800,
) -> np.ndarray:
    """Markowitz Mean-Variance Optimization with optional turnover regularization.

    Maximizes: mu^T w - (risk_aversion / 2) w^T Sigma w - turnover_penalty * ||w - w_prev||_2^2
    subject to: sum(w) = 1, min_weight <= w_i <= max_weight.
    """
    mu = np.asarray(expected_returns, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    n = len(mu)
    sigma = 0.5 * (sigma + sigma.T) + 1e-9 * np.eye(n)
    w_prev = np.zeros(n) if prev_weights is None else np.asarray(prev_weights, dtype=float)

    # Effective Hessian for gradient descent on negative utility
    H = risk_aversion * sigma + 2.0 * turnover_penalty * np.eye(n)
    lip = float(np.linalg.norm(H, ord=2))
    lr = 1.0 / max(lip, 1e-8)

    w = _project_simplex_box(equal_weight(n), lower=min_weight, upper=max_weight)
    for _ in range(max_iter):
        grad = risk_aversion * (sigma @ w) - mu + 2.0 * turnover_penalty * (w - w_prev)
        w_new = _project_simplex_box(w - lr * grad, lower=min_weight, upper=max_weight)
        if np.linalg.norm(w_new - w) < 1e-9:
            w = w_new
            break
        w = w_new
    return w


def max_sharpe_optimize(
    expected_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float = 0.02,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> np.ndarray:
    """Maximum Sharpe Ratio (Tangency) portfolio via efficient-frontier search."""
    mu = np.asarray(expected_returns, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    best_w = equal_weight(len(mu))
    best_sr = -np.inf

    for gamma in np.geomspace(0.15, 40.0, 35):
        w = mean_variance_optimize(
            mu, sigma, risk_aversion=float(gamma), min_weight=min_weight, max_weight=max_weight
        )
        ret = float(w @ mu)
        vol = float(np.sqrt(max(w @ sigma @ w, 1e-12)))
        sr = (ret - risk_free_rate) / vol
        if sr > best_sr:
            best_sr = sr
            best_w = w
    return best_w


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> dict[str, np.ndarray | float]:
    """Compute portfolio volatility, marginal risk contribution (MRC), and % risk contribution (PRC)."""
    w = np.asarray(weights, dtype=float)
    sigma = np.asarray(cov, dtype=float)
    port_var = float(max(w @ sigma @ w, 1e-16))
    port_vol = float(np.sqrt(port_var))
    mrc = (sigma @ w) / port_vol
    rc = w * mrc
    prc = rc / port_vol
    return {
        "portfolio_volatility": port_vol,
        "marginal_risk_contribution": mrc,
        "risk_contribution": rc,
        "pct_risk_contribution": prc,
    }


def risk_parity(
    cov: np.ndarray,
    risk_budget: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    """Equal Risk Contribution (Risk Parity) optimizer via Spinu's convex formulation.

    Solves min_{x>0} 0.5 x^T Sigma x - sum_i b_i ln(x_i), then normalizes w = x / sum(x).
    """
    sigma = np.asarray(cov, dtype=float)
    n = sigma.shape[0]
    sigma = 0.5 * (sigma + sigma.T) + 1e-9 * np.eye(n)
    b = np.full(n, 1.0 / n) if risk_budget is None else np.asarray(risk_budget, dtype=float)
    b = b / np.sum(b)

    # Coordinate-wise exact Newton steps (Spinu 2013 / Roncalli CCD algorithm)
    x = inverse_volatility(sigma)
    for _ in range(max_iter):
        x_old = x.copy()
        sx = sigma @ x
        for i in range(n):
            a_ii = sigma[i, i]
            # Off-diagonal contribution
            off_i = sx[i] - a_ii * x[i]
            # Solve a_ii * x_i^2 + off_i * x_i - b_i = 0 (positive root)
            disc = max(off_i * off_i + 4.0 * a_ii * b[i], 1e-18)
            x_new_i = (-off_i + np.sqrt(disc)) / (2.0 * a_ii)
            x_new_i = max(float(x_new_i), 1e-10)
            sx += sigma[:, i] * (x_new_i - x[i])
            x[i] = x_new_i
        if np.linalg.norm(x - x_old) < tol:
            break
    return x / np.sum(x)


def black_litterman(
    cov: np.ndarray,
    market_weights: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    omega: np.ndarray | None = None,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> dict[str, np.ndarray]:
    """Black-Litterman model blending market equilibrium priors with AI model views (P, Q).

    Args:
        cov: Annualized covariance matrix (N, N).
        market_weights: Equilibrium market-cap weights (N,).
        P: Pick matrix of shape (K, N) mapping views to assets.
        Q: Expected return vector of the K views (K,).
        omega: Uncertainty covariance of views (K, K). Defaults to diag(tau * P Sigma P^T).
    Returns:
        dict with 'prior_returns', 'posterior_returns', 'posterior_cov', and 'weights'.
    """
    sigma = np.asarray(cov, dtype=float)
    w_mkt = np.asarray(market_weights, dtype=float)
    w_mkt = w_mkt / np.sum(w_mkt)
    P_arr = np.atleast_2d(np.asarray(P, dtype=float))
    Q_arr = np.asarray(Q, dtype=float).reshape(-1)

    pi = risk_aversion * (sigma @ w_mkt)
    tau_sigma = tau * sigma

    if omega is None:
        omega_arr = np.diag(np.maximum(np.diag(P_arr @ tau_sigma @ P_arr.T), 1e-8))
    else:
        omega_arr = np.atleast_2d(np.asarray(omega, dtype=float))

    inv_tau_sigma = np.linalg.pinv(tau_sigma)
    inv_omega = np.linalg.pinv(omega_arr)

    mid = np.linalg.pinv(inv_tau_sigma + P_arr.T @ inv_omega @ P_arr)
    post_mu = mid @ (inv_tau_sigma @ pi + P_arr.T @ inv_omega @ Q_arr)
    post_cov = sigma + mid
    post_cov = 0.5 * (post_cov + post_cov.T)

    weights = mean_variance_optimize(
        post_mu, post_cov, risk_aversion=risk_aversion, min_weight=min_weight, max_weight=max_weight
    )
    return {
        "prior_returns": pi,
        "posterior_returns": post_mu,
        "posterior_cov": post_cov,
        "weights": weights,
    }


def _single_linkage_order(dist: np.ndarray) -> list[int]:
    """Compute hierarchical single-linkage leaf ordering (quasi-diagonalization) in pure NumPy."""
    n = dist.shape[0]
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    active = set(range(n))
    dmat = dist.copy()
    np.fill_diagonal(dmat, np.inf)
    next_id = n

    while len(active) > 1:
        active_list = sorted(active)
        best_pair = (active_list[0], active_list[1])
        best_val = np.inf
        for idx_a in range(len(active_list)):
            a = active_list[idx_a]
            for idx_b in range(idx_a + 1, len(active_list)):
                b = active_list[idx_b]
                # Single linkage distance between clusters a and b
                sub = dist[np.ix_(clusters[a], clusters[b])]
                val = float(np.min(sub))
                if val < best_val:
                    best_val = val
                    best_pair = (a, b)
        a, b = best_pair
        clusters[next_id] = clusters[a] + clusters[b]
        active.remove(a)
        active.remove(b)
        active.add(next_id)
        next_id += 1

    root = next(iter(active))
    return clusters[root]


def hierarchical_risk_parity(cov: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (HRP) — Lopez de Prado (2016) in pure NumPy.

    Steps:
        1. Convert covariance -> correlation -> distance matrix d_ij = sqrt(0.5 * (1 - rho_ij)).
        2. Hierarchical clustering & quasi-diagonalization leaf ordering.
        3. Recursive bisection allocating inverse-variance weights across cluster splits.
    """
    sigma = np.asarray(cov, dtype=float)
    n = sigma.shape[0]
    if n == 1:
        return np.array([1.0])

    vols = np.sqrt(np.maximum(np.diag(sigma), 1e-12))
    corr = sigma / np.outer(vols, vols)
    corr = np.clip(corr, -1.0, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))

    order = _single_linkage_order(dist)
    weights = np.ones(n, dtype=float)

    def _cluster_var(indices: list[int]) -> float:
        sub = sigma[np.ix_(indices, indices)]
        ivp = inverse_volatility(sub)
        return float(max(ivp @ sub @ ivp, 1e-14))

    clusters = [order]
    while clusters:
        next_clusters: list[list[int]] = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left, right = cl[:mid], cl[mid:]
            v_l = _cluster_var(left)
            v_r = _cluster_var(right)
            alpha = 1.0 - v_l / (v_l + v_r)
            weights[left] *= alpha
            weights[right] *= (1.0 - alpha)
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    return weights / np.sum(weights)


def estimate_market_impact(
    order_notional: float,
    adv_notional: float,
    daily_volatility: float,
    impact_coeff: float = 0.15,
    half_spread_bps: float = 2.0,
) -> dict[str, float]:
    """Square-root market impact model (Almgren-Chriss style) for execution TCA.

    Estimated cost (bps) = half_spread_bps + impact_coeff * daily_vol * sqrt(Q / ADV) * 10000.
    """
    participation = max(order_notional, 0.0) / max(adv_notional, 1.0)
    impact_bps = impact_coeff * daily_volatility * np.sqrt(participation) * 10_000.0
    total_bps = half_spread_bps + impact_bps
    return {
        "participation_rate": float(participation),
        "spread_cost_bps": float(half_spread_bps),
        "impact_cost_bps": float(impact_bps),
        "total_cost_bps": float(total_bps),
        "expected_cost_notional": float(order_notional * total_bps / 10_000.0),
    }


def twap_schedule(total_shares: float, n_slices: int) -> np.ndarray:
    """Time-Weighted Average Price (TWAP) equal-slice execution schedule."""
    if n_slices <= 0:
        raise ValueError("n_slices must be positive")
    return np.full(n_slices, float(total_shares) / n_slices, dtype=float)


def vwap_schedule(total_shares: float, volume_profile: np.ndarray | None = None, n_slices: int = 10) -> np.ndarray:
    """Volume-Weighted Average Price (VWAP) execution schedule (U-shaped intraday profile default)."""
    if volume_profile is None:
        # Classic intraday U-shaped liquidity curve (higher volume at open & close)
        x = np.linspace(-1.0, 1.0, n_slices)
        prof = 1.0 + 1.8 * (x**2)
    else:
        prof = np.maximum(np.asarray(volume_profile, dtype=float), 0.0)
    if np.sum(prof) <= 0:
        return twap_schedule(total_shares, len(prof))
    return float(total_shares) * prof / np.sum(prof)
