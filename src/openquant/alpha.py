"""AI Alpha generation models (ML, Ensembles, RL), multi-alpha combination, and time-series CV."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd, mu, sd


class RidgeAlphaModel:
    """L2-regularized linear alpha model with automatic feature standardization."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgeAlphaModel:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xs, self.mean_, self.scale_ = _standardize_fit(X)
        y_mean = float(np.mean(y))
        yc = y - y_mean
        n_feat = Xs.shape[1]
        reg = self.alpha * np.eye(n_feat)
        self.coef_ = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ yc)
        self.intercept_ = y_mean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        return self.intercept_ + Xs @ self.coef_


class LassoAlphaModel:
    """L1-regularized sparse factor alpha model solved via coordinate descent."""

    def __init__(self, alpha: float = 0.01, max_iter: int = 500, tol: float = 1e-6) -> None:
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> LassoAlphaModel:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xs, self.mean_, self.scale_ = _standardize_fit(X)
        n_samples, n_feat = Xs.shape
        y_mean = float(np.mean(y))
        yc = y - y_mean

        w = np.zeros(n_feat, dtype=float)
        col_norm = np.sum(Xs**2, axis=0) / n_samples
        resid = yc.copy()

        for _ in range(self.max_iter):
            max_diff = 0.0
            for j in range(n_feat):
                if col_norm[j] < 1e-12:
                    continue
                old_wj = w[j]
                resid += Xs[:, j] * old_wj
                rho = float(np.dot(Xs[:, j], resid) / n_samples)
                if rho > self.alpha:
                    w[j] = (rho - self.alpha) / col_norm[j]
                elif rho < -self.alpha:
                    w[j] = (rho + self.alpha) / col_norm[j]
                else:
                    w[j] = 0.0
                resid -= Xs[:, j] * w[j]
                max_diff = max(max_diff, abs(w[j] - old_wj))
            if max_diff < self.tol:
                break

        self.coef_ = w
        self.intercept_ = y_mean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        return self.intercept_ + Xs @ self.coef_


class LogisticAlphaModel:
    """L2-regularized logistic classifier predicting directional probability P(y=1|X)."""

    def __init__(self, reg: float = 1.0, lr: float = 0.1, max_iter: int = 400) -> None:
        self.reg = float(reg)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        zc = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-zc))

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticAlphaModel:
        X = np.asarray(X, dtype=float)
        yb = (np.asarray(y, dtype=float) > 0).astype(float)
        Xs, self.mean_, self.scale_ = _standardize_fit(X)
        n_samples, n_feat = Xs.shape

        w = np.zeros(n_feat, dtype=float)
        b = 0.0
        for _ in range(self.max_iter):
            p = self._sigmoid(Xs @ w + b)
            err = p - yb
            grad_w = (Xs.T @ err) / n_samples + (self.reg / n_samples) * w
            grad_b = float(np.mean(err))
            w -= self.lr * grad_w
            b -= self.lr * grad_b
            if np.linalg.norm(grad_w) < 1e-6:
                break

        self.coef_ = w
        self.intercept_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.scale_
        return self._sigmoid(Xs @ self.coef_ + self.intercept_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return centered alpha score in [-1, 1] derived from probability: 2 * P(up) - 1."""
        return 2.0 * self.predict_proba(X) - 1.0


@dataclass
class _Stump:
    feature_idx: int
    threshold: float
    left_val: float
    right_val: float


class DecisionStumpBooster:
    """Gradient Boosted Decision Stumps (nonlinear tree ensemble in pure NumPy)."""

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.08,
        n_thresholds: int = 12,
        subsample: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.n_thresholds = int(n_thresholds)
        self.subsample = float(subsample)
        self.seed = int(seed)
        self.base_pred_: float = 0.0
        self.stumps_: list[_Stump] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionStumpBooster:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_feat = X.shape
        rng = np.random.default_rng(self.seed)

        self.base_pred_ = float(np.mean(y))
        preds = np.full(n_samples, self.base_pred_, dtype=float)
        self.stumps_ = []
        gains = np.zeros(n_feat, dtype=float)

        quantiles = np.linspace(0.1, 0.9, self.n_thresholds)
        sub_n = max(10, int(n_samples * self.subsample))

        for _ in range(self.n_estimators):
            resid = y - preds
            idx = rng.choice(n_samples, size=min(sub_n, n_samples), replace=False)
            X_sub = X[idx]
            r_sub = resid[idx]
            base_sse = float(np.sum((r_sub - np.mean(r_sub)) ** 2))

            best_sse = base_sse
            best_stump: _Stump | None = None

            for j in range(n_feat):
                col = X_sub[:, j]
                thrs = np.unique(np.quantile(col, quantiles))
                for thr in thrs:
                    left_mask = col <= thr
                    n_l = int(left_mask.sum())
                    n_r = len(col) - n_l
                    if n_l < 3 or n_r < 3:
                        continue
                    l_val = float(np.mean(r_sub[left_mask]))
                    r_val = float(np.mean(r_sub[~left_mask]))
                    sse = float(
                        np.sum((r_sub[left_mask] - l_val) ** 2)
                        + np.sum((r_sub[~left_mask] - r_val) ** 2)
                    )
                    if sse < best_sse:
                        best_sse = sse
                        best_stump = _Stump(j, float(thr), l_val, r_val)

            if best_stump is None:
                break
            self.stumps_.append(best_stump)
            gains[best_stump.feature_idx] += max(base_sse - best_sse, 0.0)
            step = np.where(
                X[:, best_stump.feature_idx] <= best_stump.threshold,
                best_stump.left_val,
                best_stump.right_val,
            )
            preds += self.learning_rate * step

        total_gain = float(np.sum(gains))
        self.feature_importances_ = gains / total_gain if total_gain > 0 else np.ones(n_feat) / n_feat
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.full(X.shape[0], self.base_pred_, dtype=float)
        for s in self.stumps_:
            preds += self.learning_rate * np.where(
                X[:, s.feature_idx] <= s.threshold, s.left_val, s.right_val
            )
        return preds


class RandomSubspaceEnsemble:
    """Bagged & feature-subsampled ensemble combining linear and nonlinear alpha models."""

    def __init__(self, n_models: int = 12, feature_fraction: float = 0.7, seed: int = 42) -> None:
        self.n_models = int(n_models)
        self.feature_fraction = float(feature_fraction)
        self.seed = int(seed)
        self.models_: list[tuple[np.ndarray, RidgeAlphaModel | DecisionStumpBooster]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomSubspaceEnsemble:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_feat = X.shape
        rng = np.random.default_rng(self.seed)
        k_feat = max(1, round(n_feat * self.feature_fraction))
        self.models_ = []

        for m in range(self.n_models):
            rows = rng.choice(n_samples, size=n_samples, replace=True)
            cols = np.sort(rng.choice(n_feat, size=k_feat, replace=False))
            if m % 2 == 0:
                model: RidgeAlphaModel | DecisionStumpBooster = RidgeAlphaModel(alpha=2.0)
            else:
                model = DecisionStumpBooster(n_estimators=25, learning_rate=0.08, seed=self.seed + m)
            model.fit(X[rows][:, cols], y[rows])
            self.models_.append((cols, model))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("Ensemble must be fitted before calling predict.")
        X = np.asarray(X, dtype=float)
        preds = [model.predict(X[:, cols]) for cols, model in self.models_]
        return np.mean(np.vstack(preds), axis=0)


class QLearningTradingAgent:
    """Tabular Q-Learning RL agent for single-asset tactical timing (actions: -1, 0, +1).

    Discretizes market state into (trend_regime, vol_regime, prev_position) and optimizes
    transaction-cost-adjusted risk-aware step rewards.
    """

    ACTIONS = (-1, 0, 1)

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 0.2,
        cost_bps: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.cost_rate = float(cost_bps) / 10_000.0
        self.seed = int(seed)
        # 3 trend states * 3 vol states * 3 previous positions = 27 states, 3 actions
        self.q_table_ = np.zeros((27, 3), dtype=float)
        self._trend_bins: tuple[float, float] = (-0.01, 0.01)
        self._vol_bins: tuple[float, float] = (0.008, 0.018)

    def _encode_state(self, trend_val: float, vol_val: float, pos_idx: int) -> int:
        t_bin = 0 if trend_val < self._trend_bins[0] else (2 if trend_val > self._trend_bins[1] else 1)
        v_bin = 0 if vol_val < self._vol_bins[0] else (2 if vol_val > self._vol_bins[1] else 1)
        return (t_bin * 3 + v_bin) * 3 + pos_idx

    @staticmethod
    def _compute_state_series(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.asarray(prices, dtype=float)
        ret = np.concatenate([[0.0], p[1:] / p[:-1] - 1.0])
        trend = np.zeros_like(p)
        vol = np.full_like(p, 0.01)
        for t in range(20, len(p)):
            trend[t] = p[t] / p[t - 20] - 1.0
            vol[t] = float(np.std(ret[t - 19 : t + 1], ddof=1))
        return ret, trend, vol

    def fit(self, prices: np.ndarray, episodes: int = 30) -> QLearningTradingAgent:
        ret, trend, vol = self._compute_state_series(prices)
        if len(prices) < 40:
            raise ValueError("Need at least 40 bars to train QLearningTradingAgent.")
        self._trend_bins = (float(np.quantile(trend[20:], 0.33)), float(np.quantile(trend[20:], 0.67)))
        self._vol_bins = (float(np.quantile(vol[20:], 0.33)), float(np.quantile(vol[20:], 0.67)))

        rng = np.random.default_rng(self.seed)
        self.q_table_ = np.zeros((27, 3), dtype=float)

        for ep in range(episodes):
            eps = self.epsilon * (1.0 - 0.8 * ep / max(episodes, 1))
            pos_idx = 1  # start flat (action 0)
            for t in range(20, len(prices) - 1):
                s = self._encode_state(trend[t], vol[t], pos_idx)
                if rng.random() < eps:
                    a_idx = int(rng.integers(0, 3))
                else:
                    a_idx = int(np.argmax(self.q_table_[s]))

                new_pos = self.ACTIONS[a_idx]
                old_pos = self.ACTIONS[pos_idx]
                turnover = abs(new_pos - old_pos)
                # Step reward: next-bar PnL minus transaction cost and mild variance penalty
                pnl = new_pos * ret[t + 1] - turnover * self.cost_rate
                reward = pnl - 0.5 * (pnl**2)

                s_next = self._encode_state(trend[t + 1], vol[t + 1], a_idx)
                td_target = reward + self.gamma * float(np.max(self.q_table_[s_next]))
                self.q_table_[s, a_idx] += self.alpha * (td_target - self.q_table_[s, a_idx])
                pos_idx = a_idx
        return self

    def predict_positions(self, prices: np.ndarray) -> np.ndarray:
        """Generate greedy trading positions in {-1, 0, +1} for each bar."""
        _, trend, vol = self._compute_state_series(prices)
        positions = np.zeros(len(prices), dtype=float)
        pos_idx = 1
        for t in range(20, len(prices)):
            s = self._encode_state(trend[t], vol[t], pos_idx)
            a_idx = int(np.argmax(self.q_table_[s]))
            positions[t] = float(self.ACTIONS[a_idx])
            pos_idx = a_idx
        return positions


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx**2) * np.sum(ry**2)))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


def information_coefficient(
    predictions: np.ndarray, forward_returns: np.ndarray
) -> dict[str, float]:
    """Compute cross-sectional Pearson IC, Spearman Rank IC, and ICIR across time (T, N)."""
    pred = np.asarray(predictions, dtype=float)
    ret = np.asarray(forward_returns, dtype=float)
    if pred.ndim == 1:
        pred = pred[:, None]
        ret = ret[:, None]

    ics: list[float] = []
    rank_ics: list[float] = []
    for t in range(pred.shape[0]):
        valid = (~np.isnan(pred[t])) & (~np.isnan(ret[t]))
        if int(valid.sum()) < 3:
            continue
        p = pred[t, valid]
        r = ret[t, valid]
        if np.std(p) < 1e-12 or np.std(r) < 1e-12:
            continue
        ics.append(float(np.corrcoef(p, r)[0, 1]))
        rank_ics.append(_spearman_corr(p, r))

    if not ics:
        return {"mean_ic": 0.0, "std_ic": 0.0, "icir": 0.0, "mean_rank_ic": 0.0, "rank_icir": 0.0}

    ic_arr = np.asarray(ics)
    ric_arr = np.asarray(rank_ics)
    std_ic = float(np.std(ic_arr, ddof=1)) if len(ic_arr) > 1 else 0.0
    std_ric = float(np.std(ric_arr, ddof=1)) if len(ric_arr) > 1 else 0.0
    return {
        "mean_ic": float(np.mean(ic_arr)),
        "std_ic": std_ic,
        "icir": float(np.mean(ic_arr) / std_ic) if std_ic > 1e-12 else 0.0,
        "mean_rank_ic": float(np.mean(ric_arr)),
        "rank_icir": float(np.mean(ric_arr) / std_ric) if std_ric > 1e-12 else 0.0,
    }


def combine_alphas(
    signals: Sequence[np.ndarray],
    method: str = "equal",
    ic_scores: Sequence[float] | None = None,
) -> np.ndarray:
    """Combine multiple alpha signal matrices of shape (T, N) into a composite alpha.

    Methods:
        - 'equal': equal-weighted standardized blend
        - 'ic_weighted': weights proportional to positive IC scores
        - 'orthogonal': Gram-Schmidt orthogonalization across signals before blending
    """
    mats = [np.asarray(s, dtype=float) for s in signals]
    if not mats:
        raise ValueError("signals must be non-empty")

    # Cross-sectionally standardize each signal first (guarding all-NaN warmup rows)
    normed = []
    for m in mats:
        out = np.zeros_like(m, dtype=float)
        for t in range(m.shape[0]):
            row = m[t]
            valid = ~np.isnan(row)
            if int(valid.sum()) >= 2:
                vals = row[valid]
                sd = float(np.std(vals))
                out[t, valid] = (vals - float(np.mean(vals))) / (sd + 1e-8)
        normed.append(out)

    if method == "equal":
        w = np.ones(len(normed)) / len(normed)
        return sum(wi * mi for wi, mi in zip(w, normed))
    elif method == "ic_weighted":
        if ic_scores is None or len(ic_scores) != len(normed):
            raise ValueError("ic_scores must match number of signals for 'ic_weighted'")
        raw_w = np.maximum(np.asarray(ic_scores, dtype=float), 0.0)
        w = raw_w / np.sum(raw_w) if np.sum(raw_w) > 1e-12 else np.ones(len(normed)) / len(normed)
        return sum(wi * mi for wi, mi in zip(w, normed))
    elif method == "orthogonal":
        ortho: list[np.ndarray] = []
        for m in normed:
            v = m.copy()
            for prev in ortho:
                denom = float(np.sum(prev * prev))
                if denom > 1e-12:
                    v = v - (float(np.sum(v * prev)) / denom) * prev
            nrm = float(np.sqrt(np.mean(v * v)))
            if nrm > 1e-12:
                v = v / nrm
            ortho.append(v)
        return sum(ortho) / len(ortho)
    else:
        raise ValueError(f"Unknown combination method: {method}")


def signal_to_weights(
    signal: np.ndarray,
    mode: str = "long_only",
    top_k: int | None = None,
    gross_exposure: float = 1.0,
) -> np.ndarray:
    """Map cross-sectional alpha scores (N,) to portfolio weights (N,).

    Modes:
        - 'long_only': positive-tilted weights summing to `gross_exposure`
        - 'long_short': dollar-neutral weights with sum(|w|) == `gross_exposure`
        - 'top_k': equal weight among top-k highest-scoring assets
    """
    s = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0)
    n = len(s)
    if n == 0:
        return np.array([], dtype=float)

    if mode == "top_k":
        k = min(top_k or max(1, n // 3), n)
        idx = np.argsort(s)[-k:]
        w = np.zeros(n, dtype=float)
        w[idx] = gross_exposure / k
        return w
    elif mode == "long_only":
        shifted = s - np.min(s)
        if np.sum(shifted) < 1e-12:
            return np.full(n, gross_exposure / n)
        return gross_exposure * shifted / np.sum(shifted)
    elif mode == "long_short":
        centered = s - np.mean(s)
        denom = float(np.sum(np.abs(centered)))
        if denom < 1e-12:
            return np.zeros(n, dtype=float)
        return gross_exposure * centered / denom
    else:
        raise ValueError(f"Unknown signal_to_weights mode: {mode}")


def purged_kfold_splits(
    n_samples: int, n_splits: int = 5, purge: int = 5, embargo: int = 5
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Purged & Embargoed K-Fold CV preventing time-series label leakage around test folds."""
    indices = np.arange(n_samples)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=int)
    fold_sizes[: n_samples % n_splits] += 1
    current = 0
    for fold_size in fold_sizes:
        test_start, test_end = current, current + fold_size
        test_idx = indices[test_start:test_end]
        train_mask = np.ones(n_samples, dtype=bool)
        purge_start = max(0, test_start - purge)
        embargo_end = min(n_samples, test_end + embargo)
        train_mask[purge_start:embargo_end] = False
        yield indices[train_mask], test_idx
        current = test_end


def walk_forward_splits(
    n_samples: int,
    train_size: int = 252,
    test_size: int = 63,
    step_size: int | None = None,
    expanding: bool = False,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Rolling or expanding Walk-Forward time-series validation splits."""
    step = step_size or test_size
    start = train_size
    while start + test_size <= n_samples:
        tr_start = 0 if expanding else start - train_size
        yield np.arange(tr_start, start), np.arange(start, start + test_size)
        start += step
