"""Tests for openquant.alpha and openquant.backtest."""

import numpy as np

from openquant import (
    STRATEGY_REGISTRY,
    BacktestConfig,
    Backtester,
    DecisionStumpBooster,
    LassoAlphaModel,
    LogisticAlphaModel,
    QLearningTradingAgent,
    RandomSubspaceEnsemble,
    RidgeAlphaModel,
    WalkForwardValidator,
    bootstrap_sharpe_pvalue,
    brinson_attribution,
    build_feature_matrix,
    combine_alphas,
    deflated_sharpe_ratio,
    fixed_horizon_labels,
    generate_markdown_report,
    generate_synthetic_market,
    information_coefficient,
    linear_shap_values,
    permutation_feature_importance,
    purged_kfold_splits,
    signal_to_weights,
    simple_returns,
)


def test_alpha_models_fit_and_predict() -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 5))
    true_w = np.array([0.8, -0.5, 0.0, 0.3, 0.0])
    y = X @ true_w + rng.normal(0, 0.2, size=200)

    for model in [
        RidgeAlphaModel(alpha=1.0),
        LassoAlphaModel(alpha=0.05),
        LogisticAlphaModel(reg=1.0),
        DecisionStumpBooster(n_estimators=25, learning_rate=0.1, seed=42),
        RandomSubspaceEnsemble(n_models=6, seed=42),
    ]:
        model.fit(X[:150], y[:150])
        preds = model.predict(X[150:])
        assert preds.shape == (50,)
        assert np.corrcoef(preds, y[150:])[0, 1] > 0.5


def test_q_learning_agent_and_multi_alpha() -> None:
    m = generate_synthetic_market(n_days=240, seed=5)
    agent = QLearningTradingAgent(seed=5).fit(m.close[:160, 0], episodes=15)
    pos = agent.predict_positions(m.close[140:, 0])
    assert set(np.unique(pos)).issubset({-1.0, 0.0, 1.0})

    rng = np.random.default_rng(1)
    s1 = rng.standard_normal((50, 8))
    s2 = rng.standard_normal((50, 8))
    fwd = 0.2 * s1 + 0.1 * s2 + rng.normal(0, 0.5, size=(50, 8))

    ic1 = information_coefficient(s1, fwd)
    assert ic1["mean_ic"] > 0.1

    c_eq = combine_alphas([s1, s2], method="equal")
    c_ic = combine_alphas([s1, s2], method="ic_weighted", ic_scores=[0.15, 0.05])
    c_or = combine_alphas([s1, s2], method="orthogonal")
    assert c_eq.shape == s1.shape == c_ic.shape == c_or.shape

    w_lo = signal_to_weights(s1[0], mode="long_only")
    assert np.isclose(np.sum(w_lo), 1.0) and np.all(w_lo >= 0.0)
    w_ls = signal_to_weights(s1[0], mode="long_short")
    assert np.isclose(np.sum(w_ls), 0.0, atol=1e-8) and np.isclose(np.sum(np.abs(w_ls)), 1.0)
    w_tk = signal_to_weights(s1[0], mode="top_k", top_k=3)
    assert np.isclose(np.sum(w_tk), 1.0) and int(np.sum(w_tk > 0)) == 3


def test_purged_kfold_has_no_leakage() -> None:
    for tr, te in purged_kfold_splits(100, n_splits=5, purge=4, embargo=3):
        assert len(set(tr).intersection(set(te))) == 0
        t_min, t_max = int(te.min()), int(te.max())
        assert not np.any((tr >= t_min - 4) & (tr <= t_max + 3))


def test_walk_forward_backtest_significance_attribution_xai() -> None:
    m = generate_synthetic_market(n_days=320, seed=42)
    feats, names = build_feature_matrix(m)
    fwd = fixed_horizon_labels(m.close, horizon=5, mode="return")

    wf = WalkForwardValidator(lambda: RidgeAlphaModel(alpha=10.0), train_window=120, test_window=40, purge=5)
    oos_preds, folds = wf.run(feats, fwd)
    assert len(folds) >= 3
    assert oos_preds.shape == m.close.shape

    bm_rets = np.mean(simple_returns(m.close), axis=1)
    bt = Backtester(BacktestConfig(rebalance_every=10, max_drawdown_stop=0.15))

    for strat_name in ("equal_weight", "momentum", "risk_parity", "hrp", "ai_alpha_mvo", "regime_adaptive"):
        res = bt.run(m, STRATEGY_REGISTRY[strat_name](), warmup=90, benchmark_returns=bm_rets)
        assert len(res.equity_curve) == len(res.returns) + 1
        assert "sharpe_ratio" in res.metrics
        assert "information_ratio" in res.metrics

    md = generate_markdown_report("Test Tearsheet", res)
    assert "# Test Tearsheet" in md and "Sharpe Ratio" in md

    sig = bootstrap_sharpe_pvalue(res.returns, n_bootstrap=300)
    assert 0.0 <= sig["p_value"] <= 1.0
    dsr = deflated_sharpe_ratio(res.returns, n_trials=5)
    assert 0.0 <= dsr <= 1.0

    # Brinson attribution identity: allocation + selection + interaction == active_return
    attr = brinson_attribution(
        np.array([0.5, 0.3, 0.2]),
        np.array([0.4, 0.4, 0.2]),
        np.array([0.12, 0.06, 0.04]),
        np.array([0.10, 0.05, 0.04]),
    )
    total_decomp = attr["allocation_effect"] + attr["selection_effect"] + attr["interaction_effect"]
    assert np.isclose(total_decomp, attr["active_return"], atol=1e-10)

    # XAI permutation importance & exact linear SHAP additivity
    X = feats[100:250].reshape(-1, len(names))
    y = fwd[100:250].reshape(-1)
    valid = (~np.isnan(y)) & (~np.any(np.isnan(X), axis=1))
    lin = RidgeAlphaModel(alpha=5.0).fit(X[valid], y[valid])
    pimp = permutation_feature_importance(lin, X[valid], y[valid], feature_names=names, n_repeats=5)
    assert len(pimp) == len(names)
    sv = linear_shap_values(lin, X[valid][:10], background=X[valid])
    # Exact SHAP efficiency: sum(shap_i) == f(x) - E[f(bg)]
    expected_diff = lin.predict(X[valid][:10]) - np.mean(lin.predict(X[valid]))
    np.testing.assert_allclose(np.sum(sv, axis=1), expected_diff, atol=1e-8)
