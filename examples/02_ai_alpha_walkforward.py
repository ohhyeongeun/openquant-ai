"""Example 2: Walk-Forward AI Alpha Pipeline with Purged Validation, Multi-Alpha & XAI."""

import numpy as np

from openquant import (
    DecisionStumpBooster,
    RidgeAlphaModel,
    WalkForwardValidator,
    build_feature_matrix,
    combine_alphas,
    fixed_horizon_labels,
    generate_synthetic_market,
    information_coefficient,
    linear_shap_values,
    permutation_feature_importance,
)


def main() -> None:
    market = generate_synthetic_market(n_days=756, seed=7)
    features, feat_names = build_feature_matrix(market)
    fwd_ret = fixed_horizon_labels(market.close, horizon=5, mode="return")

    # Walk-Forward Out-of-Sample Alpha 1: Regularized Linear (Ridge)
    wf_ridge = WalkForwardValidator(
        model_factory=lambda: RidgeAlphaModel(alpha=15.0),
        train_window=200,
        test_window=60,
        purge=5,
    )
    preds_ridge, folds_r = wf_ridge.run(features, fwd_ret)

    # Walk-Forward Out-of-Sample Alpha 2: Nonlinear Boosted Trees
    wf_gbdt = WalkForwardValidator(
        model_factory=lambda: DecisionStumpBooster(n_estimators=30, learning_rate=0.06, seed=7),
        train_window=200,
        test_window=60,
        purge=5,
    )
    preds_gbdt, _ = wf_gbdt.run(features, fwd_ret)

    ic_ridge = information_coefficient(preds_ridge, fwd_ret)
    ic_gbdt = information_coefficient(preds_gbdt, fwd_ret)

    # Orthogonalized Multi-Alpha Combination
    combo = combine_alphas([preds_ridge, preds_gbdt], method="orthogonal")
    ic_combo = information_coefficient(combo, fwd_ret)

    print(f"Walk-Forward Folds: {len(folds_r)}")
    print(f"Ridge OOS IC:  {ic_ridge['mean_ic']:+.4f} (Rank IC: {ic_ridge['mean_rank_ic']:+.4f}, ICIR: {ic_ridge['icir']:+.3f})")
    print(f"GBDT  OOS IC:  {ic_gbdt['mean_ic']:+.4f} (Rank IC: {ic_gbdt['mean_rank_ic']:+.4f}, ICIR: {ic_gbdt['icir']:+.3f})")
    print(f"Combo OOS IC:  {ic_combo['mean_ic']:+.4f} (Rank IC: {ic_combo['mean_rank_ic']:+.4f}, ICIR: {ic_combo['icir']:+.3f})")

    # XAI Explainability on latest sample
    X_all = features.reshape(-1, features.shape[2])
    y_all = fwd_ret.reshape(-1)
    valid = (~np.isnan(y_all)) & (~np.any(np.isnan(X_all), axis=1))
    model = RidgeAlphaModel(alpha=15.0).fit(X_all[valid], y_all[valid])

    perm_imp = permutation_feature_importance(model, X_all[valid], y_all[valid], feature_names=feat_names)
    shap_vals = linear_shap_values(model, X_all[valid][-5:])

    print("\nTop 5 Features (Permutation Importance):")
    for k, v in list(perm_imp.items())[:5]:
        print(f"  {k:<22s}: {v:.8f}")
    print(f"\nSHAP attributions computed for latest 5 samples: shape={shap_vals.shape}")


if __name__ == "__main__":
    main()
