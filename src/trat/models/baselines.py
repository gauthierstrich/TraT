"""Non-Transformer scientific baselines: Ridge Linear, Nonlinear HistGBDT, and Causal Momentum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from trat.data.dataset import PostMigrationDecisionDataset
from trat.data.features import BAR_FEATURE_NAMES


@dataclass
class BaselinePredictions:
    name: str
    val_pred_return: np.ndarray
    test_pred_return: np.ndarray
    val_pred_rug_prob: np.ndarray
    test_pred_rug_prob: np.ndarray


def _extract_tabular_summary(ds: PostMigrationDecisionDataset) -> np.ndarray:
    """Strictly causal tabular vector at decision_bar: [static, last_bar, mean_past, std_past]."""
    n = len(ds)
    s_dim = ds.static.shape[1]
    b_dim = ds.bars.shape[2]
    X = np.zeros((n, s_dim + 3 * b_dim), dtype=np.float32)
    for i in range(n):
        tok_i = int(ds.token_idx[i])
        dec_b = int(ds.decision_bar[i])
        past = ds.bars[tok_i, : dec_b + 1]
        X[i, :s_dim] = ds.static[tok_i]
        X[i, s_dim : s_dim + b_dim] = past[-1]
        X[i, s_dim + b_dim : s_dim + 2 * b_dim] = np.mean(past, axis=0)
        X[i, s_dim + 2 * b_dim :] = np.std(past, axis=0)
    return X


def fit_and_predict_baselines(
    train_ds: PostMigrationDecisionDataset,
    val_ds: PostMigrationDecisionDataset,
    test_ds: PostMigrationDecisionDataset,
    seed: int = 42,
) -> dict[str, BaselinePredictions]:
    """Fit linear, nonlinear GBDT, and momentum baselines strictly on TRAIN and evaluate on VAL & TEST."""
    X_tr = _extract_tabular_summary(train_ds)
    X_va = _extract_tabular_summary(val_ds)
    X_te = _extract_tabular_summary(test_ds)

    y_ret_tr = train_ds.target_return
    y_rug_tr = (train_ds.is_rug > 0.5).astype(np.int32)
    has_two_rug_classes = np.unique(y_rug_tr).size > 1

    # 1. Ridge + Logistic linear baseline
    ridge = Ridge(alpha=25.0)
    ridge.fit(X_tr, y_ret_tr)
    if has_two_rug_classes:
        logit_rug = LogisticRegression(max_iter=2000)
        logit_rug.fit(X_tr, y_rug_tr)
        va_rug_lin = logit_rug.predict_proba(X_va)[:, 1]
        te_rug_lin = logit_rug.predict_proba(X_te)[:, 1]
    else:
        base_r = float(np.mean(y_rug_tr))
        va_rug_lin = np.full(len(val_ds), base_r, dtype=np.float32)
        te_rug_lin = np.full(len(test_ds), base_r, dtype=np.float32)

    ridge_preds = BaselinePredictions(
        name="ridge_linear",
        val_pred_return=ridge.predict(X_va).astype(np.float32),
        test_pred_return=ridge.predict(X_te).astype(np.float32),
        val_pred_rug_prob=va_rug_lin.astype(np.float32),
        test_pred_rug_prob=te_rug_lin.astype(np.float32),
    )

    # 2. Nonlinear Gradient Boosted Trees baseline (LightGBM-equivalent via HistGradientBoosting)
    gbdt_reg = HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=25,
        l2_regularization=5.0,
        random_state=seed,
    )
    gbdt_reg.fit(X_tr, y_ret_tr)
    if has_two_rug_classes:
        gbdt_clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=5.0,
            random_state=seed,
        )
        gbdt_clf.fit(X_tr, y_rug_tr)
        va_rug_gbdt = gbdt_clf.predict_proba(X_va)[:, 1]
        te_rug_gbdt = gbdt_clf.predict_proba(X_te)[:, 1]
    else:
        base_r = float(np.mean(y_rug_tr))
        va_rug_gbdt = np.full(len(val_ds), base_r, dtype=np.float32)
        te_rug_gbdt = np.full(len(test_ds), base_r, dtype=np.float32)

    gbdt_preds = BaselinePredictions(
        name="hist_gbdt",
        val_pred_return=gbdt_reg.predict(X_va).astype(np.float32),
        test_pred_return=gbdt_reg.predict(X_te).astype(np.float32),
        val_pred_rug_prob=va_rug_gbdt.astype(np.float32),
        test_pred_rug_prob=te_rug_gbdt.astype(np.float32),
    )

    # 3. Pure causal post-migration momentum baseline
    s_dim = train_ds.static.shape[1]
    idx_p = BAR_FEATURE_NAMES.index("log_price_vs_grad")
    idx_ofi = BAR_FEATURE_NAMES.index("cum_ofi")
    va_mom = 0.5 * X_va[:, s_dim + idx_p] + 0.5 * X_va[:, s_dim + idx_ofi]
    te_mom = 0.5 * X_te[:, s_dim + idx_p] + 0.5 * X_te[:, s_dim + idx_ofi]
    mom_preds = BaselinePredictions(
        name="causal_momentum",
        val_pred_return=va_mom.astype(np.float32),
        test_pred_return=te_mom.astype(np.float32),
        val_pred_rug_prob=np.full(len(val_ds), 0.2, dtype=np.float32),
        test_pred_rug_prob=np.full(len(test_ds), 0.2, dtype=np.float32),
    )

    return {
        "ridge_linear": ridge_preds,
        "hist_gbdt": gbdt_preds,
        "causal_momentum": mom_preds,
    }
