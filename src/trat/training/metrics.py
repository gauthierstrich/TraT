"""Statistical predictive metrics: Spearman IC, Pearson IC, ROC-AUC, Brier, Anomaly Separation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score


def safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0
    res = spearmanr(x, y)
    rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return rho, pval


def safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def compute_prediction_metrics(
    pred_return: np.ndarray,
    pred_win_prob: np.ndarray,
    pred_rug_prob: np.ndarray,
    anomaly_score: np.ndarray,
    true_return_raw: np.ndarray,
    true_win: np.ndarray,
    true_rug: np.ndarray,
) -> dict[str, Any]:
    ic_rho, ic_pval = safe_spearman(pred_return, true_return_raw)
    anom_ret_rho, _ = safe_spearman(anomaly_score, true_return_raw)
    anom_abs_ret_rho, _ = safe_spearman(anomaly_score, np.abs(true_return_raw))
    anom_rug_rho, _ = safe_spearman(anomaly_score, true_rug)

    # Top-decile vs Bottom-decile mean realized net log return
    if pred_return.size >= 20:
        q90 = np.quantile(pred_return, 0.90)
        q10 = np.quantile(pred_return, 0.10)
        top_decile_ret = float(np.mean(true_return_raw[pred_return >= q90]))
        bot_decile_ret = float(np.mean(true_return_raw[pred_return <= q10]))
    else:
        top_decile_ret = float(np.mean(true_return_raw))
        bot_decile_ret = float(np.mean(true_return_raw))

    return {
        "n_samples": int(pred_return.size),
        "spearman_ic": round(ic_rho, 5),
        "spearman_ic_pvalue": round(ic_pval, 6),
        "top_decile_mean_net_log_ret": round(top_decile_ret, 5),
        "bottom_decile_mean_net_log_ret": round(bot_decile_ret, 5),
        "decile_spread": round(top_decile_ret - bot_decile_ret, 5),
        "win_roc_auc": round(safe_roc_auc(true_win, pred_win_prob), 5),
        "win_brier": round(float(brier_score_loss(true_win, np.clip(pred_win_prob, 0.0, 1.0))), 5),
        "rug_roc_auc": round(safe_roc_auc(true_rug, pred_rug_prob), 5),
        "rug_brier": round(float(brier_score_loss(true_rug, np.clip(pred_rug_prob, 0.0, 1.0))), 5),
        "anomaly_mean": round(float(np.mean(anomaly_score)), 5),
        "anomaly_std": round(float(np.std(anomaly_score)), 5),
        "anomaly_vs_return_spearman": round(anom_ret_rho, 5),
        "anomaly_vs_abs_return_spearman": round(anom_abs_ret_rho, 5),
        "anomaly_vs_rug_spearman": round(anom_rug_rho, 5),
    }
