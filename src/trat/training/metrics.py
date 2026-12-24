"""Statistical predictive metrics: Pooled & Token-level Spearman IC, ROC-AUC, Brier, Quantile & Anomaly."""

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
    true_simple_ret_raw: np.ndarray,
    true_win: np.ndarray,
    true_rug: np.ndarray,
    pred_quantiles: np.ndarray | None = None,
    token_ids: np.ndarray | None = None,
    decision_bars: np.ndarray | None = None,
) -> dict[str, Any]:
    ic_rho, ic_pval = safe_spearman(pred_return, true_simple_ret_raw)
    anom_ret_rho, _ = safe_spearman(anomaly_score, true_simple_ret_raw)
    anom_abs_ret_rho, _ = safe_spearman(anomaly_score, np.abs(true_simple_ret_raw))
    anom_rug_rho, _ = safe_spearman(anomaly_score, true_rug)

    # Top-decile vs Bottom-decile mean realized net SIMPLE return (matches fixed-size SOL PnL!)
    if pred_return.size >= 20:
        q90 = np.quantile(pred_return, 0.90)
        q10 = np.quantile(pred_return, 0.10)
        top_mask = pred_return >= q90
        bot_mask = pred_return <= q10
        top_decile_ret = float(np.mean(true_simple_ret_raw[top_mask]))
        bot_decile_ret = float(np.mean(true_simple_ret_raw[bot_mask]))
        top_decile_rug = float(np.mean(true_rug[top_mask]))
    else:
        top_decile_ret = float(np.mean(true_simple_ret_raw))
        bot_decile_ret = float(np.mean(true_simple_ret_raw))
        top_decile_rug = float(np.mean(true_rug)) if true_rug.size > 0 else 0.0

    # Token-level mean IC (controls for intra-token autocorrelation across multi-bar decisions)
    tok_ic = 0.0
    if token_ids is not None and token_ids.size == pred_return.size and token_ids.size >= 3:
        uniq_t, inv = np.unique(token_ids, return_inverse=True)
        counts = np.bincount(inv).astype(np.float64)
        mean_p = np.bincount(inv, weights=pred_return.astype(np.float64)) / np.maximum(counts, 1.0)
        mean_y = np.bincount(inv, weights=true_simple_ret_raw.astype(np.float64)) / np.maximum(counts, 1.0)
        tok_ic, _ = safe_spearman(mean_p, mean_y)

    # First-bar-only IC (strictly independent 1-decision-per-token cross-section)
    first_bar_ic = 0.0
    if decision_bars is not None and decision_bars.size == pred_return.size and decision_bars.size >= 3:
        min_b = int(np.min(decision_bars))
        fb_mask = decision_bars == min_b
        if np.sum(fb_mask) >= 5:
            first_bar_ic, _ = safe_spearman(pred_return[fb_mask], true_simple_ret_raw[fb_mask])

    q10_hit = 0.0
    q90_hit = 0.0
    if pred_quantiles is not None and pred_quantiles.ndim == 2 and pred_quantiles.shape[1] == 3:
        q10_hit = float(np.mean(true_simple_ret_raw <= pred_quantiles[:, 0]))
        q90_hit = float(np.mean(true_simple_ret_raw <= pred_quantiles[:, 2]))

    return {
        "n_samples": int(pred_return.size),
        "spearman_ic": round(ic_rho, 5),
        "spearman_ic_pvalue": round(ic_pval, 6),
        "token_level_spearman_ic": round(tok_ic, 5),
        "first_bar_spearman_ic": round(first_bar_ic, 5),
        "top_decile_mean_net_simple_ret": round(top_decile_ret, 5),
        "bottom_decile_mean_net_simple_ret": round(bot_decile_ret, 5),
        "decile_spread": round(top_decile_ret - bot_decile_ret, 5),
        "top_decile_rug_rate": round(top_decile_rug, 5),
        "win_roc_auc": round(safe_roc_auc(true_win, pred_win_prob), 5),
        "win_brier": round(float(brier_score_loss(true_win, np.clip(pred_win_prob, 0.0, 1.0))), 5),
        "rug_roc_auc": round(safe_roc_auc(true_rug, pred_rug_prob), 5),
        "rug_brier": round(float(brier_score_loss(true_rug, np.clip(pred_rug_prob, 0.0, 1.0))), 5),
        "q10_empirical_coverage": round(q10_hit, 4),
        "q90_empirical_coverage": round(q90_hit, 4),
        "anomaly_mean": round(float(np.mean(anomaly_score)), 5),
        "anomaly_std": round(float(np.std(anomaly_score)), 5),
        "anomaly_vs_return_spearman": round(anom_ret_rho, 5),
        "anomaly_vs_abs_return_spearman": round(anom_abs_ret_rho, 5),
        "anomaly_vs_rug_spearman": round(anom_rug_rho, 5),
    }
