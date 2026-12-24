"""Backtest performance metrics: corrected Sortino/Sharpe, outlier concentration & bootstrap p-value."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_backtest_metrics(
    trade_net_returns: np.ndarray,
    trade_net_pnl_sol: np.ndarray,
    trade_size_sol: float,
    seed: int = 42,
    n_bootstrap: int = 500,
) -> dict[str, Any]:
    n = int(trade_net_returns.size)
    if n == 0:
        return {
            "num_trades": 0,
            "win_rate": 0.0,
            "mean_net_return": 0.0,
            "median_net_return": 0.0,
            "total_net_pnl_sol": 0.0,
            "return_on_trade_size_sum": 0.0,
            "profit_factor": 0.0,
            "per_trade_sharpe": 0.0,
            "per_trade_sortino": 0.0,
            "mean_return_t_stat": 0.0,
            "max_drawdown_sol": 0.0,
            "top1_trade_pnl_share": 0.0,
            "top5_trade_pnl_share": 0.0,
            "bootstrap_p_gt_zero": 1.0,
        }

    mean_ret = float(np.mean(trade_net_returns))
    med_ret = float(np.median(trade_net_returns))
    std_ret = float(np.std(trade_net_returns, ddof=1)) if n > 1 else 0.0

    # True downside semi-deviation around MAR = 0.0 (never std around mean of negative trades!)
    downside_sq = np.minimum(trade_net_returns, 0.0) ** 2
    down_semi_dev = float(np.sqrt(np.mean(downside_sq)))

    # Scale-invariant per-trade Sharpe & Sortino (separate from sample-size-dependent t-stat!)
    per_trade_sharpe = (mean_ret / std_ret) if std_ret > 1e-12 else 0.0
    per_trade_sortino = (mean_ret / down_semi_dev) if down_semi_dev > 1e-12 else (99.0 if mean_ret > 0 else 0.0)
    t_stat = (mean_ret / std_ret * np.sqrt(n)) if std_ret > 1e-12 else 0.0

    gains = float(np.sum(trade_net_pnl_sol[trade_net_pnl_sol > 0.0]))
    losses = float(-np.sum(trade_net_pnl_sol[trade_net_pnl_sol < 0.0]))
    profit_factor = gains / losses if losses > 1e-12 else (99.0 if gains > 0 else 0.0)

    equity = np.cumsum(trade_net_pnl_sol)
    running_max = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    drawdowns = equity - running_max
    max_dd_sol = float(np.min(drawdowns)) if drawdowns.size > 0 else 0.0

    sorted_pnl = np.sort(trade_net_pnl_sol)[::-1]
    pos_sum = max(gains, 1e-12)
    top1_share = float(max(sorted_pnl[0], 0.0) / pos_sum)
    top5_share = float(np.sum(np.maximum(sorted_pnl[:5], 0.0)) / pos_sum)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        sample = rng.choice(trade_net_returns, size=n, replace=True)
        boot_means[i] = float(np.mean(sample))
    p_val_gt_zero = float(np.mean(boot_means <= 0.0))

    return {
        "num_trades": n,
        "win_rate": round(float(np.mean(trade_net_returns > 0.0)), 5),
        "mean_net_return": round(mean_ret, 6),
        "median_net_return": round(med_ret, 6),
        "total_net_pnl_sol": round(float(np.sum(trade_net_pnl_sol)), 6),
        "return_on_trade_size_sum": round(float(np.sum(trade_net_pnl_sol) / (n * trade_size_sol)), 6),
        "profit_factor": round(profit_factor, 4),
        "per_trade_sharpe": round(float(per_trade_sharpe), 4),
        "per_trade_sortino": round(float(per_trade_sortino), 4),
        "mean_return_t_stat": round(float(t_stat), 4),
        "max_drawdown_sol": round(max_dd_sol, 6),
        "top1_trade_pnl_share": round(top1_share, 4),
        "top5_trade_pnl_share": round(top5_share, 4),
        "bootstrap_p_gt_zero": round(p_val_gt_zero, 5),
    }
