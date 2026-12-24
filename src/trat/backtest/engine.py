"""Event-driven, Long-Only, Post-Migration, Non-HFT Execution Simulator with AMM Reserve Impact."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl

from trat.backtest.metrics import compute_backtest_metrics
from trat.config import BacktestConfig


@dataclass
class BacktestResult:
    trades_df: pl.DataFrame
    metrics: dict[str, Any]
    cost_multiplier: float
    thresholds_used: dict[str, float]
    max_observed_trades_per_hour: int


def _compute_leg_cost_bps(
    trade_size_sol: float,
    window_sol_vol: float,
    base_fee_bps: float,
    base_slippage_bps: float,
    impact_coeff_bps: float,
    cost_multiplier: float,
    has_live_swap: bool = True,
    est_pool_sol_reserve: float | None = None,
) -> float:
    """Realistic AMM LP fee + slippage + constant-product reserve/volume impact (bps)."""
    eff_vol = max(window_sol_vol, 0.05)
    vol_impact_bps = min(impact_coeff_bps * (trade_size_sol / eff_vol), 1500.0)
    if est_pool_sol_reserve is not None:
        safe_res = max(float(est_pool_sol_reserve), 0.5)
        amm_impact_bps = min(10_000.0 * trade_size_sol / (safe_res + trade_size_sol), 1500.0)
        # Use AMM reserve impact when live liquidity exists, conservatively bounded by volume impact
        impact_bps = max(amm_impact_bps, vol_impact_bps) if has_live_swap else max(amm_impact_bps, 250.0)
    else:
        impact_bps = vol_impact_bps
    illiquidity_penalty = 0.0 if has_live_swap else 400.0
    return (base_fee_bps + base_slippage_bps + impact_bps + illiquidity_penalty) * cost_multiplier


def run_post_migration_backtest(
    decisions_df: pl.DataFrame,
    pred_return: np.ndarray,
    pred_rug_prob: np.ndarray,
    anomaly_score: np.ndarray,
    cfg: BacktestConfig,
    horizon_minutes: int,
    cost_multiplier: float = 1.0,
    min_expected_net_return: float | None = None,
    max_rug_prob: float | None = None,
    min_anomaly_zscore: float | None = None,
    max_pool_token_drain_ratio: float | None = None,
    anomaly_mean_train: float = 0.0,
    anomaly_std_train: float = 1.0,
    seed: int = 42,
) -> BacktestResult:
    """Simulate realistic Long-Only Post-Migration spot execution strictly chronologically."""
    if not cfg.post_migration_only or not cfg.long_only:
        raise ValueError("Backtester enforces post_migration_only=True and long_only=True.")

    thr_ret = cfg.min_expected_net_return if min_expected_net_return is None else min_expected_net_return
    thr_rug = cfg.max_rug_prob if max_rug_prob is None else max_rug_prob
    thr_anom = cfg.min_anomaly_zscore if min_anomaly_zscore is None else min_anomaly_zscore
    thr_drain = (
        cfg.max_pool_token_drain_ratio
        if max_pool_token_drain_ratio is None
        else max_pool_token_drain_ratio
    )

    anom_z = (anomaly_score - anomaly_mean_train) / max(anomaly_std_train, 1e-6)

    has_entry_live_col = "entry_has_live_swap" in decisions_df.columns
    has_reserve_col = "est_pool_sol_reserve" in decisions_df.columns
    has_drain_col = "pool_token_drain_ratio" in decisions_df.columns

    df = decisions_df.with_columns(
        pl.Series("pred_return", pred_return.astype(np.float64)),
        pl.Series("pred_rug_prob", pred_rug_prob.astype(np.float64)),
        pl.Series("anomaly_score", anomaly_score.astype(np.float64)),
        pl.Series("anomaly_z", anom_z.astype(np.float64)),
    ).sort(["decision_block_time", "mint"])

    open_positions: dict[str, datetime] = {}  # mint -> exit_time
    recent_entry_times: deque[datetime] = deque()
    max_trades_1h = 0

    executed: list[dict[str, Any]] = []
    hold_delta = timedelta(minutes=horizon_minutes)

    for row in df.iter_rows(named=True):
        dec_t: datetime = row["decision_block_time"]
        entry_t: datetime = row["entry_fill_block_time"]
        grad_t: datetime = row["grad_block_time"]
        mint: str = row["mint"]

        # Purge expired positions
        expired = [m for m, xt in open_positions.items() if xt <= dec_t]
        for m in expired:
            del open_positions[m]

        # Purge rolling 1-hour turnover window
        while recent_entry_times and (dec_t - recent_entry_times[0]) >= timedelta(hours=1):
            recent_entry_times.popleft()

        # Causal signal & anti-cornered-rug-farm entry rules
        if row["pred_return"] < thr_ret:
            continue
        if row["pred_rug_prob"] > thr_rug:
            continue
        if row["anomaly_z"] < thr_anom:
            continue
        if has_drain_col and float(row["pool_token_drain_ratio"]) > thr_drain:
            continue

        # Risk & non-HFT constraints
        if mint in open_positions:
            continue
        if len(open_positions) >= cfg.max_concurrent_positions:
            continue
        if len(recent_entry_times) >= cfg.max_trades_per_hour:
            continue

        # Hard post-migration guard
        if entry_t <= grad_t:
            raise RuntimeError(f"Post-migration violation detected for mint={mint}: {entry_t} <= {grad_t}")

        entry_live = bool(row["entry_has_live_swap"]) if has_entry_live_col else True
        pool_res = float(row["est_pool_sol_reserve"]) if has_reserve_col else None

        entry_cost_bps = _compute_leg_cost_bps(
            trade_size_sol=cfg.trade_size_sol,
            window_sol_vol=float(row["entry_window_sol_vol"]),
            base_fee_bps=cfg.base_fee_bps_per_leg,
            base_slippage_bps=cfg.base_slippage_bps_per_leg,
            impact_coeff_bps=cfg.impact_coeff_bps,
            cost_multiplier=cost_multiplier,
            has_live_swap=entry_live,
            est_pool_sol_reserve=pool_res,
        )
        exit_cost_bps = _compute_leg_cost_bps(
            trade_size_sol=cfg.trade_size_sol,
            window_sol_vol=float(row["exit_window_sol_vol"]),
            base_fee_bps=cfg.base_fee_bps_per_leg,
            base_slippage_bps=cfg.base_slippage_bps_per_leg,
            impact_coeff_bps=cfg.impact_coeff_bps,
            cost_multiplier=cost_multiplier,
            has_live_swap=bool(row["exit_has_live_swap"]),
            est_pool_sol_reserve=pool_res,
        )

        entry_eff_price = float(row["entry_price"]) * (1.0 + entry_cost_bps / 10_000.0)
        exit_eff_price = float(row["exit_price"]) * max(1.0 - exit_cost_bps / 10_000.0, 0.05)

        gross_simple = (float(row["exit_price"]) - float(row["entry_price"])) / max(float(row["entry_price"]), 1e-12)
        net_before_prio = (exit_eff_price - entry_eff_price) / max(entry_eff_price, 1e-12)
        prio_cost_sol = cfg.priority_fee_sol_roundtrip * cost_multiplier
        net_pnl_sol = cfg.trade_size_sol * net_before_prio - prio_cost_sol
        net_ret = net_pnl_sol / cfg.trade_size_sol

        exit_t = entry_t + hold_delta
        open_positions[mint] = exit_t
        recent_entry_times.append(dec_t)
        max_trades_1h = max(max_trades_1h, len(recent_entry_times))

        executed.append(
            {
                "mint": mint,
                "grad_block_time": grad_t,
                "decision_block_time": dec_t,
                "entry_fill_block_time": entry_t,
                "exit_block_time": exit_t,
                "holding_minutes": float(horizon_minutes),
                "pred_return": float(row["pred_return"]),
                "pred_rug_prob": float(row["pred_rug_prob"]),
                "anomaly_z": float(row["anomaly_z"]),
                "gross_return": gross_simple,
                "entry_cost_bps": entry_cost_bps,
                "exit_cost_bps": exit_cost_bps,
                "net_return": net_ret,
                "net_pnl_sol": net_pnl_sol,
                "entry_has_live_swap": entry_live,
                "exit_has_live_swap": bool(row["exit_has_live_swap"]),
            }
        )

    if executed:
        trades_df = pl.DataFrame(executed)
        net_rets = trades_df["net_return"].to_numpy()
        net_pnls = trades_df["net_pnl_sol"].to_numpy()
    else:
        trades_df = pl.DataFrame(
            schema={
                "mint": pl.String,
                "grad_block_time": pl.Datetime("us", "UTC"),
                "decision_block_time": pl.Datetime("us", "UTC"),
                "entry_fill_block_time": pl.Datetime("us", "UTC"),
                "exit_block_time": pl.Datetime("us", "UTC"),
                "holding_minutes": pl.Float64,
                "pred_return": pl.Float64,
                "pred_rug_prob": pl.Float64,
                "anomaly_z": pl.Float64,
                "gross_return": pl.Float64,
                "entry_cost_bps": pl.Float64,
                "exit_cost_bps": pl.Float64,
                "net_return": pl.Float64,
                "net_pnl_sol": pl.Float64,
                "entry_has_live_swap": pl.Boolean,
                "exit_has_live_swap": pl.Boolean,
            }
        )
        net_rets = np.empty(0, dtype=np.float64)
        net_pnls = np.empty(0, dtype=np.float64)

    metrics = compute_backtest_metrics(
        trade_net_returns=net_rets,
        trade_net_pnl_sol=net_pnls,
        trade_size_sol=cfg.trade_size_sol,
        seed=seed,
    )
    metrics["max_observed_trades_per_hour"] = max_trades_1h
    return BacktestResult(
        trades_df=trades_df,
        metrics=metrics,
        cost_multiplier=cost_multiplier,
        thresholds_used={
            "min_expected_net_return": thr_ret,
            "max_rug_prob": thr_rug,
            "min_anomaly_zscore": thr_anom,
            "max_pool_token_drain_ratio": thr_drain,
        },
        max_observed_trades_per_hour=max_trades_1h,
    )


def calibrate_policy_on_validation(
    val_decisions_df: pl.DataFrame,
    val_pred_return: np.ndarray,
    val_pred_rug_prob: np.ndarray,
    val_anomaly_score: np.ndarray,
    cfg: BacktestConfig,
    horizon_minutes: int,
    train_anomaly_mean: float | None = None,
    train_anomaly_std: float | None = None,
    seed: int = 42,
) -> tuple[dict[str, float], BacktestResult]:
    """Select entry thresholds EXCLUSIVELY on validation using TRAIN anomaly stats (never touching test!)."""
    anom_mean = float(np.mean(val_anomaly_score)) if train_anomaly_mean is None else float(train_anomaly_mean)
    anom_std = float(np.std(val_anomaly_score)) if train_anomaly_std is None else float(train_anomaly_std)

    # Long-only EV invariant: NEVER calibrate an entry threshold < 0.0 (never trade negative-EV predictions!)
    q_grid = sorted(
        set(
            [0.0, max(0.0, float(cfg.min_expected_net_return)), 0.05]
            + [max(0.0, float(np.quantile(val_pred_return, q))) for q in (0.75, 0.85, 0.90, 0.95)]
        )
    )
    rug_grid = sorted(set([cfg.max_rug_prob, 0.30, 0.45]))
    anom_grid = sorted(set([cfg.min_anomaly_zscore, -0.5, 0.0]))

    best_score = -1e9
    best_params = {
        "min_expected_net_return": float(cfg.min_expected_net_return),
        "max_rug_prob": float(cfg.max_rug_prob),
        "min_anomaly_zscore": float(cfg.min_anomaly_zscore),
        "max_pool_token_drain_ratio": float(cfg.max_pool_token_drain_ratio),
        "anomaly_mean_train": anom_mean,
        "anomaly_std_train": anom_std,
    }
    best_res: BacktestResult | None = None

    for r_thr in q_grid:
        for rug_thr in rug_grid:
            for a_thr in anom_grid:
                res = run_post_migration_backtest(
                    decisions_df=val_decisions_df,
                    pred_return=val_pred_return,
                    pred_rug_prob=val_pred_rug_prob,
                    anomaly_score=val_anomaly_score,
                    cfg=cfg,
                    horizon_minutes=horizon_minutes,
                    cost_multiplier=1.0,
                    min_expected_net_return=r_thr,
                    max_rug_prob=rug_thr,
                    min_anomaly_zscore=a_thr,
                    max_pool_token_drain_ratio=cfg.max_pool_token_drain_ratio,
                    anomaly_mean_train=anom_mean,
                    anomaly_std_train=anom_std,
                    seed=seed,
                )
                n_tr = res.metrics["num_trades"]
                if n_tr < 5:
                    continue
                score = res.metrics["per_trade_sortino"]
                if score > best_score:
                    best_score = score
                    best_res = res
                    best_params = {
                        "min_expected_net_return": float(r_thr),
                        "max_rug_prob": float(rug_thr),
                        "min_anomaly_zscore": float(a_thr),
                        "max_pool_token_drain_ratio": float(cfg.max_pool_token_drain_ratio),
                        "anomaly_mean_train": anom_mean,
                        "anomaly_std_train": anom_std,
                    }

    if best_res is None:
        fallback_r = max(0.0, float(cfg.min_expected_net_return))
        best_res = run_post_migration_backtest(
            decisions_df=val_decisions_df,
            pred_return=val_pred_return,
            pred_rug_prob=val_pred_rug_prob,
            anomaly_score=val_anomaly_score,
            cfg=cfg,
            horizon_minutes=horizon_minutes,
            cost_multiplier=1.0,
            min_expected_net_return=fallback_r,
            max_rug_prob=cfg.max_rug_prob,
            min_anomaly_zscore=cfg.min_anomaly_zscore,
            max_pool_token_drain_ratio=cfg.max_pool_token_drain_ratio,
            anomaly_mean_train=anom_mean,
            anomaly_std_train=anom_std,
            seed=seed,
        )
        best_params["min_expected_net_return"] = fallback_r
        best_params["max_rug_prob"] = float(cfg.max_rug_prob)

    return best_params, best_res
