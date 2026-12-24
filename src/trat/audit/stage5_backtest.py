"""Audit Gate 5: Post-Migration, Long-Only, Non-HFT Execution & Cost Stress Audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from trat.audit.core import AuditReport
from trat.backtest.engine import BacktestResult, run_post_migration_backtest
from trat.config import ExperimentConfig


def run_stage5_backtest_audit(
    test_decisions_df: pl.DataFrame,
    test_pred_return: np.ndarray,
    test_pred_rug_prob: np.ndarray,
    test_anomaly_score: np.ndarray,
    primary_test_result: BacktestResult,
    calibrated_params: dict[str, float],
    cfg: ExperimentConfig,
) -> AuditReport:
    """Audit post-migration exclusivity, non-HFT bounds, cost sensitivity, and random-signal placebo."""
    report = AuditReport(
        stage="stage5_backtest_audit",
        title="Post-Migration Execution Realism, Non-HFT & Cost Sensitivity Audit",
        experiment_name=cfg.experiment_name,
    )

    trades = primary_test_result.trades_df
    horizon_min = int((cfg.data.horizon_bars * cfg.data.bar_seconds) // 60)

    anom_mean = calibrated_params.get("anomaly_mean_train", calibrated_params.get("anomaly_mean_val", 0.0))
    anom_std = calibrated_params.get("anomaly_std_train", calibrated_params.get("anomaly_std_val", 1.0))
    max_drain = calibrated_params.get("max_pool_token_drain_ratio", cfg.backtest.max_pool_token_drain_ratio)

    # 1. Strict Post-Migration & Delay Compliance across every executed trade
    if trades.height > 0:
        viol_post_mig = int(
            trades.filter(pl.col("entry_fill_block_time") <= pl.col("grad_block_time")).height
        )
        viol_delay = int(
            trades.filter(
                (pl.col("entry_fill_block_time") - pl.col("decision_block_time")).dt.total_seconds()
                < cfg.data.execution_delay_seconds - 1e-6
            ).height
        )
        min_hold = float(trades["holding_minutes"].min())
    else:
        viol_post_mig = 0
        viol_delay = 0
        min_hold = float(horizon_min)

    report.add_check(
        name="strict_post_migration_execution",
        passed=(
            viol_post_mig == 0
            and viol_delay == 0
            and cfg.backtest.long_only
            and cfg.backtest.post_migration_only
        ),
        message=(
            f"Executed {trades.height} test trades: post_mig_violations={viol_post_mig}, "
            f"delay_violations={viol_delay}, long_only={cfg.backtest.long_only}."
        ),
        metrics={
            "num_trades": trades.height,
            "post_mig_violations": viol_post_mig,
            "delay_violations": viol_delay,
            "long_only": cfg.backtest.long_only,
        },
        critical=True,
    )

    # 2. Strict Non-HFT Turnover & Holding Period Compliance
    max_tph = primary_test_result.max_observed_trades_per_hour
    non_hft_ok = (min_hold >= cfg.backtest.min_holding_minutes) and (
        max_tph <= cfg.backtest.max_trades_per_hour
    )
    report.add_check(
        name="non_hft_compliance",
        passed=non_hft_ok,
        message=(
            f"Min holding={min_hold:.1f}m (>= {cfg.backtest.min_holding_minutes}m), "
            f"max observed trades/hour={max_tph} (<= {cfg.backtest.max_trades_per_hour})."
        ),
        metrics={
            "min_holding_minutes_observed": min_hold,
            "min_holding_minutes_required": cfg.backtest.min_holding_minutes,
            "max_trades_per_hour_observed": max_tph,
            "max_trades_per_hour_limit": cfg.backtest.max_trades_per_hour,
        },
        critical=True,
    )

    # 3. Cost & Slippage Stress Matrix (1.0x, 1.5x, 2.0x)
    stress_results: dict[str, Any] = {}
    for mult in (1.0, 1.5, 2.0):
        res = run_post_migration_backtest(
            decisions_df=test_decisions_df,
            pred_return=test_pred_return,
            pred_rug_prob=test_pred_rug_prob,
            anomaly_score=test_anomaly_score,
            cfg=cfg.backtest,
            horizon_minutes=horizon_min,
            cost_multiplier=mult,
            min_expected_net_return=calibrated_params["min_expected_net_return"],
            max_rug_prob=calibrated_params["max_rug_prob"],
            min_anomaly_zscore=calibrated_params["min_anomaly_zscore"],
            max_pool_token_drain_ratio=max_drain,
            anomaly_mean_train=anom_mean,
            anomaly_std_train=anom_std,
            seed=cfg.seed,
        )
        stress_results[f"cost_{mult:.1f}x"] = res.metrics

    pnl_1x = stress_results["cost_1.0x"]["total_net_pnl_sol"]
    pnl_2x = stress_results["cost_2.0x"]["total_net_pnl_sol"]
    cost_monotonic = pnl_2x <= pnl_1x + 1e-9
    report.add_check(
        name="cost_stress_monotonicity",
        passed=cost_monotonic,
        message=(
            f"PnL(1.0x cost)={pnl_1x:+.5f} SOL, PnL(1.5x)={stress_results['cost_1.5x']['total_net_pnl_sol']:+.5f} SOL, "
            f"PnL(2.0x)={pnl_2x:+.5f} SOL."
        ),
        metrics=stress_results,
        critical=True,
    )

    # 4. Tightened Random-Signal Backtester Anti-Cheat Sanity Check
    rng = np.random.default_rng(cfg.seed + 999)
    rand_pnls = []
    rand_means = []
    for _ in range(25):
        r_sig = rng.permutation(test_pred_return)
        r_rug = rng.permutation(test_pred_rug_prob)
        r_res = run_post_migration_backtest(
            decisions_df=test_decisions_df,
            pred_return=r_sig,
            pred_rug_prob=r_rug,
            anomaly_score=test_anomaly_score,
            cfg=cfg.backtest,
            horizon_minutes=horizon_min,
            cost_multiplier=1.0,
            min_expected_net_return=calibrated_params["min_expected_net_return"],
            max_rug_prob=calibrated_params["max_rug_prob"],
            min_anomaly_zscore=-999.0,
            max_pool_token_drain_ratio=max_drain,
            anomaly_mean_train=anom_mean,
            anomaly_std_train=anom_std,
            seed=cfg.seed,
        )
        rand_pnls.append(r_res.metrics["total_net_pnl_sol"])
        if r_res.metrics["num_trades"] > 0:
            rand_means.append(r_res.metrics["mean_net_return"])

    mean_rand_pnl = float(np.mean(rand_pnls))
    mean_rand_ret = float(np.mean(rand_means)) if rand_means else 0.0
    # Compare against unconditional test pool gross mean return (random net return must not beat raw market drift + 15%)
    raw_pool_mean = float(test_decisions_df["gross_simple_ret"].mean()) if test_decisions_df.height > 0 else 0.0
    placebo_sane = mean_rand_ret <= max(raw_pool_mean + 0.15, 0.10)
    report.add_check(
        name="random_signal_backtest_placebo",
        passed=placebo_sane,
        message=(
            f"25 random-signal backtests mean net PnL = {mean_rand_pnl:+.5f} SOL "
            f"(mean_ret={mean_rand_ret:+.4f} vs raw pool drift={raw_pool_mean:+.4f}; "
            f"Transformer test PnL = {pnl_1x:+.5f} SOL)."
        ),
        metrics={
            "random_signal_mean_pnl_sol": round(mean_rand_pnl, 6),
            "random_signal_std_pnl_sol": round(float(np.std(rand_pnls)), 6),
            "random_signal_mean_ret": round(mean_rand_ret, 5),
            "raw_pool_mean_gross_ret": round(raw_pool_mean, 5),
            "transformer_test_pnl_sol": pnl_1x,
            "calibrated_thresholds_from_val": calibrated_params,
        },
        critical=True,
    )

    report.metadata["primary_test_metrics"] = primary_test_result.metrics
    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report
