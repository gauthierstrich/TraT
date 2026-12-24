#!/usr/bin/env python3
"""Evaluate Post-Migration Non-HFT Backtest and enforce Audit Gate 5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from trat.audit.stage5_backtest import run_stage5_backtest_audit
from trat.backtest.engine import calibrate_policy_on_validation, run_post_migration_backtest
from trat.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-migration non-HFT Backtest + Audit Gate 5")
    parser.add_argument("--config", type=str, default="configs/local_m3_dev.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pdir = Path(cfg.data.processed_dir)
    cdir = Path(cfg.training.checkpoint_dir)

    decisions = pl.read_parquet(pdir / "decisions.parquet")
    val_df = decisions.filter(pl.col("split") == "val")
    test_df = decisions.filter(pl.col("split") == "test")

    val_preds = np.load(cdir / "predictions_val.npz")
    test_preds = np.load(cdir / "predictions_test.npz")

    train_anom_mean = (
        float(val_preds["train_anomaly_mean"]) if "train_anomaly_mean" in val_preds else None
    )
    train_anom_std = (
        float(val_preds["train_anomaly_std"]) if "train_anomaly_std" in val_preds else None
    )

    horizon_min = int((cfg.data.horizon_bars * cfg.data.bar_seconds) // 60)

    cal_params, val_bt = calibrate_policy_on_validation(
        val_decisions_df=val_df,
        val_pred_return=val_preds["pred_return"],
        val_pred_rug_prob=val_preds["pred_rug_prob"],
        val_anomaly_score=val_preds["anomaly_score"],
        cfg=cfg.backtest,
        horizon_minutes=horizon_min,
        train_anomaly_mean=train_anom_mean,
        train_anomaly_std=train_anom_std,
        seed=cfg.seed,
    )
    print("[Validation Policy Calibration]", json.dumps(cal_params, indent=2))
    print("[Validation Backtest Metrics]", json.dumps(val_bt.metrics, indent=2))

    test_bt = run_post_migration_backtest(
        decisions_df=test_df,
        pred_return=test_preds["pred_return"],
        pred_rug_prob=test_preds["pred_rug_prob"],
        anomaly_score=test_preds["anomaly_score"],
        cfg=cfg.backtest,
        horizon_minutes=horizon_min,
        cost_multiplier=1.0,
        min_expected_net_return=cal_params["min_expected_net_return"],
        max_rug_prob=cal_params["max_rug_prob"],
        min_anomaly_zscore=cal_params["min_anomaly_zscore"],
        max_pool_token_drain_ratio=cal_params["max_pool_token_drain_ratio"],
        anomaly_mean_train=cal_params["anomaly_mean_train"],
        anomaly_std_train=cal_params["anomaly_std_train"],
        seed=cfg.seed,
    )
    print("[TEST Backtest Metrics (Frozen Policy)]", json.dumps(test_bt.metrics, indent=2))

    test_bt.trades_df.write_parquet(cdir / "test_backtest_trades.parquet")
    (cdir / "backtest_summary.json").write_text(
        json.dumps(
            {
                "calibrated_params_from_val": cal_params,
                "val_backtest_metrics": val_bt.metrics,
                "test_backtest_metrics": test_bt.metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    r5 = run_stage5_backtest_audit(
        test_decisions_df=test_df,
        test_pred_return=test_preds["pred_return"],
        test_pred_rug_prob=test_preds["pred_rug_prob"],
        test_anomaly_score=test_preds["anomaly_score"],
        primary_test_result=test_bt,
        calibrated_params=cal_params,
        cfg=cfg,
    )
    print(f"[Gate 5] PASS | {r5.summary_counts}")


if __name__ == "__main__":
    main()
