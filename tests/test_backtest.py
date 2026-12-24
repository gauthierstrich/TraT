"""Tests for post-migration, long-only, non-HFT backtest invariants."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from trat.backtest.engine import run_post_migration_backtest
from trat.config import BacktestConfig


def test_backtest_blocks_pre_migration_entry() -> None:
    t0 = datetime(2026, 8, 10, 1, 0, tzinfo=timezone.utc)
    df = pl.DataFrame(
        {
            "mint": ["MINT_BAD"],
            "grad_block_time": [t0],
            "decision_block_time": [t0 - timedelta(seconds=60)],
            "entry_fill_block_time": [t0 - timedelta(seconds=10)],  # ILLEGAL pre-migration!
            "entry_price": [1e-5],
            "exit_price": [1.5e-5],
            "entry_window_sol_vol": [10.0],
            "exit_window_sol_vol": [10.0],
            "exit_has_live_swap": [True],
        }
    )
    cfg = BacktestConfig(min_expected_net_return=0.0, max_rug_prob=0.9)
    with pytest.raises(RuntimeError, match="Post-migration violation"):
        run_post_migration_backtest(
            decisions_df=df,
            pred_return=np.array([0.2]),
            pred_rug_prob=np.array([0.1]),
            anomaly_score=np.array([0.0]),
            cfg=cfg,
            horizon_minutes=30,
        )


def test_backtest_respects_non_hft_rate_limit_and_cost_monotonicity() -> None:
    t0 = datetime(2026, 8, 10, 1, 0, tzinfo=timezone.utc)
    rows = []
    for i in range(12):
        gt = t0 + timedelta(minutes=i)
        dt = gt + timedelta(minutes=5)
        rows.append(
            {
                "mint": f"MINT_{i}",
                "grad_block_time": gt,
                "decision_block_time": dt,
                "entry_fill_block_time": dt + timedelta(seconds=20),
                "entry_price": 1e-5,
                "exit_price": 1.15e-5,
                "entry_window_sol_vol": 20.0,
                "exit_window_sol_vol": 20.0,
                "exit_has_live_swap": True,
            }
        )
    df = pl.DataFrame(rows)
    cfg = BacktestConfig(
        min_expected_net_return=0.0,
        max_rug_prob=0.9,
        max_concurrent_positions=10,
        max_trades_per_hour=4,
    )
    res_1x = run_post_migration_backtest(
        df, np.full(12, 0.1), np.full(12, 0.1), np.zeros(12), cfg, horizon_minutes=30, cost_multiplier=1.0
    )
    res_2x = run_post_migration_backtest(
        df, np.full(12, 0.1), np.full(12, 0.1), np.zeros(12), cfg, horizon_minutes=30, cost_multiplier=2.0
    )
    assert res_1x.metrics["num_trades"] <= 4
    assert res_2x.metrics["total_net_pnl_sol"] < res_1x.metrics["total_net_pnl_sol"]
