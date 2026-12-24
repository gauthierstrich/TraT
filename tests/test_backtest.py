"""Tests for post-migration, long-only, non-HFT backtest invariants & corrected Sortino/Sharpe."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl
import pytest

from trat.backtest.engine import run_post_migration_backtest
from trat.backtest.metrics import compute_backtest_metrics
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


def test_backtest_respects_non_hft_rate_limit_drain_guard_and_cost_monotonicity() -> None:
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
                "entry_has_live_swap": True,
                "exit_has_live_swap": True,
                "est_pool_sol_reserve": 85.0,
                "pool_token_drain_ratio": 0.95 if i == 0 else 0.15,  # MINT_0 is cornered rug-farm!
            }
        )
    df = pl.DataFrame(rows)
    cfg = BacktestConfig(
        min_expected_net_return=0.0,
        max_rug_prob=0.9,
        max_pool_token_drain_ratio=0.80,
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
    assert "MINT_0" not in res_1x.trades_df["mint"].to_list()
    assert res_2x.metrics["total_net_pnl_sol"] < res_1x.metrics["total_net_pnl_sol"]


def test_sortino_uses_downside_semi_deviation_not_std_of_rugs() -> None:
    # Regression test: 11 wins of +15% and 4 identical rugs of -100.3% previously yielded Sortino = -838!
    rets = np.array([0.15] * 11 + [-1.0033, -1.0036, -1.0037, -1.0040], dtype=np.float64)
    pnls = rets * 0.5
    m = compute_backtest_metrics(rets, pnls, trade_size_sol=0.5)
    # True downside semi-deviation is sqrt(4/15 * 1.0036^2) ~= 0.518 -> Sortino ~= -0.157 / 0.518 ~= -0.30
    assert -1.0 < m["per_trade_sortino"] < 0.0
    assert abs(m["per_trade_sharpe"]) < 1.0
