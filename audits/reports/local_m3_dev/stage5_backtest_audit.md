# Audit Report — stage5_backtest_audit: Post-Migration Execution Realism, Non-HFT & Cost Sensitivity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:07:24.462807+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 4, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `strict_post_migration_execution` | Executed 15 test trades: post_mig_violations=0, delay_violations=0, long_only=True. |
| **PASS** | YES | `non_hft_compliance` | Min holding=30.0m (>= 30m), max observed trades/hour=6 (<= 6). |
| **PASS** | YES | `cost_stress_monotonicity` | PnL(1.0x cost)=-0.42479 SOL, PnL(1.5x)=-0.49288 SOL, PnL(2.0x)=-0.56057 SOL. |
| **PASS** | YES | `random_signal_backtest_placebo` | 20 random-signal backtests mean net PnL = -2.58600 SOL (vs Transformer test net PnL = -0.42479 SOL). |

## Detailed Metrics

### `strict_post_migration_execution`
```json
{
  "num_trades": 15,
  "post_mig_violations": 0,
  "delay_violations": 0,
  "long_only": true
}
```

### `non_hft_compliance`
```json
{
  "min_holding_minutes_observed": 30.0,
  "min_holding_minutes_required": 30,
  "max_trades_per_hour_observed": 6,
  "max_trades_per_hour_limit": 6
}
```

### `cost_stress_monotonicity`
```json
{
  "cost_1.0x": {
    "num_trades": 15,
    "win_rate": 0.73333,
    "mean_net_return": -0.056639,
    "median_net_return": 0.134662,
    "total_net_pnl_sol": -0.424794,
    "return_on_trade_size_sum": -0.056639,
    "profit_factor": 0.7884,
    "per_trade_sharpe": -0.323,
    "per_trade_sortino": -838.2904,
    "max_drawdown_sol": -1.003832,
    "top1_trade_pnl_share": 0.454,
    "top5_trade_pnl_share": 0.8069,
    "bootstrap_p_gt_zero": 0.61,
    "max_observed_trades_per_hour": 6
  },
  "cost_1.5x": {
    "num_trades": 15,
    "win_rate": 0.66667,
    "mean_net_return": -0.065718,
    "median_net_return": 0.124819,
    "total_net_pnl_sol": -0.492883,
    "return_on_trade_size_sum": -0.065718,
    "profit_factor": 0.7554,
    "per_trade_sharpe": -0.3774,
    "per_trade_sortino": -0.5701,
    "max_drawdown_sol": -1.00585,
    "top1_trade_pnl_share": 0.4661,
    "top5_trade_pnl_share": 0.8188,
    "bootstrap_p_gt_zero": 0.63,
    "max_observed_trades_per_hour": 6
  },
  "cost_2.0x": {
    "num_trades": 15,
    "win_rate": 0.66667,
    "mean_net_return": -0.074743,
    "median_net_return": 0.115029,
    "total_net_pnl_sol": -0.560574,
    "return_on_trade_size_sum": -0.074743,
    "profit_factor": 0.723,
    "per_trade_sharpe": -0.4322,
    "per_trade_sortino": -0.653,
    "max_drawdown_sol": -1.007867,
    "top1_trade_pnl_share": 0.4788,
    "top5_trade_pnl_share": 0.8311,
    "bootstrap_p_gt_zero": 0.658,
    "max_observed_trades_per_hour": 6
  }
}
```

### `random_signal_backtest_placebo`
```json
{
  "random_signal_mean_pnl_sol": -2.585999,
  "random_signal_std_pnl_sol": 0.98056,
  "transformer_test_pnl_sol": -0.424794,
  "calibrated_thresholds_from_val": {
    "min_expected_net_return": 0.015,
    "max_rug_prob": 0.35,
    "min_anomaly_zscore": -999.0,
    "anomaly_mean_val": -0.04774115979671478,
    "anomaly_std_val": 0.781899631023407
  }
}
```

## Stage Metadata

```json
{
  "primary_test_metrics": {
    "num_trades": 15,
    "win_rate": 0.73333,
    "mean_net_return": -0.056639,
    "median_net_return": 0.134662,
    "total_net_pnl_sol": -0.424794,
    "return_on_trade_size_sum": -0.056639,
    "profit_factor": 0.7884,
    "per_trade_sharpe": -0.323,
    "per_trade_sortino": -838.2904,
    "max_drawdown_sol": -1.003832,
    "top1_trade_pnl_share": 0.454,
    "top5_trade_pnl_share": 0.8069,
    "bootstrap_p_gt_zero": 0.61,
    "max_observed_trades_per_hour": 6
  }
}
```
