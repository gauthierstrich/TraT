# Audit Report — stage5_backtest_audit: Post-Migration Execution Realism, Non-HFT & Cost Sensitivity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T14:58:38.334923+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 4, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `strict_post_migration_execution` | Executed 15 test trades: post_mig_violations=0, delay_violations=0, long_only=True. |
| **PASS** | YES | `non_hft_compliance` | Min holding=30.0m (>= 30m), max observed trades/hour=6 (<= 6). |
| **PASS** | YES | `cost_stress_monotonicity` | PnL(1.0x cost)=-0.95859 SOL, PnL(1.5x)=-1.03740 SOL, PnL(2.0x)=-1.11536 SOL. |
| **PASS** | YES | `random_signal_backtest_placebo` | 20 random-signal backtests mean net PnL = -2.54523 SOL (vs Transformer test net PnL = -0.95859 SOL). |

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
    "win_rate": 0.46667,
    "mean_net_return": -0.127812,
    "median_net_return": -0.0042,
    "total_net_pnl_sol": -0.958591,
    "return_on_trade_size_sum": -0.127812,
    "profit_factor": 0.3822,
    "per_trade_sharpe": -1.063,
    "per_trade_sortino": -0.9704,
    "max_drawdown_sol": -1.093569,
    "top1_trade_pnl_share": 0.2551,
    "top5_trade_pnl_share": 0.9078,
    "bootstrap_p_gt_zero": 0.86,
    "max_observed_trades_per_hour": 6
  },
  "cost_1.5x": {
    "num_trades": 15,
    "win_rate": 0.46667,
    "mean_net_return": -0.13832,
    "median_net_return": -0.013498,
    "total_net_pnl_sol": -1.037399,
    "return_on_trade_size_sum": -0.13832,
    "profit_factor": 0.3477,
    "per_trade_sharpe": -1.1601,
    "per_trade_sortino": -1.063,
    "max_drawdown_sol": -1.118767,
    "top1_trade_pnl_share": 0.264,
    "top5_trade_pnl_share": 0.9206,
    "bootstrap_p_gt_zero": 0.884,
    "max_observed_trades_per_hour": 6
  },
  "cost_2.0x": {
    "num_trades": 15,
    "win_rate": 0.46667,
    "mean_net_return": -0.148715,
    "median_net_return": -0.022743,
    "total_net_pnl_sol": -1.115364,
    "return_on_trade_size_sum": -0.148715,
    "profit_factor": 0.3151,
    "per_trade_sharpe": -1.2578,
    "per_trade_sortino": -1.1565,
    "max_drawdown_sol": -1.150649,
    "top1_trade_pnl_share": 0.2743,
    "top5_trade_pnl_share": 0.9353,
    "bootstrap_p_gt_zero": 0.916,
    "max_observed_trades_per_hour": 6
  }
}
```

### `random_signal_backtest_placebo`
```json
{
  "random_signal_mean_pnl_sol": -2.545225,
  "random_signal_std_pnl_sol": 0.822916,
  "transformer_test_pnl_sol": -0.958591,
  "calibrated_thresholds_from_val": {
    "min_expected_net_return": 0.015,
    "max_rug_prob": 0.35,
    "min_anomaly_zscore": -999.0,
    "anomaly_mean_val": -0.35211649537086487,
    "anomaly_std_val": 0.7811864614486694
  }
}
```

## Stage Metadata

```json
{
  "primary_test_metrics": {
    "num_trades": 15,
    "win_rate": 0.46667,
    "mean_net_return": -0.127812,
    "median_net_return": -0.0042,
    "total_net_pnl_sol": -0.958591,
    "return_on_trade_size_sum": -0.127812,
    "profit_factor": 0.3822,
    "per_trade_sharpe": -1.063,
    "per_trade_sortino": -0.9704,
    "max_drawdown_sol": -1.093569,
    "top1_trade_pnl_share": 0.2551,
    "top5_trade_pnl_share": 0.9078,
    "bootstrap_p_gt_zero": 0.86,
    "max_observed_trades_per_hour": 6
  }
}
```
