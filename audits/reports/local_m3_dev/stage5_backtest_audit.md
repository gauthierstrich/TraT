# Audit Report — stage5_backtest_audit: Post-Migration Execution Realism, Non-HFT & Cost Sensitivity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:43:50.824730+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 4, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `strict_post_migration_execution` | Executed 0 test trades: post_mig_violations=0, delay_violations=0, long_only=True. |
| **PASS** | YES | `non_hft_compliance` | Min holding=30.0m (>= 30m), max observed trades/hour=0 (<= 6). |
| **PASS** | YES | `cost_stress_monotonicity` | PnL(1.0x cost)=+0.00000 SOL, PnL(1.5x)=+0.00000 SOL, PnL(2.0x)=+0.00000 SOL. |
| **PASS** | YES | `random_signal_backtest_placebo` | 25 random-signal backtests mean net PnL = -0.25306 SOL (mean_ret=-0.2460 vs raw pool drift=-0.2043; Transformer test PnL = +0.00000 SOL). |

## Detailed Metrics

### `strict_post_migration_execution`
```json
{
  "num_trades": 0,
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
  "max_trades_per_hour_observed": 0,
  "max_trades_per_hour_limit": 6
}
```

### `cost_stress_monotonicity`
```json
{
  "cost_1.0x": {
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
    "max_observed_trades_per_hour": 0
  },
  "cost_1.5x": {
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
    "max_observed_trades_per_hour": 0
  },
  "cost_2.0x": {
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
    "max_observed_trades_per_hour": 0
  }
}
```

### `random_signal_backtest_placebo`
```json
{
  "random_signal_mean_pnl_sol": -0.253061,
  "random_signal_std_pnl_sol": 0.288234,
  "random_signal_mean_ret": -0.24597,
  "raw_pool_mean_gross_ret": -0.20431,
  "transformer_test_pnl_sol": 0.0,
  "calibrated_thresholds_from_val": {
    "min_expected_net_return": 0.02,
    "max_rug_prob": 0.25,
    "min_anomaly_zscore": -999.0,
    "max_pool_token_drain_ratio": 0.8,
    "anomaly_mean_train": 0.10605250298976898,
    "anomaly_std_train": 0.8706719279289246
  }
}
```

## Stage Metadata

```json
{
  "primary_test_metrics": {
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
    "max_observed_trades_per_hour": 0
  }
}
```
