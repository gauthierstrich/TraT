# Audit Report — stage2_causal_alignment: Causal Feature Invariance, Tensor Fidelity & Label Alignment Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:42:58.100292+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 6, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `zero_nan_inf_values` | Total non-finite values across tensors and labels: 0. |
| **PASS** | YES | `post_migration_and_delay_firewall` | Firewall violations across 5,691 decisions: post_mig=0, exec_delay=0, holding=0, causal_liq=0. |
| **PASS** | YES | `future_perturbation_invariance_proof` | Tested 44 (token, bar) cutoffs across 20 real tokens: max \|X_orig - X_future_corrupted\| = 0.00e+00. |
| **PASS** | YES | `tensor_fidelity_and_zero_saturation` | Max active-bar continuous saturation (\|z\|>=8): 0.00% (limit <= 5.0%); pre_creator_sell_ratio nonzero rate=37.33%. |
| **PASS** | YES | `price_sanity_no_indexer_glitches` | 30m gross simple return bounds: p99=+2.8727, max=+53.0619 (hard threshold < 500x). |
| **PASS** | no | `anti_survivorship_distribution_sanity` | Decisions=5,691 \| live_entry=77.84% \| live_exit=52.52% \| rug_rate=41.94% \| median_gross_ret=-0.2506. |

## Detailed Metrics

### `zero_nan_inf_values`
```json
{
  "static_raw": 0,
  "bars_raw": 0,
  "static_scaled": 0,
  "bars_scaled": 0,
  "decisions.entry_price": 0,
  "decisions.exit_price": 0,
  "decisions.gross_simple_ret": 0,
  "decisions.gross_log_ret": 0,
  "decisions.mae": 0,
  "decisions.is_rug": 0
}
```

### `post_migration_and_delay_firewall`
```json
{
  "total_decisions": 5691,
  "viol_post_mig": 0,
  "viol_exec_delay": 0,
  "viol_holding_horizon": 0,
  "viol_causal_liquidity_filter": 0
}
```

### `future_perturbation_invariance_proof`
```json
{
  "tokens_tested": 20,
  "cutoffs_tested": 44,
  "max_abs_diff": 0.0
}
```

### `tensor_fidelity_and_zero_saturation`
```json
{
  "max_active_bar_saturation": 0.0,
  "pre_creator_sell_nonzero_rate": 0.37333,
  "per_feature_saturation": {
    "log_ret_1m": 0.0,
    "log_price_vs_grad": 0.0,
    "log_hl_range": 0.0,
    "log_vwap_vs_close": 0.0,
    "log_buy_vol_sol": 0.0,
    "log_sell_vol_sol": 0.0,
    "log_total_vol_sol": 0.0,
    "log_swap_count": 0.0,
    "log_unique_traders": 0.0,
    "avg_trade_size_log": 0.0,
    "log_organic_vol_sol": 0.0,
    "buy_sell_size_log_ratio": 0.0,
    "intra_bar_realized_vol": 0.0,
    "same_slot_snipe_vol_log": 0.0,
    "log_est_pool_sol_reserve": 0.0,
    "vol_to_pool_sol_ratio": 0.0,
    "log_sec_since_last_swap": 0.0,
    "log_cum_vol_sol": 0.0,
    "log_minutes_since_grad": 0.0
  }
}
```

### `price_sanity_no_indexer_glitches`
```json
{
  "p99_gross_simple_ret": 2.87273,
  "max_gross_simple_ret": 53.06193
}
```

### `anti_survivorship_distribution_sanity`
```json
{
  "total_decisions": 5691,
  "live_entry_rate": 0.77842,
  "amm_fallback_entry_rate": 0.22158,
  "live_exit_rate": 0.52522,
  "illiquid_exit_rate": 0.47478,
  "rug_rate": 0.41943,
  "median_gross_simple_ret": -0.25064,
  "mean_gross_simple_ret": -0.16065
}
```
