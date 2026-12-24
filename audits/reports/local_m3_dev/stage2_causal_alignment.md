# Audit Report — stage2_causal_alignment: Causal Feature Invariance (Future-Perturbation Proof) & Label Alignment Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T14:58:19.305700+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 5, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `zero_nan_inf_values` | Total non-finite values across tensors and labels: 0. |
| **PASS** | YES | `post_migration_and_delay_firewall` | Firewall violations across 4,706 decisions: post_mig=0, exec_delay=0, holding=0, causal_liq=0. |
| **PASS** | YES | `future_perturbation_invariance_proof` | Tested 52 (token, bar) cutoffs across 20 real tokens: max \|X_orig - X_future_corrupted\| = 0.00e+00. |
| **PASS** | YES | `price_sanity_no_indexer_glitches` | 30m gross simple return bounds: p99=+2.9476, max=+53.0619 (hard threshold < 500x to catch indexer decimal corruption). |
| **PASS** | no | `anti_survivorship_distribution_sanity` | Decisions=4,706 \| live_exit_rate=63.94% \| rug_rate=38.53% \| median_gross_ret=-0.1746. |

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
  "total_decisions": 4706,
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
  "cutoffs_tested": 52,
  "max_abs_diff": 0.0
}
```

### `price_sanity_no_indexer_glitches`
```json
{
  "p99_gross_simple_ret": 2.94761,
  "max_gross_simple_ret": 53.06194
}
```

### `anti_survivorship_distribution_sanity`
```json
{
  "total_decisions": 4706,
  "live_exit_rate": 0.6394,
  "illiquid_exit_rate": 0.3606,
  "rug_rate": 0.38525,
  "median_gross_simple_ret": -0.17462,
  "mean_gross_log_ret": -0.96075
}
```
