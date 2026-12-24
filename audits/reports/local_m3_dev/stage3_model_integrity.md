# Audit Report — stage3_model_integrity: Transformer Attention Causality, Gradient Health & Capacity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:42:58.257035+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 4, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `transformer_causal_mask_proof` | Injected +50.0 perturbations at bars > 10 AND at bar 10 itself: max causal leakage delta = 0.00e+00. |
| **PASS** | YES | `eval_determinism` | Repeated eval forward pass max delta = 0.00e+00. |
| **PASS** | YES | `gradient_health_check` | Global grad norm=3.7936, non_finite_grads=0, disconnected_params=0. |
| **PASS** | YES | `tiny_batch_overfit_sanity` | 35-step tiny-batch overfit: loss 1.6384 -> 0.1973 (reduction=88.0%). |

## Detailed Metrics

### `transformer_causal_mask_proof`
```json
{
  "trainable_parameters": 396031,
  "max_ret_diff": 0.0,
  "max_quant_diff": 0.0,
  "max_win_diff": 0.0,
  "max_rug_diff": 0.0,
  "max_anom_diff": 0.0,
  "max_self_bar_next_mu_diff": 0.0,
  "max_self_bar_next_logscale_diff": 0.0,
  "max_self_bar_next_act_diff": 0.0
}
```

### `eval_determinism`
```json
{
  "eval_max_diff": 0.0
}
```

### `gradient_health_check`
```json
{
  "global_grad_norm": 3.793604,
  "non_finite_grads": 0,
  "disconnected_params": 0
}
```

### `tiny_batch_overfit_sanity`
```json
{
  "initial_loss": 1.63844,
  "final_loss": 0.19728,
  "reduction_ratio": 0.8796
}
```
