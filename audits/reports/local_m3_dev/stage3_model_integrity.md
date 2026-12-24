# Audit Report — stage3_model_integrity: Transformer Attention Causality, Gradient Health & Capacity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:07:04.904283+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 4, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `transformer_causal_mask_proof` | Injected +50.0 future bar perturbation with unmasked future keys: max output delta at decision_bar = 0.00e+00. |
| **PASS** | YES | `eval_determinism` | Repeated eval forward pass max delta = 0.00e+00. |
| **PASS** | YES | `gradient_health_check` | Global grad norm=6.6804, non_finite_grads=0, disconnected_params=0. |
| **PASS** | YES | `tiny_batch_overfit_sanity` | 35-step tiny-batch overfit: loss 2.2543 -> -0.0412 (reduction=101.8%). |

## Detailed Metrics

### `transformer_causal_mask_proof`
```json
{
  "trainable_parameters": 391413,
  "max_ret_diff": 0.0,
  "max_win_diff": 0.0,
  "max_rug_diff": 0.0,
  "max_anom_diff": 0.0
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
  "global_grad_norm": 6.680432,
  "non_finite_grads": 0,
  "disconnected_params": 0
}
```

### `tiny_batch_overfit_sanity`
```json
{
  "initial_loss": 2.25426,
  "final_loss": -0.04121,
  "reduction_ratio": 1.0183
}
```
