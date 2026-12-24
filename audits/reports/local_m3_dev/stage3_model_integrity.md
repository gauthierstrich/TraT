# Audit Report — stage3_model_integrity: Transformer Attention Causality, Gradient Health & Capacity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T14:58:19.389459+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 4, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `transformer_causal_mask_proof` | Injected +50.0 future bar perturbation with unmasked future keys: max output delta at decision_bar = 0.00e+00. |
| **PASS** | YES | `eval_determinism` | Repeated eval forward pass max delta = 0.00e+00. |
| **PASS** | YES | `gradient_health_check` | Global grad norm=4.7660, non_finite_grads=0, disconnected_params=0. |
| **PASS** | YES | `tiny_batch_overfit_sanity` | 35-step tiny-batch overfit: loss 1.7854 -> -0.1426 (reduction=108.0%). |

## Detailed Metrics

### `transformer_causal_mask_proof`
```json
{
  "trainable_parameters": 389035,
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
  "global_grad_norm": 4.765974,
  "non_finite_grads": 0,
  "disconnected_params": 0
}
```

### `tiny_batch_overfit_sanity`
```json
{
  "initial_loss": 1.78541,
  "final_loss": -0.14264,
  "reduction_ratio": 1.0799
}
```
