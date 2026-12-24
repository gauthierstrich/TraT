# Audit Report — stage4_training_audit: Training Convergence, Scientific Baseline Benchmark & Placebo Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:07:24.351493+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 3, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `finite_loss_trajectories` | Completed 12 epochs on device=mps; best_epoch=9, best_val_loss=1.07411. |
| **PASS** | no | `baseline_benchmark_logged` | Test Spearman IC -> Transformer=+0.4718, Ridge=+0.2455, Momentum=+0.4078. |
| **PASS** | YES | `label_permutation_placebo_check` | Placebo (200 perms): mean_ic=+0.00200 ± 0.04298; observed test_ic=+0.47184 (empirical two-sided p=0.0000). |

## Detailed Metrics

### `finite_loss_trajectories`
```json
{
  "device": "mps",
  "epochs_run": 12,
  "best_epoch": 9,
  "best_val_loss": 1.074115,
  "initial_train_loss": 1.526477,
  "final_train_loss": 0.517429
}
```

### `baseline_benchmark_logged`
```json
{
  "transformer": {
    "val_spearman_ic": 0.20731,
    "test_spearman_ic": 0.47184,
    "test_win_auc": 0.81746,
    "test_rug_auc": 0.81572,
    "test_decile_spread": 0.56852,
    "anomaly_vs_abs_return_ic": 0.09565,
    "anomaly_vs_rug_ic": -0.006
  },
  "ridge_linear": {
    "val_spearman_ic": 0.21818,
    "test_spearman_ic": 0.2455
  },
  "causal_momentum": {
    "val_spearman_ic": 0.0141,
    "test_spearman_ic": 0.40785
  }
}
```

### `label_permutation_placebo_check`
```json
{
  "n_permutations": 200,
  "placebo_mean_ic": 0.002,
  "placebo_std_ic": 0.04298,
  "observed_test_ic": 0.47184,
  "empirical_two_sided_pvalue": 0.0
}
```

## Stage Metadata

```json
{
  "val_metrics": {
    "n_samples": 705,
    "spearman_ic": 0.20731,
    "spearman_ic_pvalue": 0.0,
    "top_decile_mean_net_log_ret": -2.4334,
    "bottom_decile_mean_net_log_ret": -2.56432,
    "decile_spread": 0.13093,
    "win_roc_auc": 0.73265,
    "win_brier": 0.19185,
    "rug_roc_auc": 0.78624,
    "rug_brier": 0.19,
    "anomaly_mean": -0.04774,
    "anomaly_std": 0.7819,
    "anomaly_vs_return_spearman": 0.07612,
    "anomaly_vs_abs_return_spearman": -0.16858,
    "anomaly_vs_rug_spearman": -0.18501
  },
  "test_metrics": {
    "n_samples": 497,
    "spearman_ic": 0.47184,
    "spearman_ic_pvalue": 0.0,
    "top_decile_mean_net_log_ret": -1.11865,
    "bottom_decile_mean_net_log_ret": -1.68717,
    "decile_spread": 0.56852,
    "win_roc_auc": 0.81746,
    "win_brier": 0.16282,
    "rug_roc_auc": 0.81572,
    "rug_brier": 0.15602,
    "anomaly_mean": 0.17259,
    "anomaly_std": 4.50513,
    "anomaly_vs_return_spearman": -0.18637,
    "anomaly_vs_abs_return_spearman": 0.09565,
    "anomaly_vs_rug_spearman": -0.006
  }
}
```
