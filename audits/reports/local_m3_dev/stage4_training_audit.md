# Audit Report — stage4_training_audit: Training Convergence, Scientific Baseline Benchmark & Placebo Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T14:58:38.225930+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 3, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `finite_loss_trajectories` | Completed 12 epochs on device=mps; best_epoch=9, best_val_loss=0.99115. |
| **PASS** | no | `baseline_benchmark_logged` | Test Spearman IC -> Transformer=+0.4479, Ridge=+0.2444, Momentum=+0.4078. |
| **PASS** | YES | `label_permutation_placebo_check` | Placebo (200 perms): mean_ic=+0.00273 ± 0.04309; observed test_ic=+0.44785 (empirical two-sided p=0.0000). |

## Detailed Metrics

### `finite_loss_trajectories`
```json
{
  "device": "mps",
  "epochs_run": 12,
  "best_epoch": 9,
  "best_val_loss": 0.991145,
  "initial_train_loss": 1.298015,
  "final_train_loss": 0.447642
}
```

### `baseline_benchmark_logged`
```json
{
  "transformer": {
    "val_spearman_ic": 0.16314,
    "test_spearman_ic": 0.44785,
    "test_win_auc": 0.81903,
    "test_rug_auc": 0.80744,
    "test_decile_spread": 1.09337,
    "anomaly_vs_abs_return_ic": 0.22465,
    "anomaly_vs_rug_ic": 0.1302
  },
  "ridge_linear": {
    "val_spearman_ic": 0.21486,
    "test_spearman_ic": 0.24435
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
  "placebo_mean_ic": 0.00273,
  "placebo_std_ic": 0.04309,
  "observed_test_ic": 0.44785,
  "empirical_two_sided_pvalue": 0.0
}
```

## Stage Metadata

```json
{
  "val_metrics": {
    "n_samples": 705,
    "spearman_ic": 0.16314,
    "spearman_ic_pvalue": 1.3e-05,
    "top_decile_mean_net_log_ret": -3.48122,
    "bottom_decile_mean_net_log_ret": -2.04103,
    "decile_spread": -1.44019,
    "win_roc_auc": 0.71994,
    "win_brier": 0.19807,
    "rug_roc_auc": 0.76576,
    "rug_brier": 0.19548,
    "anomaly_mean": -0.35212,
    "anomaly_std": 0.78119,
    "anomaly_vs_return_spearman": 0.04249,
    "anomaly_vs_abs_return_spearman": -0.14878,
    "anomaly_vs_rug_spearman": -0.14117
  },
  "test_metrics": {
    "n_samples": 497,
    "spearman_ic": 0.44785,
    "spearman_ic_pvalue": 0.0,
    "top_decile_mean_net_log_ret": -0.60803,
    "bottom_decile_mean_net_log_ret": -1.7014,
    "decile_spread": 1.09337,
    "win_roc_auc": 0.81903,
    "win_brier": 0.1601,
    "rug_roc_auc": 0.80744,
    "rug_brier": 0.1613,
    "anomaly_mean": -0.22417,
    "anomaly_std": 3.02059,
    "anomaly_vs_return_spearman": -0.29234,
    "anomaly_vs_abs_return_spearman": 0.22465,
    "anomaly_vs_rug_spearman": 0.1302
  }
}
```
