# Audit Report — stage4_training_audit: Training Convergence, Scientific Baseline Benchmark & Placebo Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:43:13.791000+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 3, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `finite_loss_trajectories` | Completed 8 pretrain + 15 finetune epochs on device=mps; best_epoch=15, best_val_sup_loss=0.83478. |
| **PASS** | no | `baseline_benchmark_logged` | Test Spearman IC -> Transformer=+0.4639 (tok=+0.5976), HistGBDT=+0.4553, Ridge=+0.4122, Momentum=+0.4064. |
| **PASS** | YES | `label_permutation_placebo_check` | Placebo (200 perms): mean_ic=+0.00110 ± 0.04149; observed test_ic=+0.46386 (empirical two-sided p=0.0000). |

## Detailed Metrics

### `finite_loss_trajectories`
```json
{
  "device": "mps",
  "pretrain_epochs_run": 8,
  "finetune_epochs_run": 15,
  "best_epoch": 15,
  "best_val_supervised_loss": 0.834783,
  "initial_train_sup_loss": 1.242496,
  "final_train_sup_loss": 0.763023
}
```

### `baseline_benchmark_logged`
```json
{
  "transformer": {
    "val_spearman_ic": 0.22709,
    "test_spearman_ic": 0.46386,
    "test_token_level_ic": 0.59757,
    "test_first_bar_ic": 0.32754,
    "test_win_auc": 0.83416,
    "test_rug_auc": 0.83097,
    "test_decile_spread": 0.55382,
    "anomaly_vs_abs_return_ic": 0.13547,
    "anomaly_vs_rug_ic": 0.15469
  },
  "ridge_linear": {
    "val_spearman_ic": 0.19181,
    "test_spearman_ic": 0.41215,
    "test_rug_auc": 0.83271
  },
  "hist_gbdt": {
    "val_spearman_ic": 0.21782,
    "test_spearman_ic": 0.45528,
    "test_rug_auc": 0.83796
  },
  "causal_momentum": {
    "val_spearman_ic": 0.02245,
    "test_spearman_ic": 0.4064,
    "test_rug_auc": 0.5
  }
}
```

### `label_permutation_placebo_check`
```json
{
  "n_permutations": 200,
  "placebo_mean_ic": 0.0011,
  "placebo_std_ic": 0.04149,
  "observed_test_ic": 0.46386,
  "empirical_two_sided_pvalue": 0.0
}
```

## Stage Metadata

```json
{
  "val_metrics": {
    "n_samples": 847,
    "spearman_ic": 0.22709,
    "spearman_ic_pvalue": 0.0,
    "token_level_spearman_ic": 0.40195,
    "first_bar_spearman_ic": 0.20017,
    "top_decile_mean_net_simple_ret": -0.18759,
    "bottom_decile_mean_net_simple_ret": -0.13733,
    "decile_spread": -0.05026,
    "top_decile_rug_rate": 0.32941,
    "win_roc_auc": 0.77919,
    "win_brier": 0.1593,
    "rug_roc_auc": 0.74174,
    "rug_brier": 0.20598,
    "q10_empirical_coverage": 0.0732,
    "q90_empirical_coverage": 0.9067,
    "anomaly_mean": 0.12558,
    "anomaly_std": 0.8265,
    "anomaly_vs_return_spearman": 0.07604,
    "anomaly_vs_abs_return_spearman": -0.25792,
    "anomaly_vs_rug_spearman": -0.16694
  },
  "test_metrics": {
    "n_samples": 580,
    "spearman_ic": 0.46386,
    "spearman_ic_pvalue": 0.0,
    "token_level_spearman_ic": 0.59757,
    "first_bar_spearman_ic": 0.32754,
    "top_decile_mean_net_simple_ret": -0.01376,
    "bottom_decile_mean_net_simple_ret": -0.56758,
    "decile_spread": 0.55382,
    "top_decile_rug_rate": 0.05172,
    "win_roc_auc": 0.83416,
    "win_brier": 0.14763,
    "rug_roc_auc": 0.83097,
    "rug_brier": 0.16582,
    "q10_empirical_coverage": 0.0672,
    "q90_empirical_coverage": 0.9448,
    "anomaly_mean": 0.10614,
    "anomaly_std": 0.93589,
    "anomaly_vs_return_spearman": -0.29865,
    "anomaly_vs_abs_return_spearman": 0.13547,
    "anomaly_vs_rug_spearman": 0.15469
  }
}
```
