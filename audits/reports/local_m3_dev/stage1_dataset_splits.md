# Audit Report — stage1_dataset_splits: Temporal Split Integrity, Purge/Embargo & Zero-Leakage Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:42:58.084206+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 5, 'WARN': 0, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `non_empty_splits` | Token counts: train=780, val=139, test=119, embargo=162. |
| **PASS** | YES | `zero_entity_overlap` | Cross-split overlap: mints=0, pools=0. |
| **PASS** | YES | `chronological_embargo_gaps` | Train->Val gap=91.0m, Val->Test gap=92.0m (required >= 90.0m). |
| **PASS** | YES | `zero_embargo_decisions` | Embargo tokens present in decisions table: 0. |
| **PASS** | YES | `scaler_fit_train_only` | Scaler fit_num_tokens=780 matches train token count=780. |

## Detailed Metrics

### `non_empty_splits`
```json
{
  "train": 780,
  "val": 139,
  "test": 119,
  "embargo": 162
}
```

### `zero_entity_overlap`
```json
{
  "mint_overlap": 0,
  "pool_overlap": 0
}
```

### `chronological_embargo_gaps`
```json
{
  "train_max_utc": "2026-08-09 17:31:59+00:00",
  "val_min_utc": "2026-08-09 19:02:56+00:00",
  "val_max_utc": "2026-08-09 22:04:04+00:00",
  "test_min_utc": "2026-08-09 23:36:06+00:00",
  "gap_train_val_minutes": 90.95,
  "gap_val_test_minutes": 92.03,
  "required_embargo_minutes": 90.0
}
```

### `zero_embargo_decisions`
```json
{
  "embargo_decisions": 0
}
```

### `scaler_fit_train_only`
```json
{
  "scaler_fit_num_tokens": 780,
  "train_tokens": 780
}
```
