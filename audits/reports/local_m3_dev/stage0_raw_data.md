# Audit Report — stage0_raw_data: Data Provenance, Schema Drift & Raw Integrity Audit

- **Experiment**: `local_m3_dev`
- **Timestamp (UTC)**: `2026-12-24T15:41:50.169733+00:00`
- **Overall Gate Status**: **PASS**
- **Checks**: `{'PASS': 3, 'WARN': 2, 'FAIL': 0}`

## Check Results

| Status | Critical | Check | Details |
|---|---|---|---|
| **PASS** | YES | `dataset_provenance_symlink` | Verified exclusive dataset root: /Users/strichgauthier/Desktop/TraT/data/raw/Pumpfun_v2_dataset -> /Volumes/LaCie/Pumpfun_v2_dataset |
| **PASS** | YES | `core_tables_present` | All 4 core Pump.fun v2 tables (create, graduate, trade, swap) present. |
| **WARN** | no | `schema_drift_documented` | Detected schema drift in ['create', 'graduate', 'trade', 'swap'] (handled by canonical casting in schemas.py). |
| **WARN** | no | `subsumed_shards_mitigated` | Subsumed swap shards [0, 14] excluded or deduplicated (shard_slice_start=1). |
| **PASS** | YES | `graduate_universe_integrity` | Graduate table spans 2026-08-08 21:16:33+00:00 -> 2026-10-08 03:29:54+00:00: 66,855 unique mints/pools (2,171 duplicate rows require deduplication). |

## Detailed Metrics

### `dataset_provenance_symlink`
```json
{
  "link_path": "/Users/strichgauthier/Desktop/TraT/data/raw/Pumpfun_v2_dataset",
  "resolved_root": "/Volumes/LaCie/Pumpfun_v2_dataset",
  "is_symlink": true,
  "symlink_target": "/Volumes/LaCie/Pumpfun_v2_dataset"
}
```

### `core_tables_present`
```json
{
  "create": {
    "num_shards": 122,
    "size_gb": 0.556,
    "num_schema_drift_shards": 111,
    "num_subsumed_shards": 3
  },
  "graduate": {
    "num_shards": 121,
    "size_gb": 0.017,
    "num_schema_drift_shards": 110,
    "num_subsumed_shards": 3
  },
  "trade": {
    "num_shards": 123,
    "size_gb": 36.267,
    "num_schema_drift_shards": 112,
    "num_subsumed_shards": 3
  },
  "swap": {
    "num_shards": 121,
    "size_gb": 277.474,
    "num_schema_drift_shards": 110,
    "num_subsumed_shards": 2
  }
}
```

### `schema_drift_documented`
```json
{
  "create": [
    "create_20260815T033655.parquet: {'tx_index': ('int64', 'int32')}",
    "create_20260815T153705.parquet: {'tx_index': ('int64', 'int32')}",
    "create_20260816T020215.parquet: {'tx_index': ('int64', 'int32')}",
    "create_20260816T132734.parquet: {'tx_index': ('int64', 'int32')}",
    "create_20260816T140236.parquet: {'tx_index': ('int64', 'int32')}"
  ],
  "graduate": [
    "graduate_20260815T033655.parquet: {'tx_index': ('int64', 'int32')}",
    "graduate_20260815T153705.parquet: {'tx_index': ('int64', 'int32')}",
    "graduate_20260816T020215.parquet: {'tx_index': ('int64', 'int32')}",
    "graduate_20260816T132734.parquet: {'tx_index': ('int64', 'int32')}",
    "graduate_20260816T140236.parquet: {'tx_index': ('int64', 'int32')}"
  ],
  "trade": [
    "trade_20260815T033655.parquet: {'tx_index': ('int64', 'int32'), 'creator_fee_basis_points': ('int64', 'int32'), 'fee_basis_points': ('int64', 'int32')}",
    "trade_20260815T153705.parquet: {'tx_index': ('int64', 'int32'), 'creator_fee_basis_points': ('int64', 'int32'), 'fee_basis_points': ('int64', 'int32')}",
    "trade_20260816T020215.parquet: {'tx_index': ('int64', 'int32'), 'creator_fee_basis_points': ('int64', 'int32'), 'fee_basis_points': ('int64', 'int32')}",
    "trade_20260816T132734.parquet: {'tx_index': ('int64', 'int32'), 'creator_fee_basis_points': ('int64', 'int32'), 'fee_basis_points': ('int64', 'int32')}",
    "trade_20260816T140236.parquet: {'tx_index': ('int64', 'int32'), 'creator_fee_basis_points': ('int64', 'int32'), 'fee_basis_points': ('int64', 'int32')}"
  ],
  "swap": [
    "swap_20260815T033655.parquet: {'input_decimals': ('int64', 'int16'), 'tx_index': ('int64', 'int32'), 'output_decimals': ('int64', 'int16')}",
    "swap_20260815T153705.parquet: {'input_decimals': ('int64', 'int16'), 'tx_index': ('int64', 'int32'), 'output_decimals': ('int64', 'int16')}",
    "swap_20260816T020215.parquet: {'input_decimals': ('int64', 'int16'), 'tx_index': ('int64', 'int32'), 'output_decimals': ('int64', 'int16')}",
    "swap_20260816T132734.parquet: {'input_decimals': ('int64', 'int16'), 'tx_index': ('int64', 'int32'), 'output_decimals': ('int64', 'int16')}",
    "swap_20260816T140236.parquet: {'input_decimals': ('int64', 'int16'), 'tx_index': ('int64', 'int32'), 'output_decimals': ('int64', 'int16')}"
  ]
}
```

### `subsumed_shards_mitigated`
```json
{
  "subsumed_by_table": {
    "create": [
      {
        "subsumed_idx": 0,
        "subsumed_file": "create_20260810T013618.parquet",
        "subsumed_rows": 43699,
        "covered_by_idx": 1,
        "covered_by_file": "create_20260810T030530.parquet",
        "covered_by_rows": 45580
      },
      {
        "subsumed_idx": 14,
        "subsumed_file": "create_20260816T132734.parquet",
        "subsumed_rows": 5000,
        "covered_by_idx": 15,
        "covered_by_file": "create_20260816T140236.parquet",
        "covered_by_rows": 11802
      },
      {
        "subsumed_idx": 48,
        "subsumed_file": "create_20260901T075805.parquet",
        "subsumed_rows": 18101,
        "covered_by_idx": 49,
        "covered_by_file": "create_20260901T110819.parquet",
        "covered_by_rows": 20820
      }
    ],
    "graduate": [
      {
        "subsumed_idx": 0,
        "subsumed_file": "graduate_20260810T013618.parquet",
        "subsumed_rows": 1226,
        "covered_by_idx": 1,
        "covered_by_file": "graduate_20260810T030530.parquet",
        "covered_by_rows": 1302
      },
      {
        "subsumed_idx": 14,
        "subsumed_file": "graduate_20260816T132734.parquet",
        "subsumed_rows": 397,
        "covered_by_idx": 15,
        "covered_by_file": "graduate_20260816T140236.parquet",
        "covered_by_rows": 421
      },
      {
        "subsumed_idx": 48,
        "subsumed_file": "graduate_20260901T075805.parquet",
        "subsumed_rows": 544,
        "covered_by_idx": 49,
        "covered_by_file": "graduate_20260901T110819.parquet",
        "covered_by_rows": 661
      }
    ],
    "trade": [
      {
        "subsumed_idx": 0,
        "subsumed_file": "trade_20260810T013618.parquet",
        "subsumed_rows": 3806287,
        "covered_by_idx": 1,
        "covered_by_file": "trade_20260810T030530.parquet",
        "covered_by_rows": 3992686
      },
      {
        "subsumed_idx": 14,
        "subsumed_file": "trade_20260816T132734.parquet",
        "subsumed_rows": 5000,
        "covered_by_idx": 15,
        "covered_by_file": "trade_20260816T140236.parquet",
        "covered_by_rows": 1224494
      },
      {
        "subsumed_idx": 48,
        "subsumed_file": "trade_20260901T075805.parquet",
        "subsumed_rows": 1876215,
        "covered_by_idx": 49,
        "covered_by_file": "trade_20260901T110819.parquet",
        "covered_by_rows": 2241014
      }
    ],
    "swap": [
      {
        "subsumed_idx": 0,
        "subsumed_file": "swap_20260810T013618.parquet",
        "subsumed_rows": 30435190,
        "covered_by_idx": 1,
        "covered_by_file": "swap_20260810T030530.parquet",
        "covered_by_rows": 32213726
      },
      {
        "subsumed_idx": 14,
        "subsumed_file": "swap_20260816T132734.parquet",
        "subsumed_rows": 5000,
        "covered_by_idx": 15,
        "covered_by_file": "swap_20260816T140236.parquet",
        "covered_by_rows": 13259304
      }
    ]
  },
  "configured_shard_slice_start": 1,
  "subsumed_within_active_slice": [
    14
  ]
}
```

### `graduate_universe_integrity`
```json
{
  "total_rows": 69026,
  "unique_mints": 66855,
  "unique_pools": 66855,
  "duplicate_rows": 2171,
  "min_block_time": "2026-08-08 21:16:33+00:00",
  "max_block_time": "2026-10-08 03:29:54+00:00"
}
```

## Stage Metadata

```json
{
  "table_inventory": {
    "create": {
      "num_shards": 122,
      "size_gb": 0.556,
      "num_schema_drift_shards": 111,
      "num_subsumed_shards": 3
    },
    "graduate": {
      "num_shards": 121,
      "size_gb": 0.017,
      "num_schema_drift_shards": 110,
      "num_subsumed_shards": 3
    },
    "trade": {
      "num_shards": 123,
      "size_gb": 36.267,
      "num_schema_drift_shards": 112,
      "num_subsumed_shards": 3
    },
    "swap": {
      "num_shards": 121,
      "size_gb": 277.474,
      "num_schema_drift_shards": 110,
      "num_subsumed_shards": 2
    }
  }
}
```
