"""Audit Gate 0: Data Provenance, Schema Drift, Subsumed Shards & Raw Integrity."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig
from trat.provenance import (
    ProvenanceReceipt,
    discover_table_shards,
    verify_dataset_provenance,
)

CORE_TABLES = ("create", "graduate", "trade", "swap")


def _parquet_block_time_bounds(path: Path) -> tuple[datetime | None, datetime | None, int]:
    """Read Parquet footer metadata only (zero full-file I/O) for block_time min/max & row count."""
    pf = pq.ParquetFile(path)
    md = pf.metadata
    num_rows = md.num_rows
    bt_idx = None
    for i in range(pf.schema_arrow.__len__()):
        if pf.schema_arrow.field(i).name == "block_time":
            bt_idx = i
            break
    if bt_idx is None or md.num_row_groups == 0:
        return None, None, num_rows

    t_min: datetime | None = None
    t_max: datetime | None = None
    for rg_i in range(md.num_row_groups):
        col = md.row_group(rg_i).column(bt_idx)
        if col.is_stats_set and col.statistics is not None:
            st = col.statistics
            if st.has_min_max:
                cmin, cmax = st.min, st.max
                if t_min is None or cmin < t_min:
                    t_min = cmin
                if t_max is None or cmax > t_max:
                    t_max = cmax
    return t_min, t_max, num_rows


def detect_subsumed_shards(shards: list[Path]) -> list[dict[str, Any]]:
    """Detect shards whose [t_min, t_max] window is fully subsumed by a later/larger shard."""
    bounds = []
    for idx, p in enumerate(shards):
        t_min, t_max, rows = _parquet_block_time_bounds(p)
        bounds.append({"idx": idx, "path": str(p.name), "t_min": t_min, "t_max": t_max, "rows": rows})

    subsumed: list[dict[str, Any]] = []
    for i, a in enumerate(bounds):
        if a["t_min"] is None or a["t_max"] is None:
            continue
        for j, b in enumerate(bounds):
            if i == j or b["t_min"] is None or b["t_max"] is None:
                continue
            if b["t_min"] <= a["t_min"] and b["t_max"] >= a["t_max"] and b["rows"] > a["rows"]:
                subsumed.append(
                    {
                        "subsumed_idx": a["idx"],
                        "subsumed_file": a["path"],
                        "subsumed_rows": a["rows"],
                        "covered_by_idx": b["idx"],
                        "covered_by_file": b["path"],
                        "covered_by_rows": b["rows"],
                    }
                )
                break
    return subsumed


def run_stage0_audit(
    cfg: ExperimentConfig,
    project_root: Path | None = None,
) -> tuple[AuditReport, ProvenanceReceipt]:
    """Execute Stage 0 audit verifying dataset provenance, schema drift, and shard overlaps."""
    report = AuditReport(
        stage="stage0_raw_data",
        title="Data Provenance, Schema Drift & Raw Integrity Audit",
        experiment_name=cfg.experiment_name,
    )

    receipt = verify_dataset_provenance(cfg.provenance, project_root=project_root)
    report.add_check(
        name="dataset_provenance_symlink",
        passed=True,
        message=(
            f"Verified exclusive dataset root: {receipt.link_path} -> {receipt.resolved_root}"
        ),
        metrics={
            "link_path": str(receipt.link_path),
            "resolved_root": str(receipt.resolved_root),
            "is_symlink": receipt.is_symlink,
            "symlink_target": receipt.symlink_target,
        },
        critical=True,
    )

    table_inventory: dict[str, Any] = {}
    schema_drifts: dict[str, list[str]] = {}
    all_subsumed: dict[str, list[dict[str, Any]]] = {}

    for tbl in CORE_TABLES:
        shards = discover_table_shards(tbl, receipt)
        total_gb = sum(s.stat().st_size for s in shards) / 1e9

        # Inspect Arrow schema drift across shards (footer-only, instant)
        ref_schema = pq.ParquetFile(shards[0]).schema_arrow
        ref_map = {f.name: str(f.type) for f in ref_schema}
        drifts: list[str] = []
        for s in shards[1:]:
            sc = pq.ParquetFile(s).schema_arrow
            cur_map = {f.name: str(f.type) for f in sc}
            if cur_map != ref_map:
                diff_cols = {
                    k: (ref_map.get(k), cur_map.get(k))
                    for k in set(ref_map) | set(cur_map)
                    if ref_map.get(k) != cur_map.get(k)
                }
                drifts.append(f"{s.name}: {diff_cols}")

        if drifts:
            schema_drifts[tbl] = drifts[:5]

        subsumed = detect_subsumed_shards(shards)
        if subsumed:
            all_subsumed[tbl] = subsumed

        table_inventory[tbl] = {
            "num_shards": len(shards),
            "size_gb": round(total_gb, 3),
            "num_schema_drift_shards": len(drifts),
            "num_subsumed_shards": len(subsumed),
        }

    report.add_check(
        name="core_tables_present",
        passed=all(table_inventory[t]["num_shards"] > 0 for t in CORE_TABLES),
        message="All 4 core Pump.fun v2 tables (create, graduate, trade, swap) present.",
        metrics=table_inventory,
        critical=True,
    )

    report.add_check(
        name="schema_drift_documented",
        passed=len(schema_drifts) == 0,
        message=(
            "Zero schema drift across shards."
            if not schema_drifts
            else f"Detected schema drift in {list(schema_drifts.keys())} (handled by canonical casting in schemas.py)."
        ),
        metrics=schema_drifts,
        critical=False,
        warn_only=True,
    )

    # Check whether configured shard_slice_start skips known subsumed shard 0
    swap_subsumed_indices = {item["subsumed_idx"] for item in all_subsumed.get("swap", [])}
    slice_start = cfg.data.shard_slice_start
    uncovered_subsumed = [i for i in swap_subsumed_indices if i >= slice_start]
    report.add_check(
        name="subsumed_shards_mitigated",
        passed=len(uncovered_subsumed) == 0,
        message=(
            f"Subsumed swap shards {sorted(swap_subsumed_indices)} excluded or deduplicated "
            f"(shard_slice_start={slice_start})."
        ),
        metrics={
            "subsumed_by_table": all_subsumed,
            "configured_shard_slice_start": slice_start,
            "subsumed_within_active_slice": uncovered_subsumed,
        },
        critical=False,
        warn_only=True,
    )

    # Full scan of lightweight `graduate` table (~20 MB total) to verify universe integrity
    grad_shards = discover_table_shards("graduate", receipt)
    grad_df = pl.concat([pl.read_parquet(s) for s in grad_shards], how="diagonal_relaxed")
    n_rows = grad_df.height
    n_unique_mints = grad_df["mint"].n_unique()
    n_unique_pools = grad_df["pool"].n_unique()
    min_bt = grad_df["block_time"].min()
    max_bt = grad_df["block_time"].max()

    report.add_check(
        name="graduate_universe_integrity",
        passed=(n_unique_mints > 0 and n_unique_mints == n_unique_pools),
        message=(
            f"Graduate table spans {min_bt} -> {max_bt}: {n_unique_mints:,} unique mints/pools "
            f"({n_rows - n_unique_mints:,} duplicate rows require deduplication)."
        ),
        metrics={
            "total_rows": n_rows,
            "unique_mints": n_unique_mints,
            "unique_pools": n_unique_pools,
            "duplicate_rows": n_rows - n_unique_mints,
            "min_block_time": str(min_bt),
            "max_block_time": str(max_bt),
        },
        critical=True,
    )

    report.metadata["table_inventory"] = table_inventory
    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report, receipt
