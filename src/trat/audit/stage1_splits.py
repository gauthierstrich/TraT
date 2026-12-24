"""Audit Gate 1: Temporal Split Integrity, Embargo Gaps & Zero Entity/Scaler Leakage."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig


def run_stage1_splits_audit(cfg: ExperimentConfig) -> AuditReport:
    """Audit chronological split ordering, embargo widths, zero mint/pool overlap, and train-only scaler."""
    pdir = Path(cfg.data.processed_dir)
    tokens = pl.read_parquet(pdir / "tokens.parquet")
    decisions = pl.read_parquet(pdir / "decisions.parquet")
    scaler_meta = json.loads((pdir / "scaler_train_only.json").read_text(encoding="utf-8"))

    report = AuditReport(
        stage="stage1_dataset_splits",
        title="Temporal Split Integrity, Purge/Embargo & Zero-Leakage Audit",
        experiment_name=cfg.experiment_name,
    )

    tr = tokens.filter(pl.col("split") == "train")
    va = tokens.filter(pl.col("split") == "val")
    te = tokens.filter(pl.col("split") == "test")
    em = tokens.filter(pl.col("split") == "embargo")

    # 1. Non-empty splits
    non_empty = (tr.height > 0) and (va.height > 0) and (te.height > 0)
    report.add_check(
        name="non_empty_splits",
        passed=non_empty,
        message=f"Token counts: train={tr.height}, val={va.height}, test={te.height}, embargo={em.height}.",
        metrics={"train": tr.height, "val": va.height, "test": te.height, "embargo": em.height},
        critical=True,
    )

    # 2. Zero mint and pool overlap across splits
    mints_tr, mints_va, mints_te = set(tr["mint"]), set(va["mint"]), set(te["mint"])
    pools_tr, pools_va, pools_te = set(tr["pool"]), set(va["pool"]), set(te["pool"])
    mint_overlap = len(mints_tr & mints_va) + len(mints_tr & mints_te) + len(mints_va & mints_te)
    pool_overlap = len(pools_tr & pools_va) + len(pools_tr & pools_te) + len(pools_va & pools_te)

    report.add_check(
        name="zero_entity_overlap",
        passed=(mint_overlap == 0 and pool_overlap == 0),
        message=f"Cross-split overlap: mints={mint_overlap}, pools={pool_overlap}.",
        metrics={"mint_overlap": mint_overlap, "pool_overlap": pool_overlap},
        critical=True,
    )

    # 3. Strict chronological order & embargo gap verification
    tr_max = tr["grad_block_time"].max()
    va_min = va["grad_block_time"].min()
    va_max = va["grad_block_time"].max()
    te_min = te["grad_block_time"].min()

    gap_tr_va_min = (va_min - tr_max).total_seconds() / 60.0
    gap_va_te_min = (te_min - va_max).total_seconds() / 60.0
    req_embargo = float(cfg.data.embargo_minutes)

    chrono_ok = (gap_tr_va_min >= req_embargo - 1e-6) and (gap_va_te_min >= req_embargo - 1e-6)
    report.add_check(
        name="chronological_embargo_gaps",
        passed=chrono_ok,
        message=(
            f"Train->Val gap={gap_tr_va_min:.1f}m, Val->Test gap={gap_va_te_min:.1f}m "
            f"(required >= {req_embargo:.1f}m)."
        ),
        metrics={
            "train_max_utc": str(tr_max),
            "val_min_utc": str(va_min),
            "val_max_utc": str(va_max),
            "test_min_utc": str(te_min),
            "gap_train_val_minutes": round(gap_tr_va_min, 2),
            "gap_val_test_minutes": round(gap_va_te_min, 2),
            "required_embargo_minutes": req_embargo,
        },
        critical=True,
    )

    # 4. Zero embargo leakage into decisions table
    embargo_decs = decisions.filter(pl.col("split") == "embargo").height
    report.add_check(
        name="zero_embargo_decisions",
        passed=(embargo_decs == 0),
        message=f"Embargo tokens present in decisions table: {embargo_decs}.",
        metrics={"embargo_decisions": embargo_decs},
        critical=True,
    )

    # 5. Scaler fit strictly on train tokens only
    fit_n = int(scaler_meta.get("fit_num_tokens", -1))
    report.add_check(
        name="scaler_fit_train_only",
        passed=(fit_n == tr.height),
        message=f"Scaler fit_num_tokens={fit_n} matches train token count={tr.height}.",
        metrics={"scaler_fit_num_tokens": fit_n, "train_tokens": tr.height},
        critical=True,
    )

    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report
