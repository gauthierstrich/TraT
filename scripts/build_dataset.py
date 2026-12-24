#!/usr/bin/env python3
"""Build leakage-free post-migration dataset and enforce Audit Gates 0, 1, and 2."""

from __future__ import annotations

import argparse
import json

from trat.audit.stage0_raw import run_stage0_audit
from trat.audit.stage1_splits import run_stage1_splits_audit
from trat.audit.stage2_causality import run_stage2_causality_audit
from trat.config import load_config
from trat.data.pipeline import build_post_migration_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build post-migration dataset with Audit Gates 0-2")
    parser.add_argument("--config", type=str, default="configs/local_m3_dev.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    r0, receipt = run_stage0_audit(cfg)
    print(f"[Gate 0] PASS | {r0.summary_counts}")

    artifacts = build_post_migration_dataset(cfg, receipt=receipt)
    print(f"[ETL] Built dataset in {artifacts.processed_dir}")
    print(json.dumps(artifacts.summary["split_token_counts"], indent=2))
    print(json.dumps(artifacts.summary["split_decision_counts"], indent=2))

    r1 = run_stage1_splits_audit(cfg)
    print(f"[Gate 1] PASS | {r1.summary_counts}")

    r2 = run_stage2_causality_audit(cfg)
    print(f"[Gate 2] PASS | {r2.summary_counts}")


if __name__ == "__main__":
    main()
