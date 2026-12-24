#!/usr/bin/env python3
"""Run Audit Gate 0: Provenance & Raw Pumpfun_v2_dataset Integrity."""

from __future__ import annotations

import argparse
from pathlib import Path

from trat.audit.stage0_raw import run_stage0_audit
from trat.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="TraT Stage 0 Raw Data Audit")
    parser.add_argument("--config", type=str, default="configs/local_m3_dev.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report, receipt = run_stage0_audit(cfg)
    print(f"[Gate 0] {report.stage}: {'PASS' if report.passed else 'FAIL'} | {report.summary_counts}")
    print(f"  Verified dataset: {receipt.link_path} -> {receipt.resolved_root}")
    print(f"  Report saved under: {Path(cfg.audit.reports_dir) / (report.stage + '.md')}")


if __name__ == "__main__":
    main()
