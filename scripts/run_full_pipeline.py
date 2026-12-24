#!/usr/bin/env python3
"""End-to-end gated research pipeline with resumable checkpoints (Mac M3 & Colab L4/A100)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trat.audit.core import AuditGateError
from trat.audit.stage0_raw import run_stage0_audit
from trat.audit.stage1_splits import run_stage1_splits_audit
from trat.audit.stage2_causality import run_stage2_causality_audit
from trat.audit.stage3_model import run_stage3_model_audit
from trat.audit.stage4_training import run_stage4_training_audit
from trat.audit.stage5_backtest import run_stage5_backtest_audit
from trat.backtest.engine import calibrate_policy_on_validation, run_post_migration_backtest
from trat.config import load_config
from trat.data.dataset import load_processed_splits
from trat.data.pipeline import build_post_migration_dataset
from trat.models.baselines import fit_and_predict_baselines
from trat.models.transformer import PostMigAnomalyTransformer
from trat.training.engine import seed_everything, train_transformer


def _verify_prebuilt_manifest_provenance(processed_dir: Path, expected_dirname: str) -> None:
    manifest_path = processed_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        raise AuditGateError(f"Missing dataset_manifest.json in {processed_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = str(manifest.get("provenance_resolved_root", ""))
    if expected_dirname not in prov:
        raise AuditGateError(
            f"Pre-built dataset provenance mismatch: expected '{expected_dirname}' in '{prov}'"
        )
    print(f"[Gate 0 - Prebuilt Manifest] PASS | Provenance verified: {prov}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TraT Full Gated Research Pipeline")
    parser.add_argument("--config", type=str, default="configs/local_m3_dev.yaml")
    parser.add_argument("--skip-etl", action="store_true", help="Reuse pre-built processed dataset (e.g. on Colab)")
    parser.add_argument("--fresh", action="store_true", help="Start training from epoch 1 ignoring latest_checkpoint.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    print(f"=== TraT Gated Research Pipeline | experiment={cfg.experiment_name} ===")

    if not args.skip_etl:
        r0, receipt = run_stage0_audit(cfg)
        print(f"[Gate 0] PASS | {r0.summary_counts}")
        artifacts = build_post_migration_dataset(cfg, receipt=receipt)
        print(f"[ETL] Tokens={artifacts.summary['total_tokens']} | Decisions={artifacts.summary['total_decisions']}")
    else:
        _verify_prebuilt_manifest_provenance(
            Path(cfg.data.processed_dir), cfg.provenance.expected_dataset_dirname
        )

    r1 = run_stage1_splits_audit(cfg)
    print(f"[Gate 1] PASS | {r1.summary_counts}")

    r2 = run_stage2_causality_audit(cfg)
    print(f"[Gate 2] PASS | {r2.summary_counts}")

    roundtrip_bps = 2.0 * (cfg.backtest.base_fee_bps_per_leg + cfg.backtest.base_slippage_bps_per_leg)
    datasets, dfs, meta = load_processed_splits(
        cfg.data.processed_dir,
        return_clip_train=cfg.loss.return_clip_train_only,
        net_cost_bps_roundtrip=roundtrip_bps,
    )
    model = PostMigAnomalyTransformer(
        static_dim=meta["static_dim"],
        bar_dim=meta["bar_dim"],
        cfg=cfg.model,
    )

    r3 = run_stage3_model_audit(model, datasets["train"], cfg)
    print(f"[Gate 3] PASS | {r3.summary_counts}")

    baselines = fit_and_predict_baselines(datasets["train"], datasets["val"], datasets["test"])
    run_res = train_transformer(
        model, datasets["train"], datasets["val"], datasets["test"], cfg, fresh_start=args.fresh
    )
    print(
        f"[Train] device={run_res.device} | resumed_from={run_res.resumed_from_epoch} | "
        f"best_epoch={run_res.best_epoch} | best_val_loss={run_res.best_val_loss:.5f}"
    )

    r4 = run_stage4_training_audit(run_res, baselines, cfg)
    print(f"[Gate 4] PASS | {r4.summary_counts}")

    horizon_min = int((cfg.data.horizon_bars * cfg.data.bar_seconds) // 60)
    cal_params, val_bt = calibrate_policy_on_validation(
        val_decisions_df=dfs["val"],
        val_pred_return=run_res.val_bundle.pred_return,
        val_pred_rug_prob=run_res.val_bundle.pred_rug_prob,
        val_anomaly_score=run_res.val_bundle.anomaly_score,
        cfg=cfg.backtest,
        horizon_minutes=horizon_min,
        seed=cfg.seed,
    )
    test_bt = run_post_migration_backtest(
        decisions_df=dfs["test"],
        pred_return=run_res.test_bundle.pred_return,
        pred_rug_prob=run_res.test_bundle.pred_rug_prob,
        anomaly_score=run_res.test_bundle.anomaly_score,
        cfg=cfg.backtest,
        horizon_minutes=horizon_min,
        cost_multiplier=1.0,
        min_expected_net_return=cal_params["min_expected_net_return"],
        max_rug_prob=cal_params["max_rug_prob"],
        min_anomaly_zscore=cal_params["min_anomaly_zscore"],
        anomaly_mean_train=cal_params["anomaly_mean_val"],
        anomaly_std_train=cal_params["anomaly_std_val"],
        seed=cfg.seed,
    )

    cdir = Path(cfg.training.checkpoint_dir)
    test_bt.trades_df.write_parquet(cdir / "test_backtest_trades.parquet")
    (cdir / "backtest_summary.json").write_text(
        json.dumps(
            {
                "calibrated_params_from_val": cal_params,
                "val_backtest_metrics": val_bt.metrics,
                "test_backtest_metrics": test_bt.metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    r5 = run_stage5_backtest_audit(
        test_decisions_df=dfs["test"],
        test_pred_return=run_res.test_bundle.pred_return,
        test_pred_rug_prob=run_res.test_bundle.pred_rug_prob,
        test_anomaly_score=run_res.test_bundle.anomaly_score,
        primary_test_result=test_bt,
        calibrated_params=cal_params,
        cfg=cfg,
    )
    print(f"[Gate 5] PASS | {r5.summary_counts}")
    print("=== ALL AUDIT GATES PASSED ===")


if __name__ == "__main__":
    main()
