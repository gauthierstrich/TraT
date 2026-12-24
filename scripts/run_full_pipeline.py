#!/usr/bin/env python3
"""End-to-end gated research pipeline with stage timers, two-phase training & resumable checkpoints."""

from __future__ import annotations

import argparse
import json
import time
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
    print(f"[Gate 0 - Prebuilt Manifest] PASS | Provenance verified: {prov}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="TraT Full Gated Research Pipeline")
    parser.add_argument("--config", type=str, default="configs/local_m3_dev.yaml")
    parser.add_argument("--skip-etl", action="store_true", help="Reuse pre-built processed dataset (e.g. on Colab)")
    parser.add_argument("--fresh", action="store_true", help="Start training from scratch ignoring checkpoints")
    args = parser.parse_args()

    t_all = time.perf_counter()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    print(f"=== TraT Gated Research Pipeline | experiment={cfg.experiment_name} ===", flush=True)

    t0 = time.perf_counter()
    if not args.skip_etl:
        print("\n[Stage 1/6] Gate 0 (Provenance & Raw Integrity) + Streaming ETL...", flush=True)
        r0, receipt = run_stage0_audit(cfg)
        print(f"[Gate 0] PASS ({time.perf_counter() - t0:.1f}s) | {r0.summary_counts}", flush=True)
        t_etl = time.perf_counter()
        artifacts = build_post_migration_dataset(cfg, receipt=receipt)
        print(
            f"[ETL] Tokens={artifacts.summary['total_tokens']:,} | "
            f"Decisions={artifacts.summary['total_decisions']:,} | "
            f"Time={time.perf_counter() - t_etl:.1f}s | Peak RAM={artifacts.summary['etl_peak_ram_gb']:.2f} GB",
            flush=True,
        )
    else:
        print("\n[Stage 1/6] Gate 0 (Pre-built Manifest Provenance Check)...", flush=True)
        _verify_prebuilt_manifest_provenance(
            Path(cfg.data.processed_dir), cfg.provenance.expected_dataset_dirname
        )

    print("\n[Stage 2/6] Audit Gates 1 (Splits/Embargo) & 2 (Causality & Zero-Saturation Tensors)...", flush=True)
    t1 = time.perf_counter()
    r1 = run_stage1_splits_audit(cfg)
    print(f"[Gate 1] PASS ({time.perf_counter() - t1:.1f}s) | {r1.summary_counts}", flush=True)
    t2 = time.perf_counter()
    r2 = run_stage2_causality_audit(cfg)
    print(f"[Gate 2] PASS ({time.perf_counter() - t2:.1f}s) | {r2.summary_counts}", flush=True)

    print("\n[Stage 3/6] Loading tensors & running Gate 3 (Intra-Sequence Causal Mask + Grad Check)...", flush=True)
    t3 = time.perf_counter()
    roundtrip_bps = 2.0 * (cfg.backtest.base_fee_bps_per_leg + cfg.backtest.base_slippage_bps_per_leg)
    token_ds, decision_ds, dfs, meta = load_processed_splits(
        cfg.data.processed_dir,
        return_clip_upper_train=cfg.loss.return_clip_upper_train_only,
        net_cost_bps_roundtrip=roundtrip_bps,
    )
    model = PostMigAnomalyTransformer(
        static_dim=meta["static_dim"],
        bar_dim=meta["bar_dim"],
        cfg=cfg.model,
    )
    r3 = run_stage3_model_audit(model, token_ds["train"], cfg)
    print(
        f"[Gate 3] PASS ({time.perf_counter() - t3:.1f}s) | "
        f"static_dim={meta['static_dim']}, bar_dim={meta['bar_dim']} | {r3.summary_counts}",
        flush=True,
    )

    print("\n[Stage 4/6] Training Baselines (Ridge/HistGBDT/Momentum) & Two-Phase Transformer...", flush=True)
    t4 = time.perf_counter()
    baselines = fit_and_predict_baselines(
        decision_ds["train"], decision_ds["val"], decision_ds["test"], seed=cfg.seed
    )
    run_res = train_transformer(
        model, token_ds["train"], token_ds["val"], token_ds["test"], cfg, fresh_start=args.fresh
    )
    print(
        f"[Train] Done in {time.perf_counter() - t4:.1f}s | device={run_res.device} | "
        f"resumed_from={run_res.resumed_from_epoch} | best_epoch={run_res.best_epoch} | "
        f"best_val_sup_loss={run_res.best_val_supervised_loss:.5f}",
        flush=True,
    )

    print("\n[Stage 5/6] Audit Gate 4 (Baseline Benchmark & Label-Permutation Placebo)...", flush=True)
    t5 = time.perf_counter()
    r4 = run_stage4_training_audit(run_res, baselines, cfg)
    print(f"[Gate 4] PASS ({time.perf_counter() - t5:.1f}s) | {r4.summary_counts}", flush=True)

    print("\n[Stage 6/6] Post-Migration Non-HFT Backtest & Audit Gate 5 (Cost Stress & Placebo)...", flush=True)
    t6 = time.perf_counter()
    horizon_min = int((cfg.data.horizon_bars * cfg.data.bar_seconds) // 60)
    cal_params, val_bt = calibrate_policy_on_validation(
        val_decisions_df=dfs["val"],
        val_pred_return=run_res.val_bundle.pred_return,
        val_pred_rug_prob=run_res.val_bundle.pred_rug_prob,
        val_anomaly_score=run_res.val_bundle.anomaly_score,
        cfg=cfg.backtest,
        horizon_minutes=horizon_min,
        train_anomaly_mean=run_res.train_anomaly_mean,
        train_anomaly_std=run_res.train_anomaly_std,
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
        max_pool_token_drain_ratio=cal_params["max_pool_token_drain_ratio"],
        anomaly_mean_train=cal_params["anomaly_mean_train"],
        anomaly_std_train=cal_params["anomaly_std_train"],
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
    print(f"[Gate 5] PASS ({time.perf_counter() - t6:.1f}s) | {r5.summary_counts}", flush=True)
    print(f"\n=== ALL AUDIT GATES PASSED | Total wall time: {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
