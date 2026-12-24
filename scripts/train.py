#!/usr/bin/env python3
"""Train PostMigAnomalyTransformer (Phase A Pre-Training + Phase B Fine-Tuning) & Baselines + Gates 3-4."""

from __future__ import annotations

import argparse
import json

from trat.audit.stage3_model import run_stage3_model_audit
from trat.audit.stage4_training import run_stage4_training_audit
from trat.config import load_config
from trat.data.dataset import load_processed_splits
from trat.models.baselines import fit_and_predict_baselines
from trat.models.transformer import PostMigAnomalyTransformer
from trat.training.engine import seed_everything, train_transformer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PostMigAnomalyTransformer with Audit Gates 3-4")
    parser.add_argument("--config", type=str, default="configs/local_m3_dev.yaml")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and start from scratch")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    roundtrip_bps = 2.0 * (cfg.backtest.base_fee_bps_per_leg + cfg.backtest.base_slippage_bps_per_leg)
    token_ds, decision_ds, _, meta = load_processed_splits(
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
    print(f"[Gate 3] PASS | {r3.summary_counts}")

    baselines = fit_and_predict_baselines(
        decision_ds["train"], decision_ds["val"], decision_ds["test"], seed=cfg.seed
    )
    run_res = train_transformer(
        model, token_ds["train"], token_ds["val"], token_ds["test"], cfg, fresh_start=args.fresh
    )
    print(
        f"[Train] Finished on {run_res.device} | resumed_from={run_res.resumed_from_epoch} | "
        f"best_epoch={run_res.best_epoch} | best_val_sup_loss={run_res.best_val_supervised_loss:.5f}"
    )
    print("[Val Metrics]", json.dumps(run_res.val_bundle.metrics, indent=2))
    print("[Test Metrics]", json.dumps(run_res.test_bundle.metrics, indent=2))

    r4 = run_stage4_training_audit(run_res, baselines, cfg)
    print(f"[Gate 4] PASS | {r4.summary_counts}")


if __name__ == "__main__":
    main()
