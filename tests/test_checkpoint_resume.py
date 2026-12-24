"""Tests for two-phase training, atomic resumable checkpointing & Drive backup mirroring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

from trat.config import ExperimentConfig, ModelConfig, TrainingConfig
from trat.data.dataset import PostMigrationTokenDataset
from trat.data.features import NUM_BAR_FEATURES, NUM_STATIC_FEATURES
from trat.models.transformer import PostMigAnomalyTransformer
from trat.training.engine import train_transformer


def _make_tiny_token_dataset(n: int = 24) -> PostMigrationTokenDataset:
    rng = np.random.default_rng(123)
    static = rng.normal(size=(n, NUM_STATIC_FEATURES)).astype(np.float32)
    bars = rng.normal(size=(n, 10, NUM_BAR_FEATURES)).astype(np.float32)
    has_act = (rng.random((n, 10)) > 0.25).astype(np.float32)
    bars[:, :, 0] = has_act
    t0 = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)
    df = pl.DataFrame(
        {
            "token_idx": list(range(n)),
            "decision_bar": [4] * n,
            "gross_log_ret": rng.normal(0.0, 0.2, size=n).tolist(),
            "gross_simple_ret": rng.normal(0.0, 0.2, size=n).tolist(),
            "is_rug": [0.0 if i % 2 == 0 else 1.0 for i in range(n)],
            "grad_block_time": [t0 + timedelta(minutes=i) for i in range(n)],
        }
    )
    return PostMigrationTokenDataset(
        static_scaled=static,
        bars_scaled=bars,
        has_activity_raw=has_act,
        token_indices=np.arange(n, dtype=np.int64),
        decisions_df=df,
    )


def test_two_phase_atomic_checkpoint_and_resume_across_sessions(tmp_path: Path) -> None:
    train_ds = _make_tiny_token_dataset(24)
    val_ds = _make_tiny_token_dataset(12)
    test_ds = _make_tiny_token_dataset(12)

    ckpt_dir = tmp_path / "local_ckpts"
    backup_dir = tmp_path / "drive_backup_ckpts"

    # Session 1: 2 pretrain epochs + 2 finetune epochs -> mirrors checkpoints to backup_dir
    cfg1 = ExperimentConfig(
        experiment_name="ckpt_test",
        seed=42,
        model=ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0, drop_path=0.0),
        training=TrainingConfig(
            device="cpu",
            pretrain_epochs=2,
            epochs=2,
            batch_size=8,
            early_stopping_patience=10,
            checkpoint_dir=str(ckpt_dir),
            backup_checkpoint_dir=str(backup_dir),
            checkpoint_every_epochs=1,
            backup_every_epochs=1,
            snapshot_every_epochs=2,
            resume_from="auto",
        ),
    )
    m1 = PostMigAnomalyTransformer(NUM_STATIC_FEATURES, NUM_BAR_FEATURES, cfg1.model)
    res1 = train_transformer(m1, train_ds, val_ds, test_ds, cfg1)
    assert res1.resumed_from_epoch == 0
    assert len(res1.pretrain_history) == 2
    assert len(res1.history) == 2
    assert (ckpt_dir / "pretrained_backbone.pt").exists()
    assert (ckpt_dir / "latest_checkpoint.pt").exists()
    assert (backup_dir / "latest_checkpoint.pt").exists()
    assert (backup_dir / "best_model.pt").exists()
    assert (backup_dir / "epoch_002.pt").exists()

    # Simulate Colab disconnect: wipe local_ckpts completely, keep ONLY Drive backup_dir!
    for f in ckpt_dir.glob("*"):
        f.unlink()
    assert not (ckpt_dir / "latest_checkpoint.pt").exists()

    # Session 2: run up to 4 finetune epochs -> MUST skip Phase A and auto-resume Phase B at epoch 2!
    cfg2 = cfg1.model_copy(deep=True)
    cfg2.training.epochs = 4
    m2 = PostMigAnomalyTransformer(NUM_STATIC_FEATURES, NUM_BAR_FEATURES, cfg2.model)
    res2 = train_transformer(m2, train_ds, val_ds, test_ds, cfg2)
    assert res2.resumed_from_epoch == 2
    assert len(res2.history) == 4
    assert res2.history[-1]["epoch"] == 4
    assert (ckpt_dir / "best_model.pt").exists()
