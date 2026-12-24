"""Typed, validated configuration loader with hard scientific invariants."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


class ProvenanceConfig(BaseModel):
    raw_dataset_link: str = "data/raw/Pumpfun_v2_dataset"
    expected_dataset_dirname: str = "Pumpfun_v2_dataset"
    require_symlink: bool = True
    allow_external_paths: bool = False


class DataConfig(BaseModel):
    bar_seconds: int = Field(60, ge=30, description="Non-HFT bar granularity (>= 30s).")
    min_obs_bars: int = Field(5, ge=2, description="Minimum post-migration bars before any decision.")
    max_obs_bars: int = Field(45, ge=5)
    decision_stride_bars: int = Field(5, ge=1)
    horizon_bars: int = Field(30, ge=5, description="Non-HFT forward holding horizon in bars.")
    execution_delay_seconds: int = Field(15, ge=5, description="Strict non-HFT execution latency buffer.")
    execution_window_seconds: int = Field(60, ge=10)
    min_cum_sol_volume: float = Field(5.0, ge=0.0)
    min_cum_swaps: int = Field(10, ge=1)
    min_recent_5m_swaps: int = Field(
        1,
        ge=0,
        description="Strictly causal past-5m activity filter (replaces non-causal future e_mask drop).",
    )
    min_swap_sol_vol: float = Field(
        0.005,
        ge=1e-6,
        description="Anti-dust filter removing ping/spam swaps below this SOL size.",
    )
    max_tokens_per_run: int | None = None
    shard_slice_start: int = Field(1, ge=0)
    shard_slice_end: int | None = None
    processed_dir: str = "data/processed/base"
    train_ratio: float = Field(0.65, gt=0.0, lt=1.0)
    val_ratio: float = Field(0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(0.20, gt=0.0, lt=1.0)
    embargo_minutes: int = Field(120, ge=30)
    rug_drawdown_threshold: float = Field(-0.50, lt=0.0, gt=-1.0)

    @model_validator(mode="after")
    def _validate_invariants(self) -> DataConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        if self.max_obs_bars <= self.min_obs_bars:
            raise ValueError("max_obs_bars must be strictly greater than min_obs_bars")
        min_required_embargo = int(
            (
                (self.max_obs_bars + self.horizon_bars) * self.bar_seconds
                + self.execution_delay_seconds
                + self.execution_window_seconds
            )
            // 60
        ) + 1
        if self.embargo_minutes < min_required_embargo:
            raise ValueError(
                f"embargo_minutes ({self.embargo_minutes}) must be >= {min_required_embargo} "
                "to prevent forward label overlap across temporal splits."
            )
        return self


class ModelConfig(BaseModel):
    d_model: int = Field(128, ge=32)
    n_heads: int = Field(4, ge=1)
    n_layers: int = Field(4, ge=1)
    d_ff: int = Field(384, ge=64)
    dropout: float = Field(0.20, ge=0.0, lt=0.8)
    drop_path: float = Field(0.05, ge=0.0, lt=0.5)
    anomaly_latent_dim: int = Field(32, ge=8)
    use_rope: bool = True
    use_qk_norm: bool = True
    use_anomaly_gating: bool = True
    student_t_df: float = Field(4.0, ge=2.1, le=30.0)

    @model_validator(mode="after")
    def _validate_heads(self) -> ModelConfig:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE compatibility")
        return self


class LossConfig(BaseModel):
    w_anomaly_nll: float = Field(0.20, ge=0.0)
    w_return_ev: float = Field(1.00, ge=0.0)
    w_quantile: float = Field(0.50, ge=0.0)
    w_win_bce: float = Field(0.40, ge=0.0)
    w_rug_bce: float = Field(0.60, ge=0.0)
    ev_huber_delta: float = Field(1.0, gt=0.0, description="Wide delta so -100% rugs retain full gradient.")
    downside_error_weight: float = Field(
        1.5,
        ge=1.0,
        description="Extra penalty when model over-predicts return on losing/rug trades.",
    )
    return_clip_upper_train_only: float = Field(
        3.0,
        gt=0.5,
        description="Winsorize extreme upside simple returns on train only (never clip -1.0 downside!).",
    )
    use_rug_pos_weight: bool = True


class TrainingConfig(BaseModel):
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    pretrain_epochs: int = Field(10, ge=0, description="Phase A self-supervised pre-training epochs.")
    pretrain_lr: float = Field(5e-4, gt=0.0)
    epochs: int = Field(25, ge=1, description="Phase B supervised fine-tuning epochs.")
    backbone_lr_mult: float = Field(0.35, gt=0.0, le=1.0)
    batch_size: int = Field(64, ge=4, description="Tokens per batch (each token carries all its bars & decisions).")
    grad_accum_steps: int = Field(1, ge=1)
    lr: float = Field(3e-4, gt=0.0)
    weight_decay: float = Field(2.0e-2, ge=0.0)
    grad_clip_norm: float = Field(1.0, gt=0.0)
    warmup_ratio: float = Field(0.10, ge=0.0, lt=0.5)
    early_stopping_patience: int = Field(6, ge=1)
    ema_decay: float = Field(0.995, ge=0.0, lt=1.0)
    use_torch_compile: bool = False
    gpu_resident_data: bool = True
    num_workers: int = Field(0, ge=0)
    checkpoint_dir: str = "experiments/base"
    backup_checkpoint_dir: str | None = None
    checkpoint_every_epochs: int = Field(1, ge=1)
    backup_every_epochs: int = Field(5, ge=1)
    snapshot_every_epochs: int = Field(5, ge=1)
    keep_last_k_snapshots: int = Field(3, ge=1)
    resume_from: str | None = "auto"  # "auto" | explicit .pt path | null
    mps_empty_cache_every_epoch: bool = True
    epoch_cooldown_seconds: float = Field(0.0, ge=0.0, le=60.0)


class BacktestConfig(BaseModel):
    long_only: bool = True
    post_migration_only: bool = True
    min_holding_minutes: int = Field(30, ge=5)
    trade_size_sol: float = Field(0.5, gt=0.0)
    base_fee_bps_per_leg: float = Field(30.0, ge=0.0)
    base_slippage_bps_per_leg: float = Field(35.0, ge=0.0)
    impact_coeff_bps: float = Field(120.0, ge=0.0)
    priority_fee_sol_roundtrip: float = Field(0.002, ge=0.0)
    max_concurrent_positions: int = Field(5, ge=1)
    min_expected_net_return: float = 0.02
    max_rug_prob: float = Field(0.25, gt=0.0, le=1.0)
    min_anomaly_zscore: float = -999.0
    max_pool_token_drain_ratio: float = Field(
        0.80,
        gt=0.0,
        le=1.0,
        description="Causal anti-rug-farm guard: skip pools where >=80% of LP tokens were already sniped.",
    )
    max_trades_per_hour: int = Field(6, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_policy_invariants(self) -> BacktestConfig:
        if not self.post_migration_only:
            raise ValueError("Research invariant violated: post_migration_only MUST be true.")
        if not self.long_only:
            raise ValueError("Research invariant violated: PumpSwap spot execution MUST be long_only.")
        return self


class AuditConfig(BaseModel):
    reports_dir: str = "audits/reports"
    strict_mode: bool = True
    causality_sample_tokens: int = Field(25, ge=5)
    placebo_permutations: int = Field(200, ge=50)
    max_allowed_feature_saturation: float = Field(0.05, gt=0.0, le=1.0)


class ExperimentConfig(BaseModel):
    experiment_name: str = "trat_base"
    seed: int = 42
    provenance: ProvenanceConfig = Field(default_factory=ProvenanceConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    audit: AuditConfig = Field(default_factory=AuditConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load YAML config with optional `extends` inheritance."""
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    if "extends" in raw:
        parent_rel = raw.pop("extends")
        parent_path = (cfg_path.parent / parent_rel).resolve()
        with parent_path.open("r", encoding="utf-8") as pf:
            parent_raw: dict[str, Any] = yaml.safe_load(pf) or {}
        raw = _deep_merge(parent_raw, raw)

    return ExperimentConfig.model_validate(raw)
