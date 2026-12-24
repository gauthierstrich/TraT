"""Two-Phase Device-Agnostic Trainer (Self-Supervised Pre-Training + Risk-Aware Fine-Tuning).

Optimized for both Apple Silicon M3 (16 GB RAM, MPS) and Google Colab NVIDIA L4 / A100:
  - Token-level batching (1 forward pass per token -> 5x-9x fewer FLOPs, zero early-bar NLL bias)
  - Zero-overhead GPU/MPS-resident TensorBatcher (saturates A100/L4 GPUs)
  - Hardware FlashAttention/SDPA + fused RMSNorm + QK-Norm + TF32 + optional torch.compile (CUDA)
  - Selective 2D-only AdamW weight decay + fused CUDA AdamW + differential backbone LR
  - EMA weight averaging + pure-supervised early stopping + atomic resumable checkpoints.
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import random
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from trat.config import ExperimentConfig
from trat.data.dataset import PostMigrationTokenDataset, TensorBatcher
from trat.models.losses import compute_finetune_loss, compute_pretrain_loss
from trat.models.transformer import PostMigAnomalyTransformer
from trat.training.metrics import compute_prediction_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _configure_backend_speedups(device: torch.device) -> None:
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def _unwrap_model(model: torch.nn.Module) -> PostMigAnomalyTransformer:
    return getattr(model, "_orig_mod", model)  # type: ignore[return-value]


class ModelEMA:
    """Exponential Moving Average of model parameters for lower-variance financial generalization."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        if self.decay <= 0.0:
            return
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone().float()
            elif v.is_floating_point():
                self.shadow[k].lerp_(v.detach().float(), 1.0 - eff_decay)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.num_updates = int(state.get("num_updates", 0))
        self.shadow = {k: v.to(device=device) for k, v in state["shadow"].items()}

    @contextlib.contextmanager
    def apply_to(self, model: torch.nn.Module) -> Iterator[None]:
        if self.decay <= 0.0 or self.num_updates == 0:
            yield
            return
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        try:
            cast_shadow = {
                k: self.shadow[k].to(device=v.device, dtype=v.dtype) if k in self.shadow else v
                for k, v in backup.items()
            }
            model.load_state_dict(cast_shadow, strict=True)
            yield
        finally:
            model.load_state_dict(backup, strict=True)


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None, device: torch.device) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _atomic_torch_save(
    payload: dict[str, Any],
    target_path: Path,
    backup_dir: Path | None = None,
) -> None:
    """Write checkpoint atomically via .tmp + os.replace so disconnects never corrupt files."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)

    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        b_target = backup_dir / target_path.name
        b_tmp = b_target.with_suffix(b_target.suffix + ".tmp")
        shutil.copy2(target_path, b_tmp)
        os.replace(b_tmp, b_target)


def _prune_old_snapshots(
    ckpt_dir: Path,
    keep_last_k: int,
    backup_dir: Path | None = None,
) -> None:
    for directory in [ckpt_dir] + ([backup_dir] if backup_dir is not None else []):
        if not directory.exists():
            continue
        snaps = sorted(directory.glob("epoch_*.pt"))
        if len(snaps) > keep_last_k:
            for old in snaps[: len(snaps) - keep_last_k]:
                old.unlink(missing_ok=True)


def _resolve_resume_checkpoint(
    resume_from: str | None,
    ckpt_dir: Path,
    backup_dir: Path | None,
) -> Path | None:
    if not resume_from:
        return None
    if resume_from == "auto":
        local_latest = ckpt_dir / "latest_checkpoint.pt"
        if local_latest.exists():
            return local_latest
        if backup_dir is not None:
            backup_latest = backup_dir / "latest_checkpoint.pt"
            if backup_latest.exists():
                return backup_latest
        return None
    explicit = Path(resume_from)
    if not explicit.exists():
        raise FileNotFoundError(f"Requested resume checkpoint does not exist: {explicit}")
    return explicit


def _make_adamw(param_groups: list[dict[str, object]], device: torch.device) -> torch.optim.AdamW:
    use_fused = device.type == "cuda"
    try:
        return torch.optim.AdamW(param_groups, fused=use_fused)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(param_groups)


def _cosine_warmup_lambda(step: int, warmup_steps: int, total_steps: int, min_mult: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _amp_settings(device: torch.device, precision: str) -> tuple[bool, torch.dtype, bool]:
    """Return (use_amp, amp_dtype, use_grad_scaler) cleanly across CUDA, MPS, and CPU."""
    if precision == "bf16" and device.type in ("cuda", "mps"):
        return True, torch.bfloat16, False
    if precision == "fp16" and device.type == "cuda":
        return True, torch.float16, True
    if precision == "fp16" and device.type == "mps":
        return True, torch.float16, False
    return False, torch.float32, False


@dataclass
class PredictionBundle:
    pred_return: np.ndarray
    pred_quantiles: np.ndarray
    pred_win_prob: np.ndarray
    pred_rug_prob: np.ndarray
    anomaly_score: np.ndarray
    true_return_raw: np.ndarray        # unclipped net simple return
    true_log_ret_raw: np.ndarray       # unclipped net log return
    true_win: np.ndarray
    true_rug: np.ndarray
    metrics: dict[str, Any]
    loss_components: dict[str, float]


@dataclass
class TrainingRunResult:
    device: str
    best_epoch: int
    best_val_supervised_loss: float
    checkpoint_path: Path
    latest_checkpoint_path: Path
    pretrained_checkpoint_path: Path | None
    resumed_from_epoch: int
    pretrain_history: list[dict[str, Any]]
    history: list[dict[str, Any]]
    train_anomaly_mean: float
    train_anomaly_std: float
    val_bundle: PredictionBundle
    test_bundle: PredictionBundle


@torch.no_grad()
def evaluate_pretrain(
    model: torch.nn.Module,
    batcher: TensorBatcher,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    raw = _unwrap_model(model)
    use_amp, amp_dtype, _ = _amp_settings(device, cfg.training.precision)
    sums: dict[str, float] = {}
    n_batches = 0
    for batch in batcher:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            seq_out = model(batch["static_x"], batch["bars_x"], has_activity=batch["has_activity"])
            _, comps = compute_pretrain_loss(
                seq_out,
                batch["bars_x"],
                batch["has_activity"],
                anom_idx=raw.anom_idx,
                student_t_df=cfg.model.student_t_df,
            )
        for k, v in comps.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1
    return {k: round(v / max(n_batches, 1), 6) for k, v in sums.items()}


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    batcher: TensorBatcher,
    ds: PostMigrationTokenDataset,
    cfg: ExperimentConfig,
    device: torch.device,
    rug_pos_weight: float = 1.0,
    win_pos_weight: float = 1.0,
) -> PredictionBundle:
    """Evaluate token-level model and scatter predictions back to exact `decisions_df` row order."""
    model.eval()
    raw = _unwrap_model(model)
    use_amp, amp_dtype, _ = _amp_settings(device, cfg.training.precision)

    n_dec = ds.num_decisions
    pred_ret = np.zeros(n_dec, dtype=np.float32)
    pred_quant = np.zeros((n_dec, 3), dtype=np.float32)
    pred_win_p = np.zeros(n_dec, dtype=np.float32)
    pred_rug_p = np.zeros(n_dec, dtype=np.float32)
    anom = np.zeros(n_dec, dtype=np.float32)
    t_ret_raw = np.zeros(n_dec, dtype=np.float32)
    t_log_raw = np.zeros(n_dec, dtype=np.float32)
    t_win_np = np.zeros(n_dec, dtype=np.float32)
    t_rug_np = np.zeros(n_dec, dtype=np.float32)
    tok_ids_out = np.zeros(n_dec, dtype=np.int64)
    dec_bars_out = np.zeros(n_dec, dtype=np.int64)
    visited = np.zeros(n_dec, dtype=np.bool_)

    loss_sums: dict[str, float] = {}
    n_batches = 0
    tok_cursor = 0

    for batch in batcher:
        bsz = int(batch["static_x"].shape[0])
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            seq_out = model(batch["static_x"], batch["bars_x"], has_activity=batch["has_activity"])
            _, _, comps = compute_finetune_loss(
                seq_out=seq_out,
                bars_x=batch["bars_x"],
                has_activity=batch["has_activity"],
                dec_mask=batch["dec_mask"],
                target_simple_ret=batch["target_simple_ret"],
                target_win=batch["target_win"],
                target_rug=batch["target_rug"],
                dec_weight=batch["dec_weight"],
                anom_idx=raw.anom_idx,
                cfg=cfg.loss,
                student_t_df=cfg.model.student_t_df,
                rug_pos_weight=rug_pos_weight,
                win_pos_weight=win_pos_weight,
            )

        for k, v in comps.items():
            loss_sums[k] = loss_sums.get(k, 0.0) + v
        n_batches += 1

        mask_cpu = batch["dec_mask"].detach().cpu().numpy()
        if np.any(mask_cpu):
            r_idx = batch["dec_row_idx"].detach().cpu().numpy()[mask_cpu]
            pr = seq_out.pred_return.float().detach().cpu().numpy()[mask_cpu]
            pq = seq_out.pred_quantiles.float().detach().cpu().numpy()[mask_cpu]
            pw = torch.sigmoid(seq_out.pred_win_logit).float().detach().cpu().numpy()[mask_cpu]
            pg = torch.sigmoid(seq_out.pred_rug_logit).float().detach().cpu().numpy()[mask_cpu]
            an = seq_out.anomaly_score.float().detach().cpu().numpy()[mask_cpu]
            tr = batch["target_simple_ret_raw"].detach().cpu().numpy()[mask_cpu]
            tl = batch["target_log_ret_raw"].detach().cpu().numpy()[mask_cpu]
            tw = batch["target_win"].detach().cpu().numpy()[mask_cpu]
            tg = batch["target_rug"].detach().cpu().numpy()[mask_cpu]

            loc_tok, loc_bar = np.where(mask_cpu)
            pred_ret[r_idx] = pr
            pred_quant[r_idx] = pq
            pred_win_p[r_idx] = pw
            pred_rug_p[r_idx] = pg
            anom[r_idx] = an
            t_ret_raw[r_idx] = tr
            t_log_raw[r_idx] = tl
            t_win_np[r_idx] = tw
            t_rug_np[r_idx] = tg
            tok_ids_out[r_idx] = tok_cursor + loc_tok
            dec_bars_out[r_idx] = loc_bar
            visited[r_idx] = True

        tok_cursor += bsz

    if n_dec > 0 and not bool(np.all(visited)):
        missing = int(np.sum(~visited))
        raise RuntimeError(f"Decision alignment error during evaluation: {missing}/{n_dec} rows unvisited.")

    avg_losses = {k: round(v / max(n_batches, 1), 6) for k, v in loss_sums.items()}
    metrics = compute_prediction_metrics(
        pred_return=pred_ret,
        pred_win_prob=pred_win_p,
        pred_rug_prob=pred_rug_p,
        anomaly_score=anom,
        true_simple_ret_raw=t_ret_raw,
        true_win=t_win_np,
        true_rug=t_rug_np,
        pred_quantiles=pred_quant,
        token_ids=tok_ids_out,
        decision_bars=dec_bars_out,
    )
    return PredictionBundle(
        pred_return=pred_ret,
        pred_quantiles=pred_quant,
        pred_win_prob=pred_win_p,
        pred_rug_prob=pred_rug_p,
        anomaly_score=anom,
        true_return_raw=t_ret_raw,
        true_log_ret_raw=t_log_raw,
        true_win=t_win_np,
        true_rug=t_rug_np,
        metrics=metrics,
        loss_components=avg_losses,
    )


def _fmt_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m:02d}m{s:02d}s"


def _device_memory_str(dev: torch.device) -> str:
    if dev.type == "cuda" and torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated(dev) / (1024.0 ** 3)
        resv = torch.cuda.memory_reserved(dev) / (1024.0 ** 3)
        return f"{alloc:.2f}/{resv:.2f}GB VRAM"
    if dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        alloc = torch.mps.current_allocated_memory() / (1024.0 ** 3)
        return f"{alloc:.2f}GB MPS"
    return "CPU"


def train_transformer(
    model: PostMigAnomalyTransformer,
    train_ds: PostMigrationTokenDataset,
    val_ds: PostMigrationTokenDataset,
    test_ds: PostMigrationTokenDataset,
    cfg: ExperimentConfig,
    fresh_start: bool = False,
) -> TrainingRunResult:
    """Run Phase A (Self-Supervised Pre-Training) + Phase B (Risk-Aware Fine-Tuning) with atomic checkpoints."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.training.device)
    _configure_backend_speedups(device)

    raw_model = model.to(device)
    active_model: torch.nn.Module = raw_model
    if cfg.training.use_torch_compile and device.type == "cuda":
        active_model = torch.compile(raw_model)

    use_amp, amp_dtype, use_scaler = _amp_settings(device, cfg.training.precision)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(cfg.training.backup_checkpoint_dir) if cfg.training.backup_checkpoint_dir else None
    pretrain_ckpt = ckpt_dir / "pretrained_backbone.pt"
    best_ckpt = ckpt_dir / "best_model.pt"
    latest_ckpt = ckpt_dir / "latest_checkpoint.pt"

    # Build GPU/MPS-resident token batchers (zero Python DataLoader overhead!)
    pretrain_tr_batcher = TensorBatcher(
        train_ds,
        batch_size=cfg.training.batch_size,
        device=device,
        shuffle=True,
        only_with_decisions=False,
        gpu_resident=cfg.training.gpu_resident_data,
    )
    pretrain_va_batcher = TensorBatcher(
        val_ds,
        batch_size=cfg.training.batch_size,
        device=device,
        shuffle=False,
        only_with_decisions=False,
        gpu_resident=cfg.training.gpu_resident_data,
    )
    ft_tr_batcher = TensorBatcher(
        train_ds,
        batch_size=cfg.training.batch_size,
        device=device,
        shuffle=True,
        only_with_decisions=True,
        gpu_resident=cfg.training.gpu_resident_data,
    )
    ft_tr_eval_batcher = TensorBatcher(
        train_ds,
        batch_size=cfg.training.batch_size,
        device=device,
        shuffle=False,
        only_with_decisions=False,
        gpu_resident=cfg.training.gpu_resident_data,
    )
    ft_va_batcher = TensorBatcher(
        val_ds,
        batch_size=cfg.training.batch_size,
        device=device,
        shuffle=False,
        only_with_decisions=False,
        gpu_resident=cfg.training.gpu_resident_data,
    )
    ft_te_batcher = TensorBatcher(
        test_ds,
        batch_size=cfg.training.batch_size,
        device=device,
        shuffle=False,
        only_with_decisions=False,
        gpu_resident=cfg.training.gpu_resident_data,
    )

    resume_spec = None if fresh_start else cfg.training.resume_from
    resume_path = _resolve_resume_checkpoint(resume_spec, ckpt_dir, backup_dir)

    # =========================================================================
    # PHASE A: Self-Supervised Causal Pre-Training (100% of Train Tokens)
    # =========================================================================
    pretrain_history: list[dict[str, Any]] = []
    pretrained_used_path: Path | None = None

    if resume_path is None and cfg.training.pretrain_epochs > 0:
        pt_groups = raw_model.build_optimizer_param_groups(
            lr=cfg.training.pretrain_lr,
            weight_decay=cfg.training.weight_decay,
            backbone_lr_mult=1.0,
        )
        pt_opt = _make_adamw(pt_groups, device)
        pt_steps_per_ep = max(1, math.ceil(len(pretrain_tr_batcher) / cfg.training.grad_accum_steps))
        pt_total_steps = max(1, cfg.training.pretrain_epochs * pt_steps_per_ep)
        pt_warmup = int(pt_total_steps * cfg.training.warmup_ratio)
        pt_sched = torch.optim.lr_scheduler.LambdaLR(
            pt_opt, lambda s: _cosine_warmup_lambda(s, pt_warmup, pt_total_steps)
        )

        best_pt_val = float("inf")
        t_pt_start = time.perf_counter()
        print(
            f"[Phase A: Pre-Training] {cfg.training.pretrain_epochs} epochs on "
            f"{pretrain_tr_batcher.num_samples:,} tokens ({device}, precision={cfg.training.precision}, "
            f"resident={pretrain_tr_batcher._resident_on_device})",
            flush=True,
        )

        for ep in range(1, cfg.training.pretrain_epochs + 1):
            t_ep = time.perf_counter()
            active_model.train()
            pt_opt.zero_grad(set_to_none=True)
            pt_loss_sum = 0.0
            n_b = 0
            n_total_b = len(pretrain_tr_batcher)
            accum_cnt = 0

            for step_i, batch in enumerate(pretrain_tr_batcher, start=1):
                remaining = n_total_b - (step_i - 1 - accum_cnt)
                denom = min(cfg.training.grad_accum_steps, remaining)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    seq_out = active_model(
                        batch["static_x"], batch["bars_x"], has_activity=batch["has_activity"]
                    )
                    loss, comps = compute_pretrain_loss(
                        seq_out,
                        batch["bars_x"],
                        batch["has_activity"],
                        anom_idx=raw_model.anom_idx,
                        student_t_df=cfg.model.student_t_df,
                    )
                    scaled_loss = loss / float(max(denom, 1))

                grad_scaler.scale(scaled_loss).backward()
                accum_cnt += 1

                if accum_cnt == denom or step_i == n_total_b:
                    grad_scaler.unscale_(pt_opt)
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.training.grad_clip_norm)
                    grad_scaler.step(pt_opt)
                    grad_scaler.update()
                    pt_opt.zero_grad(set_to_none=True)
                    pt_sched.step()
                    accum_cnt = 0

                pt_loss_sum += comps["pretrain_total"]
                n_b += 1

            va_pt = evaluate_pretrain(active_model, pretrain_va_batcher, cfg, device)
            dt_ep = time.perf_counter() - t_ep
            improved_pt = va_pt["pretrain_total"] < best_pt_val
            if improved_pt:
                best_pt_val = va_pt["pretrain_total"]
                _atomic_torch_save(
                    {
                        "pretrain_epoch": ep,
                        "val_pretrain_loss": best_pt_val,
                        "model_state_dict": raw_model.state_dict(),
                    },
                    pretrain_ckpt,
                    backup_dir=backup_dir,
                )
            rec = {
                "epoch": ep,
                "train_pretrain_loss": round(pt_loss_sum / max(n_b, 1), 6),
                "val_pretrain_loss": va_pt["pretrain_total"],
                "val_act_bce": va_pt["pretrain_act_bce"],
                "val_student_t_nll": va_pt["pretrain_student_t_nll"],
                "epoch_seconds": round(dt_ep, 2),
            }
            pretrain_history.append(rec)
            star = "*" if improved_pt else " "
            print(
                f"  [Pretrain {ep:02d}/{cfg.training.pretrain_epochs:02d}]{star} "
                f"tr={rec['train_pretrain_loss']:.4f} | va={rec['val_pretrain_loss']:.4f} "
                f"(act={rec['val_act_bce']:.4f}, t_nll={rec['val_student_t_nll']:.4f}) | "
                f"{dt_ep:.2f}s | {_device_memory_str(device)}",
                flush=True,
            )

        if pretrain_ckpt.exists():
            pt_state = torch.load(pretrain_ckpt, map_location=device, weights_only=False)
            raw_model.load_state_dict(pt_state["model_state_dict"])
            pretrained_used_path = pretrain_ckpt
            print(
                f"[Phase A Done] Loaded best pre-trained backbone (val_nll={best_pt_val:.4f}) "
                f"in {time.perf_counter() - t_pt_start:.1f}s",
                flush=True,
            )

    # =========================================================================
    # PHASE B: Supervised Risk-Aware Fine-Tuning (EV + Quantiles + Win + Rug)
    # =========================================================================
    ft_groups = raw_model.build_optimizer_param_groups(
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        backbone_lr_mult=cfg.training.backbone_lr_mult if cfg.training.pretrain_epochs > 0 else 1.0,
    )
    optimizer = _make_adamw(ft_groups, device)

    steps_per_ep = max(1, math.ceil(max(len(ft_tr_batcher), 1) / cfg.training.grad_accum_steps))
    total_steps = max(1, cfg.training.epochs * steps_per_ep)
    warmup_steps = int(total_steps * cfg.training.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: _cosine_warmup_lambda(s, warmup_steps, total_steps)
    )

    ema = ModelEMA(raw_model, decay=cfg.training.ema_decay)

    best_val_sup_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    resumed_from_epoch = 0

    if resume_path is not None:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if "grad_scaler_state_dict" in state and state["grad_scaler_state_dict"]:
            grad_scaler.load_state_dict(state["grad_scaler_state_dict"])
        if "ema_state_dict" in state and state["ema_state_dict"]:
            ema.load_state_dict(state["ema_state_dict"], device=device)
        best_val_sup_loss = float(
            state.get("best_val_supervised_loss", state.get("best_val_loss", float("inf")))
        )
        best_epoch = int(state.get("best_epoch", 0))
        patience_counter = int(state.get("patience_counter", 0))
        pretrain_history = list(state.get("pretrain_history", pretrain_history))
        history = list(state.get("history", []))
        resumed_from_epoch = int(state.get("epoch", 0))
        start_epoch = resumed_from_epoch + 1
        _restore_rng_state(state.get("rng_state"), device)
        print(
            f"[Checkpoint] Resumed from {resume_path} at epoch {resumed_from_epoch} "
            f"(best_epoch={best_epoch}, best_val_sup_loss={best_val_sup_loss:.5f})",
            flush=True,
        )

    def _build_full_state(cur_epoch: int) -> dict[str, Any]:
        return {
            "epoch": cur_epoch,
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "grad_scaler_state_dict": grad_scaler.state_dict(),
            "best_val_supervised_loss": best_val_sup_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "pretrain_history": pretrain_history,
            "history": history,
            "rng_state": _capture_rng_state(device),
            "config": cfg.model_dump(),
        }

    rug_pw = train_ds.rug_pos_weight if cfg.loss.use_rug_pos_weight else 1.0
    win_pw = 1.0

    try:
        t_train_start = time.perf_counter()
        epochs_completed_this_run = 0

        for epoch in range(start_epoch, cfg.training.epochs + 1):
            t_ep = time.perf_counter()
            active_model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss_sum = 0.0
            train_sup_sum = 0.0
            n_batches = 0
            tokens_seen = 0
            n_total_b = len(ft_tr_batcher)
            accum_cnt = 0

            batch_bar = tqdm(
                ft_tr_batcher,
                desc=f"Epoch {epoch:02d}/{cfg.training.epochs:02d}",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
            )

            for step_i, batch in enumerate(batch_bar, start=1):
                remaining = n_total_b - (step_i - 1 - accum_cnt)
                denom = min(cfg.training.grad_accum_steps, remaining)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    seq_out = active_model(
                        batch["static_x"], batch["bars_x"], has_activity=batch["has_activity"]
                    )
                    loss, _, comps = compute_finetune_loss(
                        seq_out=seq_out,
                        bars_x=batch["bars_x"],
                        has_activity=batch["has_activity"],
                        dec_mask=batch["dec_mask"],
                        target_simple_ret=batch["target_simple_ret"],
                        target_win=batch["target_win"],
                        target_rug=batch["target_rug"],
                        dec_weight=batch["dec_weight"],
                        anom_idx=raw_model.anom_idx,
                        cfg=cfg.loss,
                        student_t_df=cfg.model.student_t_df,
                        rug_pos_weight=rug_pw,
                        win_pos_weight=win_pw,
                    )
                    scaled_loss = loss / float(max(denom, 1))

                grad_scaler.scale(scaled_loss).backward()
                accum_cnt += 1

                if accum_cnt == denom or step_i == n_total_b:
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        raw_model.parameters(), cfg.training.grad_clip_norm
                    )
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    ema.update(raw_model)
                    accum_cnt = 0

                train_loss_sum += comps["loss_total"]
                train_sup_sum += comps["loss_supervised"]
                n_batches += 1
                tokens_seen += int(batch["static_x"].shape[0])
                ep_dt = max(time.perf_counter() - t_ep, 1e-6)
                if step_i == 1 or step_i % 5 == 0 or step_i == n_total_b:
                    batch_bar.set_postfix(
                        sup=f"{train_sup_sum / n_batches:.4f}",
                        tps=f"{tokens_seen / ep_dt:.0f}tok/s",
                        mem=_device_memory_str(device),
                    )
            batch_bar.close()

            # Evaluate with EMA weights on pure validation supervised loss!
            with ema.apply_to(raw_model):
                val_bundle = evaluate_model(
                    active_model,
                    ft_va_batcher,
                    val_ds,
                    cfg,
                    device,
                    rug_pos_weight=rug_pw,
                    win_pos_weight=win_pw,
                )

            val_sup_loss = val_bundle.loss_components["loss_supervised"]
            val_tot_loss = val_bundle.loss_components["loss_total"]
            elapsed = time.perf_counter() - t_ep
            epochs_completed_this_run += 1
            avg_ep_sec = (time.perf_counter() - t_train_start) / epochs_completed_this_run
            rem_epochs = max(0, cfg.training.epochs - epoch)
            eta_str = _fmt_eta(rem_epochs * avg_ep_sec)
            tps = tokens_seen / max(elapsed, 1e-6)

            epoch_rec = {
                "epoch": epoch,
                "train_loss": round(train_loss_sum / max(n_batches, 1), 6),
                "train_supervised_loss": round(train_sup_sum / max(n_batches, 1), 6),
                "val_loss": val_tot_loss,
                "val_supervised_loss": val_sup_loss,
                "val_spearman_ic": val_bundle.metrics["spearman_ic"],
                "val_token_ic": val_bundle.metrics["token_level_spearman_ic"],
                "val_win_auc": val_bundle.metrics["win_roc_auc"],
                "val_rug_auc": val_bundle.metrics["rug_roc_auc"],
                "lr": float(optimizer.param_groups[-1]["lr"]),
                "epoch_seconds": round(elapsed, 2),
                "tokens_per_sec": round(tps, 1),
            }
            history.append(epoch_rec)

            improved = val_sup_loss < best_val_sup_loss
            if improved:
                best_val_sup_loss = val_sup_loss
                best_epoch = epoch
                patience_counter = 0
                with ema.apply_to(raw_model):
                    _atomic_torch_save(_build_full_state(epoch), best_ckpt, backup_dir=backup_dir)
            else:
                patience_counter += 1

            star = "*" if improved else " "
            print(
                f"[Epoch {epoch:02d}/{cfg.training.epochs:02d}]{star} "
                f"tr_sup={epoch_rec['train_supervised_loss']:.4f} | va_sup={val_sup_loss:.4f} | "
                f"ic={val_bundle.metrics['spearman_ic']:+.4f} (tok={val_bundle.metrics['token_level_spearman_ic']:+.4f}) | "
                f"win={val_bundle.metrics['win_roc_auc']:.3f} | rug={val_bundle.metrics['rug_roc_auc']:.3f} | "
                f"{tps:.0f} tok/s | {elapsed:.2f}s/ep | ETA={eta_str} | {_device_memory_str(device)}",
                flush=True,
            )

            should_stop = patience_counter >= cfg.training.early_stopping_patience
            if epoch % cfg.training.checkpoint_every_epochs == 0 or epoch == cfg.training.epochs or should_stop:
                mirror_now = (
                    backup_dir
                    if (
                        backup_dir is not None
                        and (
                            epoch % cfg.training.backup_every_epochs == 0
                            or epoch == cfg.training.epochs
                            or should_stop
                        )
                    )
                    else None
                )
                _atomic_torch_save(_build_full_state(epoch), latest_ckpt, backup_dir=mirror_now)

            if epoch % cfg.training.snapshot_every_epochs == 0:
                snap_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
                _atomic_torch_save(_build_full_state(epoch), snap_path, backup_dir=backup_dir)
                _prune_old_snapshots(ckpt_dir, cfg.training.keep_last_k_snapshots, backup_dir=backup_dir)

            if device.type == "mps" and cfg.training.mps_empty_cache_every_epoch:
                torch.mps.empty_cache()
                gc.collect()
            if cfg.training.epoch_cooldown_seconds > 0.0 and epoch < cfg.training.epochs and not should_stop:
                time.sleep(cfg.training.epoch_cooldown_seconds)

            if should_stop:
                break
    except KeyboardInterrupt:
        last_clean = history[-1]["epoch"] if history else resumed_from_epoch
        print(
            f"\n[Checkpoint] Interrupted mid-epoch! Preserving last clean end-of-epoch checkpoint "
            f"(epoch {last_clean}) at {latest_ckpt} (zero partial-step corruption).",
            flush=True,
        )
        raise

    if not best_ckpt.exists() and backup_dir is not None and (backup_dir / "best_model.pt").exists():
        shutil.copy2(backup_dir / "best_model.pt", best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model_state_dict"])

    # Compute TRAIN anomaly normalization stats strictly on TRAIN (zero val/test leakage!)
    final_train = evaluate_model(
        active_model, ft_tr_eval_batcher, train_ds, cfg, device, rug_pos_weight=rug_pw, win_pos_weight=win_pw
    )
    train_anom_mean = float(np.mean(final_train.anomaly_score)) if final_train.anomaly_score.size > 0 else 0.0
    train_anom_std = float(np.std(final_train.anomaly_score)) if final_train.anomaly_score.size > 0 else 1.0

    final_val = evaluate_model(
        active_model, ft_va_batcher, val_ds, cfg, device, rug_pos_weight=rug_pw, win_pos_weight=win_pw
    )
    final_test = evaluate_model(
        active_model, ft_te_batcher, test_ds, cfg, device, rug_pos_weight=rug_pw, win_pos_weight=win_pw
    )

    np.savez_compressed(
        ckpt_dir / "predictions_val.npz",
        pred_return=final_val.pred_return,
        pred_quantiles=final_val.pred_quantiles,
        pred_win_prob=final_val.pred_win_prob,
        pred_rug_prob=final_val.pred_rug_prob,
        anomaly_score=final_val.anomaly_score,
        true_return_raw=final_val.true_return_raw,
        true_log_ret_raw=final_val.true_log_ret_raw,
        train_anomaly_mean=np.array(train_anom_mean, dtype=np.float32),
        train_anomaly_std=np.array(train_anom_std, dtype=np.float32),
    )
    np.savez_compressed(
        ckpt_dir / "predictions_test.npz",
        pred_return=final_test.pred_return,
        pred_quantiles=final_test.pred_quantiles,
        pred_win_prob=final_test.pred_win_prob,
        pred_rug_prob=final_test.pred_rug_prob,
        anomaly_score=final_test.anomaly_score,
        true_return_raw=final_test.true_return_raw,
        true_log_ret_raw=final_test.true_log_ret_raw,
        train_anomaly_mean=np.array(train_anom_mean, dtype=np.float32),
        train_anomaly_std=np.array(train_anom_std, dtype=np.float32),
    )
    history_payload = {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_supervised_loss": best_val_sup_loss,
        "resumed_from_epoch": resumed_from_epoch,
        "train_anomaly_mean": train_anom_mean,
        "train_anomaly_std": train_anom_std,
        "pretrain_history": pretrain_history,
        "history": history,
        "val_metrics": final_val.metrics,
        "test_metrics": final_test.metrics,
    }
    (ckpt_dir / "training_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt_dir / "training_history.json", backup_dir / "training_history.json")

    return TrainingRunResult(
        device=str(device),
        best_epoch=best_epoch,
        best_val_supervised_loss=best_val_sup_loss,
        checkpoint_path=best_ckpt,
        latest_checkpoint_path=latest_ckpt,
        pretrained_checkpoint_path=pretrained_used_path,
        resumed_from_epoch=resumed_from_epoch,
        pretrain_history=pretrain_history,
        history=history,
        train_anomaly_mean=train_anom_mean,
        train_anomaly_std=train_anom_std,
        val_bundle=final_val,
        test_bundle=final_test,
    )
