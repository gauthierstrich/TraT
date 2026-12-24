"""Device-agnostic Trainer with Atomic Resumable Checkpointing (Mac M3 MPS & Colab L4/A100)."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from trat.config import ExperimentConfig
from trat.data.dataset import PostMigrationDecisionDataset
from trat.models.losses import compute_multitask_loss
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


@dataclass
class PredictionBundle:
    pred_return: np.ndarray
    pred_win_prob: np.ndarray
    pred_rug_prob: np.ndarray
    anomaly_score: np.ndarray
    true_return_raw: np.ndarray
    true_win: np.ndarray
    true_rug: np.ndarray
    metrics: dict[str, Any]
    loss_components: dict[str, float]


@dataclass
class TrainingRunResult:
    device: str
    best_epoch: int
    best_val_loss: float
    checkpoint_path: Path
    latest_checkpoint_path: Path
    resumed_from_epoch: int
    history: list[dict[str, Any]]
    val_bundle: PredictionBundle
    test_bundle: PredictionBundle


@torch.no_grad()
def evaluate_model(
    model: PostMigAnomalyTransformer,
    loader: DataLoader,
    cfg: ExperimentConfig,
    device: torch.device,
) -> PredictionBundle:
    model.eval()
    all_ret, all_win_p, all_rug_p, all_anom = [], [], [], []
    all_t_ret, all_t_win, all_t_rug = [], [], []
    loss_sums: dict[str, float] = {}
    n_batches = 0

    use_amp = device.type == "cuda" and cfg.training.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if cfg.training.precision == "bf16" else torch.float16

    for batch in loader:
        static_x = batch["static_x"].to(device)
        bars_x = batch["bars_x"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        decision_bar = batch["decision_bar"].to(device)
        t_ret = batch["target_return"].to(device)
        t_win = batch["target_win"].to(device)
        t_rug = batch["target_rug"].to(device)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(static_x, bars_x, valid_mask, decision_bar)
            _, comps = compute_multitask_loss(
                out, bars_x, valid_mask, t_ret, t_win, t_rug, cfg.loss
            )

        for k, v in comps.items():
            loss_sums[k] = loss_sums.get(k, 0.0) + v
        n_batches += 1

        all_ret.append(out.pred_return.float().cpu().numpy())
        all_win_p.append(torch.sigmoid(out.pred_win_logit).float().cpu().numpy())
        all_rug_p.append(torch.sigmoid(out.pred_rug_logit).float().cpu().numpy())
        all_anom.append(out.anomaly_score.float().cpu().numpy())
        all_t_ret.append(batch["target_return_raw"].numpy())
        all_t_win.append(batch["target_win"].numpy())
        all_t_rug.append(batch["target_rug"].numpy())

    pred_ret = np.concatenate(all_ret)
    pred_win_p = np.concatenate(all_win_p)
    pred_rug_p = np.concatenate(all_rug_p)
    anom = np.concatenate(all_anom)
    t_ret_raw = np.concatenate(all_t_ret)
    t_win_np = np.concatenate(all_t_win)
    t_rug_np = np.concatenate(all_t_rug)

    avg_losses = {k: round(v / max(n_batches, 1), 6) for k, v in loss_sums.items()}
    metrics = compute_prediction_metrics(
        pred_ret, pred_win_p, pred_rug_p, anom, t_ret_raw, t_win_np, t_rug_np
    )
    return PredictionBundle(
        pred_return=pred_ret,
        pred_win_prob=pred_win_p,
        pred_rug_prob=pred_rug_p,
        anomaly_score=anom,
        true_return_raw=t_ret_raw,
        true_win=t_win_np,
        true_rug=t_rug_np,
        metrics=metrics,
        loss_components=avg_losses,
    )


def train_transformer(
    model: PostMigAnomalyTransformer,
    train_ds: PostMigrationDecisionDataset,
    val_ds: PostMigrationDecisionDataset,
    test_ds: PostMigrationDecisionDataset,
    cfg: ExperimentConfig,
    fresh_start: bool = False,
) -> TrainingRunResult:
    """Train PostMigAnomalyTransformer with atomic resumable checkpoints & M3/Colab safeguards."""
    seed_everything(cfg.seed)
    device = resolve_device(cfg.training.device)
    model = model.to(device)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=pin_mem,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    total_steps = max(
        1, cfg.training.epochs * math.ceil(len(train_loader) / cfg.training.grad_accum_steps)
    )
    warmup_steps = int(total_steps * cfg.training.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = device.type == "cuda" and cfg.training.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if cfg.training.precision == "bf16" else torch.float16
    grad_scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and cfg.training.precision == "fp16")
    )

    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = (
        Path(cfg.training.backup_checkpoint_dir)
        if cfg.training.backup_checkpoint_dir
        else None
    )
    best_ckpt = ckpt_dir / "best_model.pt"
    latest_ckpt = ckpt_dir / "latest_checkpoint.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    resumed_from_epoch = 0

    resume_spec = None if fresh_start else cfg.training.resume_from
    resume_path = _resolve_resume_checkpoint(resume_spec, ckpt_dir, backup_dir)
    if resume_path is not None:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if "grad_scaler_state_dict" in state and state["grad_scaler_state_dict"]:
            grad_scaler.load_state_dict(state["grad_scaler_state_dict"])
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        best_epoch = int(state.get("best_epoch", 0))
        patience_counter = int(state.get("patience_counter", 0))
        history = list(state.get("history", []))
        resumed_from_epoch = int(state.get("epoch", 0))
        start_epoch = resumed_from_epoch + 1
        _restore_rng_state(state.get("rng_state"), device)
        print(
            f"[Checkpoint] Resumed from {resume_path} at epoch {resumed_from_epoch} "
            f"(best_epoch={best_epoch}, best_val_loss={best_val_loss:.5f})"
        )

    def _build_full_state(cur_epoch: int) -> dict[str, Any]:
        return {
            "epoch": cur_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "grad_scaler_state_dict": grad_scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": history,
            "rng_state": _capture_rng_state(device),
            "config": cfg.model_dump(),
        }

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

    try:
        t_train_start = time.perf_counter()
        epochs_completed_this_run = 0
        total_epochs_to_run = max(0, cfg.training.epochs - start_epoch + 1)

        for epoch in range(start_epoch, cfg.training.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss_sum = 0.0
            n_batches = 0
            samples_seen = 0

            batch_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch:02d}/{cfg.training.epochs:02d}",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
            )

            for step_i, batch in enumerate(batch_bar, start=1):
                static_x = batch["static_x"].to(device, non_blocking=pin_mem)
                bars_x = batch["bars_x"].to(device, non_blocking=pin_mem)
                valid_mask = batch["valid_mask"].to(device, non_blocking=pin_mem)
                decision_bar = batch["decision_bar"].to(device, non_blocking=pin_mem)
                t_ret = batch["target_return"].to(device, non_blocking=pin_mem)
                t_win = batch["target_win"].to(device, non_blocking=pin_mem)
                t_rug = batch["target_rug"].to(device, non_blocking=pin_mem)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out = model(static_x, bars_x, valid_mask, decision_bar)
                    loss, comps = compute_multitask_loss(
                        out, bars_x, valid_mask, t_ret, t_win, t_rug, cfg.loss
                    )
                    scaled_loss = loss / cfg.training.grad_accum_steps

                grad_scaler.scale(scaled_loss).backward()

                if step_i % cfg.training.grad_accum_steps == 0 or step_i == len(train_loader):
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.training.grad_clip_norm
                    )
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                train_loss_sum += comps["loss_total"]
                n_batches += 1
                samples_seen += int(static_x.shape[0])
                ep_dt = max(time.perf_counter() - t_ep, 1e-6)
                if step_i == 1 or step_i % 5 == 0 or step_i == len(train_loader):
                    batch_bar.set_postfix(
                        loss=f"{train_loss_sum / n_batches:.4f}",
                        sps=f"{samples_seen / ep_dt:.0f}/s",
                        mem=_device_memory_str(device),
                    )
            batch_bar.close()

            val_bundle = evaluate_model(model, val_loader, cfg, device)
            val_loss = val_bundle.loss_components["loss_total"]
            elapsed = time.perf_counter() - t_ep
            epochs_completed_this_run += 1
            avg_ep_sec = (time.perf_counter() - t_train_start) / epochs_completed_this_run
            rem_epochs = max(0, cfg.training.epochs - epoch)
            eta_str = _fmt_eta(rem_epochs * avg_ep_sec)
            sps = samples_seen / max(elapsed, 1e-6)

            epoch_rec = {
                "epoch": epoch,
                "train_loss": round(train_loss_sum / max(n_batches, 1), 6),
                "val_loss": val_loss,
                "val_spearman_ic": val_bundle.metrics["spearman_ic"],
                "val_win_auc": val_bundle.metrics["win_roc_auc"],
                "val_rug_auc": val_bundle.metrics["rug_roc_auc"],
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": round(elapsed, 2),
                "samples_per_sec": round(sps, 1),
            }
            history.append(epoch_rec)

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                _atomic_torch_save(_build_full_state(epoch), best_ckpt, backup_dir=backup_dir)
            else:
                patience_counter += 1

            star = "*" if improved else " "
            print(
                f"[Epoch {epoch:02d}/{cfg.training.epochs:02d}]{star} "
                f"train={epoch_rec['train_loss']:.4f} | val={val_loss:.4f} | "
                f"ic={val_bundle.metrics['spearman_ic']:+.4f} | "
                f"win_auc={val_bundle.metrics['win_roc_auc']:.3f} | "
                f"rug_auc={val_bundle.metrics['rug_roc_auc']:.3f} | "
                f"{sps:.0f} samp/s | {elapsed:.1f}s/ep | ETA={eta_str} | {_device_memory_str(device)}",
                flush=True,
            )

            if epoch % cfg.training.checkpoint_every_epochs == 0 or epoch == cfg.training.epochs:
                _atomic_torch_save(_build_full_state(epoch), latest_ckpt, backup_dir=backup_dir)

            if epoch % cfg.training.snapshot_every_epochs == 0:
                snap_path = ckpt_dir / f"epoch_{epoch:03d}.pt"
                _atomic_torch_save(_build_full_state(epoch), snap_path, backup_dir=backup_dir)
                _prune_old_snapshots(
                    ckpt_dir, cfg.training.keep_last_k_snapshots, backup_dir=backup_dir
                )

            # MacBook Air M3 unified-memory & thermal safeguards
            if device.type == "mps" and cfg.training.mps_empty_cache_every_epoch:
                torch.mps.empty_cache()
                gc.collect()
            if cfg.training.epoch_cooldown_seconds > 0.0 and epoch < cfg.training.epochs:
                time.sleep(cfg.training.epoch_cooldown_seconds)

            if patience_counter >= cfg.training.early_stopping_patience:
                break
    except KeyboardInterrupt:
        interrupted_epoch = history[-1]["epoch"] if history else resumed_from_epoch
        print(f"\n[Checkpoint] Interrupted! Saving latest state at epoch {interrupted_epoch}...")
        _atomic_torch_save(_build_full_state(interrupted_epoch), latest_ckpt, backup_dir=backup_dir)
        raise

    # Ensure best_model.pt exists (e.g., if resumed from backup_dir)
    if not best_ckpt.exists() and backup_dir is not None and (backup_dir / "best_model.pt").exists():
        shutil.copy2(backup_dir / "best_model.pt", best_ckpt)

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    final_val = evaluate_model(model, val_loader, cfg, device)
    final_test = evaluate_model(model, test_loader, cfg, device)

    np.savez_compressed(
        ckpt_dir / "predictions_val.npz",
        pred_return=final_val.pred_return,
        pred_win_prob=final_val.pred_win_prob,
        pred_rug_prob=final_val.pred_rug_prob,
        anomaly_score=final_val.anomaly_score,
        true_return_raw=final_val.true_return_raw,
    )
    np.savez_compressed(
        ckpt_dir / "predictions_test.npz",
        pred_return=final_test.pred_return,
        pred_win_prob=final_test.pred_win_prob,
        pred_rug_prob=final_test.pred_rug_prob,
        anomaly_score=final_test.anomaly_score,
        true_return_raw=final_test.true_return_raw,
    )
    history_payload = {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "resumed_from_epoch": resumed_from_epoch,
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
        best_val_loss=best_val_loss,
        checkpoint_path=best_ckpt,
        latest_checkpoint_path=latest_ckpt,
        resumed_from_epoch=resumed_from_epoch,
        history=history,
        val_bundle=final_val,
        test_bundle=final_test,
    )
