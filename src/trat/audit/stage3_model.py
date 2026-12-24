"""Audit Gate 3: Transformer Attention Causality Proof, Determinism, Gradient Health & Tiny-Batch Overfit."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig
from trat.data.dataset import PostMigrationDecisionDataset
from trat.models.losses import compute_multitask_loss
from trat.models.transformer import PostMigAnomalyTransformer
from trat.training.engine import resolve_device, seed_everything


def run_stage3_model_audit(
    model: PostMigAnomalyTransformer,
    train_ds: PostMigrationDecisionDataset,
    cfg: ExperimentConfig,
) -> AuditReport:
    """Verify exact Transformer causal masking, determinism, finite gradients, and learning capacity."""
    report = AuditReport(
        stage="stage3_model_integrity",
        title="Transformer Attention Causality, Gradient Health & Capacity Audit",
        experiment_name=cfg.experiment_name,
    )

    device = resolve_device(cfg.training.device)
    probe_model = copy.deepcopy(model).to(device)
    probe_model.eval()

    loader = DataLoader(train_ds, batch_size=min(16, len(train_ds)), shuffle=False)
    batch = next(iter(loader))
    static_x = batch["static_x"].to(device)
    bars_x = batch["bars_x"].to(device)
    valid_mask = batch["valid_mask"].to(device)
    decision_bar = batch["decision_bar"].to(device)
    t_ret = batch["target_return"].to(device)
    t_win = batch["target_win"].to(device)
    t_rug = batch["target_rug"].to(device)

    n_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)

    # 1. Exact Causal Attention Masking Proof:
    # Even if we unmask ALL future positions in valid_mask AND inject huge perturbations (+50.0)
    # strictly AFTER decision_bar, the lower-triangular causal attention mask MUST guarantee
    # zero effect on pred_return, pred_win_logit, pred_rug_logit, and anomaly_score at decision_bar!
    with torch.no_grad():
        full_valid = torch.ones_like(valid_mask, dtype=torch.bool)
        # Only test samples where decision_bar < max_bars - 1 so future bars exist
        max_b = bars_x.shape[1]
        clamped_dec = torch.clamp(decision_bar, max=max_b - 2)
        out_orig = probe_model(static_x, bars_x, full_valid, clamped_dec)

        bars_pert = bars_x.clone()
        for i in range(bars_x.shape[0]):
            d = int(clamped_dec[i].item())
            bars_pert[i, d + 1 :, :] = bars_pert[i, d + 1 :, :] + 50.0
        out_pert = probe_model(static_x, bars_pert, full_valid, clamped_dec)

        max_ret_diff = float((out_orig.pred_return - out_pert.pred_return).abs().max().item())
        max_win_diff = float((out_orig.pred_win_logit - out_pert.pred_win_logit).abs().max().item())
        max_rug_diff = float((out_orig.pred_rug_logit - out_pert.pred_rug_logit).abs().max().item())
        max_anom_diff = float((out_orig.anomaly_score - out_pert.anomaly_score).abs().max().item())
        max_causal_diff = max(max_ret_diff, max_win_diff, max_rug_diff, max_anom_diff)

    report.add_check(
        name="transformer_causal_mask_proof",
        passed=(max_causal_diff < 1e-4),
        message=(
            f"Injected +50.0 future bar perturbation with unmasked future keys: "
            f"max output delta at decision_bar = {max_causal_diff:.2e}."
        ),
        metrics={
            "trainable_parameters": n_params,
            "max_ret_diff": max_ret_diff,
            "max_win_diff": max_win_diff,
            "max_rug_diff": max_rug_diff,
            "max_anom_diff": max_anom_diff,
        },
        critical=True,
    )

    # 2. Determinism check in eval mode
    with torch.no_grad():
        out_a = probe_model(static_x, bars_x, valid_mask, decision_bar)
        out_b = probe_model(static_x, bars_x, valid_mask, decision_bar)
        det_diff = float((out_a.pred_return - out_b.pred_return).abs().max().item())

    report.add_check(
        name="eval_determinism",
        passed=(det_diff < 1e-6),
        message=f"Repeated eval forward pass max delta = {det_diff:.2e}.",
        metrics={"eval_max_diff": det_diff},
        critical=True,
    )

    # 3. Finite gradient flow across all trainable parameters
    probe_model.train()
    probe_model.zero_grad(set_to_none=True)
    out_g = probe_model(static_x, bars_x, valid_mask, decision_bar)
    loss_g, _ = compute_multitask_loss(out_g, bars_x, valid_mask, t_ret, t_win, t_rug, cfg.loss)
    loss_g.backward()

    non_finite_grads = 0
    zero_grad_params = 0
    total_grad_norm_sq = 0.0
    for _, p in probe_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            zero_grad_params += 1
            continue
        if not torch.isfinite(p.grad).all():
            non_finite_grads += 1
        norm_val = float(p.grad.detach().norm().item())
        total_grad_norm_sq += norm_val * norm_val
        if norm_val == 0.0:
            zero_grad_params += 1

    grad_norm = total_grad_norm_sq ** 0.5
    report.add_check(
        name="gradient_health_check",
        passed=(non_finite_grads == 0 and grad_norm > 0.0 and zero_grad_params == 0),
        message=(
            f"Global grad norm={grad_norm:.4f}, non_finite_grads={non_finite_grads}, "
            f"disconnected_params={zero_grad_params}."
        ),
        metrics={
            "global_grad_norm": round(grad_norm, 6),
            "non_finite_grads": non_finite_grads,
            "disconnected_params": zero_grad_params,
        },
        critical=True,
    )

    # 4. Tiny-batch overfit capacity sanity test (proves end-to-end learning works!)
    seed_everything(cfg.seed)
    overfit_model = copy.deepcopy(model).to(device)
    overfit_model.train()
    opt = torch.optim.AdamW(overfit_model.parameters(), lr=2e-3)
    losses: list[float] = []
    for _ in range(35):
        opt.zero_grad(set_to_none=True)
        o = overfit_model(static_x, bars_x, valid_mask, decision_bar)
        l, _ = compute_multitask_loss(o, bars_x, valid_mask, t_ret, t_win, t_rug, cfg.loss)
        l.backward()
        torch.nn.utils.clip_grad_norm_(overfit_model.parameters(), 1.0)
        opt.step()
        losses.append(float(l.detach().item()))

    loss_drop_ratio = (losses[0] - losses[-1]) / max(abs(losses[0]), 1e-6)
    report.add_check(
        name="tiny_batch_overfit_sanity",
        passed=(losses[-1] < losses[0] and loss_drop_ratio > 0.25),
        message=(
            f"35-step tiny-batch overfit: loss {losses[0]:.4f} -> {losses[-1]:.4f} "
            f"(reduction={loss_drop_ratio:.1%})."
        ),
        metrics={
            "initial_loss": round(losses[0], 5),
            "final_loss": round(losses[-1], 5),
            "reduction_ratio": round(loss_drop_ratio, 4),
        },
        critical=True,
    )

    report.save(Path(cfg.audit.reports_dir))
    report.enforce(strict=cfg.audit.strict_mode)
    return report
