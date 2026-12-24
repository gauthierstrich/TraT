"""Audit Gate 3: Strict Intra-Sequence & Future Causal Mask Proof, Determinism, Gradients & Capacity."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from trat.audit.core import AuditReport
from trat.config import ExperimentConfig
from trat.data.dataset import PostMigrationTokenDataset, TensorBatcher
from trat.models.losses import compute_finetune_loss
from trat.models.transformer import PostMigAnomalyTransformer
from trat.training.engine import resolve_device, seed_everything


def run_stage3_model_audit(
    model: PostMigAnomalyTransformer,
    train_ds: PostMigrationTokenDataset,
    cfg: ExperimentConfig,
) -> AuditReport:
    """Verify exact intra-sequence causal masking, determinism, finite gradients, and capacity."""
    report = AuditReport(
        stage="stage3_model_integrity",
        title="Transformer Attention Causality, Gradient Health & Capacity Audit",
        experiment_name=cfg.experiment_name,
    )

    device = resolve_device(cfg.training.device)
    probe_model = copy.deepcopy(model).to(device)
    probe_model.eval()

    batcher = TensorBatcher(
        train_ds,
        batch_size=min(16, max(1, len(train_ds))),
        device=device,
        shuffle=False,
        only_with_decisions=True,
        gpu_resident=True,
    )
    batch = next(iter(batcher))
    static_x = batch["static_x"]
    bars_x = batch["bars_x"]
    has_activity = batch["has_activity"]
    dec_mask = batch["dec_mask"]
    t_ret = batch["target_simple_ret"]
    t_win = batch["target_win"]
    t_rug = batch["target_rug"]
    dec_weight = batch["dec_weight"]

    n_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)

    # 1. GOLD-STANDARD INTRA-SEQUENCE & FUTURE CAUSAL ATTENTION PROOF
    # Test A: Perturb ALL bars strictly AFTER cutoff `d` (+50.0) -> ALL decision & anomaly outputs
    #         at bars `0..d` MUST be completely invariant (delta == 0.0)!
    # Test B: Perturb bar `d` ITSELF (+50.0) -> next-bar predictions FOR bar `d`
    #         (`next_bar_mu[:, d]`, `next_bar_logscale[:, d]`, `next_activity_logit[:, d]`)
    #         MUST be completely invariant (proving `is_causal=True` prevents peeking at bar `d`!).
    with torch.no_grad():
        seq_t = bars_x.shape[1]
        cutoff_d = min(10, seq_t - 2)
        out_orig = probe_model.forward_sequence(static_x, bars_x, has_activity=has_activity)

        # Test A: future > cutoff_d
        bars_fut = bars_x.clone()
        bars_fut[:, cutoff_d + 1 :, :] += 50.0
        out_fut = probe_model.forward_sequence(static_x, bars_fut, has_activity=has_activity)

        max_ret_diff = float(
            (out_orig.pred_return[:, : cutoff_d + 1] - out_fut.pred_return[:, : cutoff_d + 1])
            .abs()
            .max()
            .item()
        )
        max_q_diff = float(
            (out_orig.pred_quantiles[:, : cutoff_d + 1] - out_fut.pred_quantiles[:, : cutoff_d + 1])
            .abs()
            .max()
            .item()
        )
        max_win_diff = float(
            (out_orig.pred_win_logit[:, : cutoff_d + 1] - out_fut.pred_win_logit[:, : cutoff_d + 1])
            .abs()
            .max()
            .item()
        )
        max_rug_diff = float(
            (out_orig.pred_rug_logit[:, : cutoff_d + 1] - out_fut.pred_rug_logit[:, : cutoff_d + 1])
            .abs()
            .max()
            .item()
        )
        max_anom_diff = float(
            (out_orig.anomaly_score[:, : cutoff_d + 1] - out_fut.anomaly_score[:, : cutoff_d + 1])
            .abs()
            .max()
            .item()
        )

        # Test B: perturb bar `cutoff_d` itself -> next_bar predictions AT `cutoff_d` must NOT move!
        bars_self = bars_x.clone()
        bars_self[:, cutoff_d, :] += 50.0
        out_self = probe_model.forward_sequence(static_x, bars_self, has_activity=has_activity)
        max_self_mu_diff = float(
            (out_orig.next_bar_mu[:, cutoff_d] - out_self.next_bar_mu[:, cutoff_d]).abs().max().item()
        )
        max_self_ls_diff = float(
            (out_orig.next_bar_logscale[:, cutoff_d] - out_self.next_bar_logscale[:, cutoff_d])
            .abs()
            .max()
            .item()
        )
        max_self_act_diff = float(
            (out_orig.next_activity_logit[:, cutoff_d] - out_self.next_activity_logit[:, cutoff_d])
            .abs()
            .max()
            .item()
        )

        max_causal_diff = max(
            max_ret_diff,
            max_q_diff,
            max_win_diff,
            max_rug_diff,
            max_anom_diff,
            max_self_mu_diff,
            max_self_ls_diff,
            max_self_act_diff,
        )

    report.add_check(
        name="transformer_causal_mask_proof",
        passed=(max_causal_diff < 1e-4),
        message=(
            f"Injected +50.0 perturbations at bars > {cutoff_d} AND at bar {cutoff_d} itself: "
            f"max causal leakage delta = {max_causal_diff:.2e}."
        ),
        metrics={
            "trainable_parameters": n_params,
            "max_ret_diff": max_ret_diff,
            "max_quant_diff": max_q_diff,
            "max_win_diff": max_win_diff,
            "max_rug_diff": max_rug_diff,
            "max_anom_diff": max_anom_diff,
            "max_self_bar_next_mu_diff": max_self_mu_diff,
            "max_self_bar_next_logscale_diff": max_self_ls_diff,
            "max_self_bar_next_act_diff": max_self_act_diff,
        },
        critical=True,
    )

    # 2. Determinism check in eval mode
    with torch.no_grad():
        out_a = probe_model.forward_sequence(static_x, bars_x, has_activity=has_activity)
        out_b = probe_model.forward_sequence(static_x, bars_x, has_activity=has_activity)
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
    out_g = probe_model.forward_sequence(static_x, bars_x, has_activity=has_activity)
    loss_g, _, _ = compute_finetune_loss(
        out_g,
        bars_x,
        has_activity,
        dec_mask,
        t_ret,
        t_win,
        t_rug,
        dec_weight,
        anom_idx=probe_model.anom_idx,
        cfg=cfg.loss,
        student_t_df=cfg.model.student_t_df,
    )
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
        o = overfit_model.forward_sequence(static_x, bars_x, has_activity=has_activity)
        l, _, _ = compute_finetune_loss(
            o,
            bars_x,
            has_activity,
            dec_mask,
            t_ret,
            t_win,
            t_rug,
            dec_weight,
            anom_idx=overfit_model.anom_idx,
            cfg=cfg.loss,
            student_t_df=cfg.model.student_t_df,
        )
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
