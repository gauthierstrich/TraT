"""Phase A (Self-Supervised Student-t + Activity) & Phase B (Risk-Aware EV + Quantile + Rug) Losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from trat.config import LossConfig
from trat.models.transformer import TransformerSeqOutput, student_t_nll

QUANTILES: tuple[float, float, float] = (0.10, 0.50, 0.90)


def compute_pretrain_loss(
    seq_out: TransformerSeqOutput,
    bars_x: torch.Tensor,
    has_activity: torch.Tensor,
    anom_idx: torch.Tensor,
    student_t_df: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Phase A: pure self-supervised causal next-bar Student-t + activity BCE loss over ALL bars."""
    act_f = has_activity.float()  # [B, T]
    loss_act = F.binary_cross_entropy_with_logits(
        seq_out.next_activity_logit.float(), act_f, reduction="mean"
    )

    x_cont = bars_x.index_select(dim=-1, index=anom_idx)  # [B, T, C]
    cont_nll = student_t_nll(
        x_cont, seq_out.next_bar_mu, seq_out.next_bar_logscale, df=student_t_df
    ).mean(dim=-1)  # [B, T]

    act_sum = act_f.sum().clamp_min(1.0)
    loss_cont = (cont_nll * act_f).sum() / act_sum
    total = loss_act + loss_cont

    return total, {
        "pretrain_total": float(total.detach().item()),
        "pretrain_act_bce": float(loss_act.detach().item()),
        "pretrain_student_t_nll": float(loss_cont.detach().item()),
    }


def compute_finetune_loss(
    seq_out: TransformerSeqOutput,
    bars_x: torch.Tensor,
    has_activity: torch.Tensor,
    dec_mask: torch.Tensor,
    target_simple_ret: torch.Tensor,
    target_win: torch.Tensor,
    target_rug: torch.Tensor,
    dec_weight: torch.Tensor,
    anom_idx: torch.Tensor,
    cfg: LossConfig,
    student_t_df: float = 4.0,
    rug_pos_weight: float = 1.0,
    win_pos_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Phase B: Risk-aware EV + Quantile + Win/Rug supervised loss + auxiliary Student-t regularizer.

    Returns:
        total_loss:          supervised_loss + w_anomaly_nll * aux_nll (backpropagated)
        supervised_loss:     pure supervised objective (used for early stopping — NEVER polluted by NLL!)
        components:          scalar breakdown dict
    """
    # 1. Auxiliary self-supervised anomaly loss across all bars of the token
    loss_anom, anom_comps = compute_pretrain_loss(
        seq_out, bars_x, has_activity, anom_idx=anom_idx, student_t_df=student_t_df
    )

    # 2. Supervised losses strictly over valid decision bars, weighted by 1/sqrt(n_dec_in_token)
    w = (dec_weight.float() * dec_mask.float())  # [B, T]
    w_sum = w.sum().clamp_min(1e-6)
    has_decs = bool(dec_mask.any().item())

    if has_decs:
        pred_r = seq_out.pred_return.float()
        targ_r = target_simple_ret.float()

        # 2a. Asymmetric risk-aware Huber loss on net simple return (wide delta preserves -100% rug gradient!)
        elem_huber = F.huber_loss(pred_r, targ_r, delta=cfg.ev_huber_delta, reduction="none")
        # Penalize false optimism on losing/rug trades (pred > target while target < 0)
        false_opt = (pred_r > targ_r) & (targ_r < 0.0)
        asym_mult = torch.where(
            false_opt,
            torch.full_like(elem_huber, cfg.downside_error_weight),
            torch.ones_like(elem_huber),
        )
        loss_ev = (elem_huber * asym_mult * w).sum() / w_sum

        # 2b. Distributional Quantile Pinball loss for (q10, q50, q90)
        q_preds = seq_out.pred_quantiles.float()  # [B, T, 3]
        taus = torch.tensor(QUANTILES, device=q_preds.device, dtype=torch.float32).view(1, 1, 3)
        diff = targ_r.unsqueeze(-1) - q_preds
        pinball = torch.maximum(taus * diff, (taus - 1.0) * diff).mean(dim=-1)  # [B, T]
        loss_quant = (pinball * w).sum() / w_sum

        # 2c. Calibrated Win & Rug BCE losses
        pw_win = torch.tensor(win_pos_weight, device=pred_r.device, dtype=torch.float32)
        pw_rug = torch.tensor(
            rug_pos_weight if cfg.use_rug_pos_weight else 1.0,
            device=pred_r.device,
            dtype=torch.float32,
        )
        win_bce = F.binary_cross_entropy_with_logits(
            seq_out.pred_win_logit.float(), target_win.float(), pos_weight=pw_win, reduction="none"
        )
        rug_bce = F.binary_cross_entropy_with_logits(
            seq_out.pred_rug_logit.float(), target_rug.float(), pos_weight=pw_rug, reduction="none"
        )
        loss_win = (win_bce * w).sum() / w_sum
        loss_rug = (rug_bce * w).sum() / w_sum
    else:
        zero = seq_out.pred_return.sum() * 0.0
        loss_ev = zero
        loss_quant = zero
        loss_win = zero
        loss_rug = zero

    supervised_loss = (
        cfg.w_return_ev * loss_ev
        + cfg.w_quantile * loss_quant
        + cfg.w_win_bce * loss_win
        + cfg.w_rug_bce * loss_rug
    )
    total_loss = supervised_loss + cfg.w_anomaly_nll * loss_anom

    components = {
        "loss_total": float(total_loss.detach().item()),
        "loss_supervised": float(supervised_loss.detach().item()),
        "loss_anomaly_nll": float(loss_anom.detach().item()),
        "loss_act_bce": anom_comps["pretrain_act_bce"],
        "loss_student_t_nll": anom_comps["pretrain_student_t_nll"],
        "loss_return_ev": float(loss_ev.detach().item()),
        "loss_quantile": float(loss_quant.detach().item()),
        "loss_win_bce": float(loss_win.detach().item()),
        "loss_rug_bce": float(loss_rug.detach().item()),
    }
    return total_loss, supervised_loss, components
