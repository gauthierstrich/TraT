"""Multi-task causal anomaly + return + risk objective."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from trat.config import LossConfig
from trat.models.transformer import TransformerOutput


def compute_multitask_loss(
    out: TransformerOutput,
    bars_x: torch.Tensor,
    valid_mask: torch.Tensor,
    target_return: torch.Tensor,
    target_win: torch.Tensor,
    target_rug: torch.Tensor,
    cfg: LossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint self-supervised predictive anomaly NLL + supervised alpha/risk loss."""
    # 1. Self-supervised causal next-bar Gaussian NLL (only over valid observed bars!)
    var = torch.exp(out.next_bar_logvar)
    nll_elem = 0.5 * (out.next_bar_logvar + ((bars_x - out.next_bar_mu).pow(2) / var))
    nll_bar = nll_elem.mean(dim=-1)  # [B, T]
    mask_f = valid_mask.to(nll_bar.dtype)
    loss_anom = (nll_bar * mask_f).sum() / mask_f.sum().clamp_min(1.0)

    # 2. Supervised expected net log-return (Huber loss for heavy-tailed crypto returns)
    loss_ret = F.huber_loss(out.pred_return, target_return, delta=cfg.huber_delta)

    # 3. Supervised probability of positive net return
    loss_win = F.binary_cross_entropy_with_logits(out.pred_win_logit, target_win)

    # 4. Supervised tail-risk / rug-collapse probability
    loss_rug = F.binary_cross_entropy_with_logits(out.pred_rug_logit, target_rug)

    total = (
        cfg.w_anomaly_nll * loss_anom
        + cfg.w_return_huber * loss_ret
        + cfg.w_win_bce * loss_win
        + cfg.w_rug_bce * loss_rug
    )
    components = {
        "loss_total": float(total.detach().item()),
        "loss_anomaly_nll": float(loss_anom.detach().item()),
        "loss_return_huber": float(loss_ret.detach().item()),
        "loss_win_bce": float(loss_win.detach().item()),
        "loss_rug_bce": float(loss_rug.detach().item()),
    }
    return total, components
