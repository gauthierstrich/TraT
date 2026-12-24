"""PostMigAnomalyTransformer: Modern Causal SDPA + QK-Norm + RoPE + SwiGLU + Student-t Anomaly Gating."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from trat.config import ModelConfig
from trat.data.features import ANOMALY_CONT_INDICES


class RMSNorm(nn.Module):
    """Fused native F.rms_norm with safe weight dtype matching under bf16/fp16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight.to(dtype=x.dtype), self.eps)


class DropPath(nn.Module):
    """Stochastic depth regularization per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x.div(keep) * mask


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [1, 1, S, D//2]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    """Hardware-accelerated causal attention via F.scaled_dot_product_attention (FlashAttention/Metal) + QK-Norm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        use_rope: bool = True,
        use_qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.use_qk_norm = use_qk_norm
        self.attn_drop_p = float(dropout)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, S, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope and cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Pure `is_causal=True` with NO custom mask unlocks FlashAttention-2 / cuDNN SDPA on L4/A100
        # and Metal fused SDPA on Apple Silicon M3 while guaranteeing strict causal invariance:
        # position i can ONLY attend to j <= i.
        drop_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.out_proj(out))


class SwiGLUFeedForward(nn.Module):
    """Fused gate+up SwiGLU projection (1 GEMM instead of 2)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class CausalTransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, drop_path_rate: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            use_rope=cfg.use_rope,
            use_qk_norm=cfg.use_qk_norm,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ff = SwiGLUFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.drop_path = DropPath(drop_path_rate)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), cos, sin))
        x = x + self.drop_path(self.ff(self.norm2(x)))
        return x


@dataclass
class TransformerSeqOutput:
    """Full-sequence strictly causal output computed in ONE pass per token [B, T, ...]."""

    pred_return: torch.Tensor          # [B, T] expected forward net simple return
    pred_quantiles: torch.Tensor       # [B, T, 3] predicted (q10, q50, q90) net simple returns
    pred_win_logit: torch.Tensor       # [B, T] logit P(net_simple_ret > 0)
    pred_rug_logit: torch.Tensor       # [B, T] logit P(rug/tail-drop)
    anomaly_score: torch.Tensor        # [B, T] strictly causal Student-t + Activity predictive surprise
    next_activity_logit: torch.Tensor  # [B, T] causal logit P(bar t has_activity == 1 | <= t-1)
    next_bar_mu: torch.Tensor          # [B, T, C] causal next-bar Student-t location
    next_bar_logscale: torch.Tensor    # [B, T, C] causal next-bar Student-t log-scale
    fused_hidden: torch.Tensor         # [B, T, D] fused hidden states at every bar 0..T-1


@dataclass
class TransformerOutput:
    """Single-decision view gathered at `decision_bar` [B]."""

    pred_return: torch.Tensor          # [B]
    pred_quantiles: torch.Tensor       # [B, 3]
    pred_win_logit: torch.Tensor       # [B]
    pred_rug_logit: torch.Tensor       # [B]
    anomaly_score: torch.Tensor        # [B]
    next_activity_logit: torch.Tensor  # [B, T]
    next_bar_mu: torch.Tensor          # [B, T, C]
    next_bar_logscale: torch.Tensor    # [B, T, C]
    decision_hidden: torch.Tensor      # [B, D]


def student_t_nll(
    target: torch.Tensor,
    mu: torch.Tensor,
    logscale: torch.Tensor,
    df: float = 4.0,
) -> torch.Tensor:
    """Heavy-tailed Student-t NLL computed in float32 (robust to crypto volatility spikes)."""
    x = target.float()
    m = mu.float()
    ls = logscale.float()
    inv_scale = torch.exp(-ls)
    z2 = ((x - m) * inv_scale).pow(2)
    const = 0.5 * math.log(df * math.pi) + math.lgamma(0.5 * df) - math.lgamma(0.5 * (df + 1.0))
    return ls + 0.5 * (df + 1.0) * torch.log1p(z2 / df) + const


class PostMigAnomalyTransformer(nn.Module):
    """Causal Transformer with two-phase self-supervised Student-t anomaly detection & risk-aware alpha heads.

    Sequence layout:
      pos 0:       [MIG] static pre-migration & graduation context token (strictly <= grad_slot, grad_tx_index)
      pos 1 .. T:  post-migration 1-minute bar tokens 0 .. T-1

    Strict causal alignment:
      - Hidden state `h[:, k]` (from `[MIG]` + bars `0..k-1`) predicts bar `k`'s activity &
        Student-t microstructure distribution `(next_activity_logit[:, k], next_bar_mu[:, k], next_bar_logscale[:, k])`.
      - Hidden state `h[:, k+1]` (from `[MIG]` + bars `0..k`) combined with detached causal surprise
        at bar `k` drives `pred_return[:, k]`, `pred_quantiles[:, k]`, `pred_win_logit[:, k]`, `pred_rug_logit[:, k]`.
      - ONE forward pass per token evaluates ALL bars `0..T-1` simultaneously with zero future leakage!
    """

    def __init__(
        self,
        static_dim: int,
        bar_dim: int,
        cfg: ModelConfig,
        anomaly_cont_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.static_dim = static_dim
        self.bar_dim = bar_dim
        self.cfg = cfg

        if anomaly_cont_indices is None:
            valid_idx = tuple(i for i in ANOMALY_CONT_INDICES if i < bar_dim)
            if not valid_idx:
                valid_idx = tuple(range(bar_dim))
        else:
            valid_idx = tuple(anomaly_cont_indices)
        self.n_anom_cont = len(valid_idx)
        self.register_buffer("anom_idx", torch.tensor(valid_idx, dtype=torch.long), persistent=True)

        # Cached RoPE buffers (extended lazily if seq_len grows)
        self.head_dim = cfg.d_model // cfg.n_heads
        self.register_buffer("_rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("_rope_sin", torch.empty(0), persistent=False)

        # ---- Backbone (Phase A pre-trained) ----
        self.static_encoder = nn.Sequential(
            nn.Linear(static_dim, cfg.d_model),
            nn.SiLU(),
            RMSNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.bar_encoder = nn.Sequential(
            nn.Linear(bar_dim, cfg.d_model),
            nn.SiLU(),
            RMSNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        dp_rates = [
            cfg.drop_path * (i / max(cfg.n_layers - 1, 1)) for i in range(cfg.n_layers)
        ]
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(cfg, drop_path_rate=dp_rates[i]) for i in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model)

        # Self-supervised causal predictive distribution heads (Phase A + auxiliary in Phase B)
        self.next_activity_head = nn.Linear(cfg.d_model, 1)
        self.next_bar_mu = nn.Linear(cfg.d_model, self.n_anom_cont)
        self.next_bar_logscale = nn.Linear(cfg.d_model, self.n_anom_cont)

        # ---- Downstream Anomaly Gating & Exploitation Heads (Phase B fine-tuned) ----
        self.anomaly_encoder = nn.Sequential(
            nn.Linear(self.n_anom_cont + 3, cfg.anomaly_latent_dim),
            nn.SiLU(),
            RMSNorm(cfg.anomaly_latent_dim),
        )
        self.anomaly_gate = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.anomaly_latent_dim, cfg.d_model),
            nn.Sigmoid(),
        )
        self.anomaly_proj = nn.Linear(cfg.anomaly_latent_dim, cfg.d_model)

        head_in = cfg.d_model
        hidden_h = max(cfg.d_model // 2, 32)
        self.return_head = nn.Sequential(
            nn.Linear(head_in, hidden_h),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_h, 1),
        )
        self.quantile_head = nn.Sequential(
            nn.Linear(head_in, hidden_h),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_h, 3),  # (q10, q50, q90)
        )
        self.win_head = nn.Sequential(
            nn.Linear(head_in, hidden_h),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_h, 1),
        )
        self.rug_head = nn.Sequential(
            nn.Linear(head_in, hidden_h),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_h, 1),
        )

    def _get_rope(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cos.numel() == 0 or self._rope_cos.shape[2] < seq_len or self._rope_cos.device != device:
            half = self.head_dim // 2
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
            )
            positions = torch.arange(max(seq_len, 64), device=device, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq)
            self._rope_cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # [1, 1, S, half]
            self._rope_sin = freqs.sin().unsqueeze(0).unsqueeze(0)
        return (
            self._rope_cos[:, :, :seq_len, :].to(dtype=dtype),
            self._rope_sin[:, :, :seq_len, :].to(dtype=dtype),
        )

    def build_optimizer_param_groups(
        self,
        lr: float,
        weight_decay: float,
        backbone_lr_mult: float = 1.0,
    ) -> list[dict[str, object]]:
        """Selective 2D-only weight decay (zero decay on RMSNorm/biases) + differential LR."""
        backbone_prefixes = (
            "static_encoder.",
            "bar_encoder.",
            "blocks.",
            "final_norm.",
            "next_activity_head.",
            "next_bar_mu.",
            "next_bar_logscale.",
        )
        groups: dict[tuple[bool, bool], list[nn.Parameter]] = {
            (True, True): [],   # backbone, decay
            (True, False): [],  # backbone, no_decay
            (False, True): [],  # heads, decay
            (False, False): [], # heads, no_decay
        }
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_backbone = name.startswith(backbone_prefixes)
            use_decay = param.ndim >= 2
            groups[(is_backbone, use_decay)].append(param)

        param_groups: list[dict[str, object]] = []
        for (is_bb, use_dec), params in groups.items():
            if not params:
                continue
            param_groups.append(
                {
                    "params": params,
                    "lr": lr * (backbone_lr_mult if is_bb else 1.0),
                    "weight_decay": weight_decay if use_dec else 0.0,
                }
            )
        return param_groups

    def forward_sequence(
        self,
        static_x: torch.Tensor,
        bars_x: torch.Tensor,
        has_activity: torch.Tensor | None = None,
    ) -> TransformerSeqOutput:
        """Strictly causal full-sequence pass computing ALL bars 0..T-1 in parallel."""
        bsz, max_bars, _ = bars_x.shape
        if has_activity is None:
            act_f = (bars_x[:, :, 0] > 0.5).to(dtype=torch.float32)
        else:
            act_f = has_activity.to(dtype=torch.float32)

        mig_tok = self.static_encoder(static_x).unsqueeze(1)  # [B, 1, D]
        bar_toks = self.bar_encoder(bars_x)                   # [B, T, D]
        seq = torch.cat([mig_tok, bar_toks], dim=1)           # [B, 1+T, D]

        cos, sin = (None, None)
        if self.cfg.use_rope:
            cos, sin = self._get_rope(max_bars + 1, seq.device, seq.dtype)

        h = seq
        for blk in self.blocks:
            h = blk(h, cos, sin)
        h = self.final_norm(h)  # [B, 1+T, D]

        # h[:, :T, :] predicts bar[0..T-1] strictly causally (pos k predicts bar k from 0..k-1)
        h_pred_src = h[:, :-1, :]  # [B, T, D]
        next_act_logit = self.next_activity_head(h_pred_src).squeeze(-1)  # [B, T]
        mu = self.next_bar_mu(h_pred_src)                                 # [B, T, C]
        logscale = self.next_bar_logscale(h_pred_src).clamp(-3.0, 3.0)    # [B, T, C]

        # Causal predictive surprise per bar (computed in float32 for bf16 stability)
        x_cont = bars_x.index_select(dim=-1, index=self.anom_idx)         # [B, T, C]
        act_bce = F.binary_cross_entropy_with_logits(
            next_act_logit.float(), act_f, reduction="none"
        )  # [B, T]
        cont_nll = student_t_nll(x_cont, mu, logscale, df=self.cfg.student_t_df).mean(dim=-1)  # [B, T]
        per_bar_nll = act_bce + act_f * cont_nll  # [B, T]

        # Strictly causal cumulative mean surprise over 0..b
        steps = torch.arange(1, max_bars + 1, device=bars_x.device, dtype=torch.float32).unsqueeze(0)
        cum_mean_nll = per_bar_nll.cumsum(dim=1) / steps  # [B, T]

        # Signed standardized residual on active bars (detached so alpha heads cannot game NLL!)
        scale = torch.exp(logscale.float())
        signed_z = (((x_cont.float() - mu.float()) / (scale + 1e-6)).clamp(-6.0, 6.0)) * act_f.unsqueeze(-1)

        anom_in = torch.cat(
            [
                signed_z.detach(),
                act_bce.detach().unsqueeze(-1).clamp(0.0, 10.0),
                per_bar_nll.detach().unsqueeze(-1).clamp(-2.0, 15.0),
                cum_mean_nll.detach().unsqueeze(-1).clamp(-2.0, 15.0),
            ],
            dim=-1,
        ).to(dtype=h.dtype)

        dec_h = h[:, 1:, :]  # [B, T, D] hidden state AFTER observing bar[0..b]
        anom_latent = self.anomaly_encoder(anom_in)  # [B, T, A]

        if self.cfg.use_anomaly_gating:
            gate = self.anomaly_gate(torch.cat([dec_h, anom_latent], dim=-1))
            fused = dec_h + gate * self.anomaly_proj(anom_latent)
        else:
            fused = dec_h

        pred_return = self.return_head(fused).squeeze(-1)   # [B, T]
        pred_quantiles = self.quantile_head(fused)          # [B, T, 3]
        pred_win_logit = self.win_head(fused).squeeze(-1)   # [B, T]
        pred_rug_logit = self.rug_head(fused).squeeze(-1)   # [B, T]

        return TransformerSeqOutput(
            pred_return=pred_return,
            pred_quantiles=pred_quantiles,
            pred_win_logit=pred_win_logit,
            pred_rug_logit=pred_rug_logit,
            anomaly_score=per_bar_nll,
            next_activity_logit=next_act_logit,
            next_bar_mu=mu,
            next_bar_logscale=logscale,
            fused_hidden=fused,
        )

    def forward(
        self,
        static_x: torch.Tensor,
        bars_x: torch.Tensor,
        has_activity: torch.Tensor | None = None,
        decision_bar: torch.Tensor | None = None,
    ) -> TransformerSeqOutput | TransformerOutput:
        """Run full-sequence pass; gather single `decision_bar` slice if requested."""
        seq_out = self.forward_sequence(static_x, bars_x, has_activity=has_activity)
        if decision_bar is None:
            return seq_out

        batch_idx = torch.arange(static_x.shape[0], device=static_x.device)
        return TransformerOutput(
            pred_return=seq_out.pred_return[batch_idx, decision_bar],
            pred_quantiles=seq_out.pred_quantiles[batch_idx, decision_bar],
            pred_win_logit=seq_out.pred_win_logit[batch_idx, decision_bar],
            pred_rug_logit=seq_out.pred_rug_logit[batch_idx, decision_bar],
            anomaly_score=seq_out.anomaly_score[batch_idx, decision_bar],
            next_activity_logit=seq_out.next_activity_logit,
            next_bar_mu=seq_out.next_bar_mu,
            next_bar_logscale=seq_out.next_bar_logscale,
            decision_hidden=seq_out.fused_hidden[batch_idx, decision_bar],
        )
