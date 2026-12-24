"""PostMigAnomalyTransformer: Causal RoPE + SwiGLU Transformer with Predictive Anomaly Gating."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from trat.config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [S, half]
    cos = freqs.cos().to(dtype=dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, S, half]
    sin = freqs.sin().to(dtype=dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, use_rope: bool = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, S, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rope and cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Explicit lower-triangular causal mask (position i can ONLY attend to j <= i)
        causal = torch.tril(
            torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool)
        )  # [S, S]
        # Combine with key validity mask [B, S] -> [B, 1, 1, S]
        allow = causal.unsqueeze(0).unsqueeze(0) & key_valid_mask[:, None, None, :]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allow, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # [B, H, S, D]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.out_proj(out))


class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class CausalTransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            use_rope=cfg.use_rope,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ff = SwiGLUFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_valid_mask, cos, sin)
        x = x + self.ff(self.norm2(x))
        return x


@dataclass
class TransformerOutput:
    pred_return: torch.Tensor          # [B] expected forward net log-return
    pred_win_logit: torch.Tensor       # [B] logit P(net_return > 0)
    pred_rug_logit: torch.Tensor       # [B] logit P(rug/tail-drop)
    anomaly_score: torch.Tensor        # [B] strictly causal predictive surprise score
    next_bar_mu: torch.Tensor          # [B, T, F_b] causal next-bar mean prediction
    next_bar_logvar: torch.Tensor      # [B, T, F_b] causal next-bar log-variance prediction
    decision_hidden: torch.Tensor      # [B, D] hidden state at decision_bar


class PostMigAnomalyTransformer(nn.Module):
    """Causal Transformer combining self-supervised predictive anomaly detection and alpha heads.

    Sequence layout:
      pos 0:       [MIG] static pre-migration & graduation context token
      pos 1 .. T:  post-migration 1-minute bar tokens 0 .. T-1

    Causal next-bar anomaly prediction:
      - Hidden state at sequence pos k (for k in 0..T-1) predicts bar k's features
        (i.e. [MIG] predicts bar 0; bar b-1 predicts bar b).
      - Therefore at decision_bar = d, the predictive surprise for bar d uses ONLY
        h_{d} (from [MIG] + bars 0..d-1) compared against realized bar d! Zero lookahead!
    """

    def __init__(self, static_dim: int, bar_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.static_dim = static_dim
        self.bar_dim = bar_dim
        self.cfg = cfg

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
        self.blocks = nn.ModuleList([CausalTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)

        # Self-supervised causal predictive distribution head: h[0..T-1] -> (mu, logvar) of bar[0..T-1]
        self.next_bar_mu = nn.Linear(cfg.d_model, bar_dim)
        self.next_bar_logvar = nn.Linear(cfg.d_model, bar_dim)

        # Causal anomaly encoder: maps signed z-surprise + scalar NLL stats -> anomaly latent
        self.anomaly_encoder = nn.Sequential(
            nn.Linear(bar_dim + 2, cfg.anomaly_latent_dim),
            nn.SiLU(),
            RMSNorm(cfg.anomaly_latent_dim),
        )
        self.anomaly_gate = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.anomaly_latent_dim, cfg.d_model),
            nn.Sigmoid(),
        )
        self.anomaly_proj = nn.Linear(cfg.anomaly_latent_dim, cfg.d_model)

        head_in = cfg.d_model
        self.return_head = nn.Sequential(
            nn.Linear(head_in, cfg.d_model // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.win_head = nn.Sequential(
            nn.Linear(head_in, cfg.d_model // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.rug_head = nn.Sequential(
            nn.Linear(head_in, cfg.d_model // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
        )

    def forward(
        self,
        static_x: torch.Tensor,
        bars_x: torch.Tensor,
        valid_mask: torch.Tensor,
        decision_bar: torch.Tensor,
    ) -> TransformerOutput:
        """
        Args:
            static_x:     [B, F_s]
            bars_x:       [B, T, F_b]
            valid_mask:   [B, T] bool (True for observed bars <= decision_bar)
            decision_bar: [B] long index in [0, T-1]
        """
        bsz, max_bars, _ = bars_x.shape
        mig_tok = self.static_encoder(static_x).unsqueeze(1)  # [B, 1, D]
        bar_toks = self.bar_encoder(bars_x)                   # [B, T, D]
        seq = torch.cat([mig_tok, bar_toks], dim=1)           # [B, 1+T, D]

        # Hard internal causal horizon mask: bar position MUST be <= decision_bar
        bar_positions = torch.arange(max_bars, device=bars_x.device).unsqueeze(0)  # [1, T]
        causal_obs_mask = valid_mask & (bar_positions <= decision_bar.unsqueeze(1))  # [B, T]

        mig_valid = torch.ones((bsz, 1), device=bars_x.device, dtype=torch.bool)
        key_valid = torch.cat([mig_valid, causal_obs_mask], dim=1)  # [B, 1+T]

        cos, sin = None, None
        if self.cfg.use_rope:
            cos, sin = _build_rope_cache(
                seq_len=max_bars + 1,
                head_dim=self.cfg.d_model // self.cfg.n_heads,
                device=seq.device,
                dtype=seq.dtype,
            )

        h = seq
        for blk in self.blocks:
            h = blk(h, key_valid, cos, sin)
        h = self.final_norm(h)  # [B, 1+T, D]

        # h[:, :T, :] predicts bars_x[:, :T, :] strictly causally (pos k predicts bar k)
        h_pred_source = h[:, :-1, :]  # [B, T, D]
        mu = self.next_bar_mu(h_pred_source)
        logvar = self.next_bar_logvar(h_pred_source).clamp(-4.0, 4.0)

        # Strictly causal per-bar Gaussian NLL and signed standardized surprise
        var = torch.exp(logvar)
        diff = bars_x - mu
        per_feat_nll = 0.5 * (logvar + (diff.pow(2) / var))  # [B, T, F_b]
        per_bar_nll = per_feat_nll.mean(dim=-1)              # [B, T]

        # Extract decision-bar hidden state h[:, decision_bar + 1, :]
        batch_idx = torch.arange(bsz, device=bars_x.device)
        dec_h = h[batch_idx, decision_bar + 1, :]            # [B, D]

        # Strictly causal anomaly score at decision_bar:
        #   - instant surprise at bar `decision_bar`
        #   - cumulative mean causal surprise strictly over bars <= decision_bar
        instant_nll = per_bar_nll[batch_idx, decision_bar]   # [B]
        masked_nll = per_bar_nll * causal_obs_mask.to(per_bar_nll.dtype)
        cum_mean_nll = masked_nll.sum(dim=1) / causal_obs_mask.sum(dim=1).clamp_min(1).to(per_bar_nll.dtype)

        # Signed standardized residual at decision_bar (detached from NLL grad to stabilize joint opt)
        dec_z = (diff[batch_idx, decision_bar] / torch.sqrt(var[batch_idx, decision_bar] + 1e-6)).clamp(-6.0, 6.0)
        anom_in = torch.cat(
            [
                dec_z.detach(),
                instant_nll.detach().unsqueeze(-1).clamp(-5.0, 20.0),
                cum_mean_nll.detach().unsqueeze(-1).clamp(-5.0, 20.0),
            ],
            dim=-1,
        )
        anom_latent = self.anomaly_encoder(anom_in)

        if self.cfg.use_anomaly_gating:
            gate = self.anomaly_gate(torch.cat([dec_h, anom_latent], dim=-1))
            fused = dec_h + gate * self.anomaly_proj(anom_latent)
        else:
            fused = dec_h

        pred_return = self.return_head(fused).squeeze(-1)
        pred_win_logit = self.win_head(fused).squeeze(-1)
        pred_rug_logit = self.rug_head(fused).squeeze(-1)

        return TransformerOutput(
            pred_return=pred_return,
            pred_win_logit=pred_win_logit,
            pred_rug_logit=pred_rug_logit,
            anomaly_score=instant_nll,
            next_bar_mu=mu,
            next_bar_logvar=logvar,
            decision_hidden=fused,
        )
