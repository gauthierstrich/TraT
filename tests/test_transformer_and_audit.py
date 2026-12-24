"""Tests for PostMigAnomalyTransformer strict future + intra-sequence causality & AuditGateError."""

from __future__ import annotations

import pytest
import torch

from trat.audit.core import AuditGateError, AuditReport
from trat.config import ModelConfig
from trat.data.features import NUM_BAR_FEATURES, NUM_STATIC_FEATURES
from trat.models.transformer import PostMigAnomalyTransformer


def test_transformer_exact_future_and_intrasequence_causality() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0, drop_path=0.0)
    model = PostMigAnomalyTransformer(static_dim=NUM_STATIC_FEATURES, bar_dim=NUM_BAR_FEATURES, cfg=cfg)
    model.eval()

    bsz, seq_t = 4, 16
    static_x = torch.randn(bsz, NUM_STATIC_FEATURES)
    bars_x = torch.randn(bsz, seq_t, NUM_BAR_FEATURES)
    bars_x[:, :, 0] = (torch.rand(bsz, seq_t) > 0.3).float()
    has_act = bars_x[:, :, 0]

    cutoff_d = 7
    with torch.no_grad():
        out_orig = model.forward_sequence(static_x, bars_x, has_activity=has_act)

        # 1. Perturb future bars > cutoff_d -> ALL outputs at 0..cutoff_d MUST be 100% invariant
        bars_fut = bars_x.clone()
        bars_fut[:, cutoff_d + 1 :, :] += 100.0
        out_fut = model.forward_sequence(static_x, bars_fut, has_activity=has_act)

        assert torch.allclose(out_orig.pred_return[:, : cutoff_d + 1], out_fut.pred_return[:, : cutoff_d + 1], atol=1e-5)
        assert torch.allclose(out_orig.pred_quantiles[:, : cutoff_d + 1], out_fut.pred_quantiles[:, : cutoff_d + 1], atol=1e-5)
        assert torch.allclose(out_orig.pred_win_logit[:, : cutoff_d + 1], out_fut.pred_win_logit[:, : cutoff_d + 1], atol=1e-5)
        assert torch.allclose(out_orig.pred_rug_logit[:, : cutoff_d + 1], out_fut.pred_rug_logit[:, : cutoff_d + 1], atol=1e-5)
        assert torch.allclose(out_orig.anomaly_score[:, : cutoff_d + 1], out_fut.anomaly_score[:, : cutoff_d + 1], atol=1e-5)

        # 2. Perturb bar[cutoff_d] ITSELF -> next_bar predictions AT cutoff_d MUST be 100% invariant!
        # (Catches any broken causal mask where h[cutoff_d] peeks at bar[cutoff_d]!)
        bars_self = bars_x.clone()
        bars_self[:, cutoff_d, :] += 100.0
        out_self = model.forward_sequence(static_x, bars_self, has_activity=has_act)

        assert torch.allclose(out_orig.next_bar_mu[:, cutoff_d], out_self.next_bar_mu[:, cutoff_d], atol=1e-5)
        assert torch.allclose(out_orig.next_bar_logscale[:, cutoff_d], out_self.next_bar_logscale[:, cutoff_d], atol=1e-5)
        assert torch.allclose(out_orig.next_activity_logit[:, cutoff_d], out_self.next_activity_logit[:, cutoff_d], atol=1e-5)

        # 3. Single-decision gather view matches full-sequence output identically
        dec_bar = torch.tensor([3, 6, 9, 12], dtype=torch.long)
        out_dec = model(static_x, bars_x, has_activity=has_act, decision_bar=dec_bar)
        idx = torch.arange(bsz)
        assert torch.allclose(out_dec.pred_return, out_orig.pred_return[idx, dec_bar], atol=1e-6)


def test_selective_2d_weight_decay_excludes_norms_and_biases() -> None:
    cfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128)
    model = PostMigAnomalyTransformer(NUM_STATIC_FEATURES, NUM_BAR_FEATURES, cfg)
    groups = model.build_optimizer_param_groups(lr=1e-3, weight_decay=0.05, backbone_lr_mult=0.25)
    for g in groups:
        for p in g["params"]:
            if p.ndim < 2:
                assert g["weight_decay"] == 0.0
            else:
                assert g["weight_decay"] == pytest.approx(0.05)


def test_audit_gate_enforces_critical_failure() -> None:
    rep = AuditReport(stage="test_stage", title="Test", experiment_name="unit")
    rep.add_check("ok_check", passed=True, message="good")
    rep.add_check("bad_check", passed=False, message="leak detected", critical=True)
    assert not rep.passed
    with pytest.raises(AuditGateError):
        rep.enforce(strict=True)
