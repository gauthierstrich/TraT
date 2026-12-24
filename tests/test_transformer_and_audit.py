"""Tests for PostMigAnomalyTransformer causal attention masking & AuditGateError."""

from __future__ import annotations

import pytest
import torch

from trat.audit.core import AuditGateError, AuditReport
from trat.config import ModelConfig
from trat.data.features import NUM_BAR_FEATURES, NUM_STATIC_FEATURES
from trat.models.transformer import PostMigAnomalyTransformer


def test_transformer_exact_causal_masking() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0)
    model = PostMigAnomalyTransformer(static_dim=NUM_STATIC_FEATURES, bar_dim=NUM_BAR_FEATURES, cfg=cfg)
    model.eval()

    bsz, seq_t = 4, 16
    static_x = torch.randn(bsz, NUM_STATIC_FEATURES)
    bars_x = torch.randn(bsz, seq_t, NUM_BAR_FEATURES)
    full_valid = torch.ones(bsz, seq_t, dtype=torch.bool)
    dec_bar = torch.tensor([3, 6, 9, 12], dtype=torch.long)

    with torch.no_grad():
        out1 = model(static_x, bars_x, full_valid, dec_bar)
        bars_mut = bars_x.clone()
        for i in range(bsz):
            bars_mut[i, int(dec_bar[i]) + 1 :, :] += 100.0
        out2 = model(static_x, bars_mut, full_valid, dec_bar)

    assert torch.allclose(out1.pred_return, out2.pred_return, atol=1e-5)
    assert torch.allclose(out1.pred_win_logit, out2.pred_win_logit, atol=1e-5)
    assert torch.allclose(out1.pred_rug_logit, out2.pred_rug_logit, atol=1e-5)
    assert torch.allclose(out1.anomaly_score, out2.anomaly_score, atol=1e-5)


def test_audit_gate_enforces_critical_failure() -> None:
    rep = AuditReport(stage="test_stage", title="Test", experiment_name="unit")
    rep.add_check("ok_check", passed=True, message="good")
    rep.add_check("bad_check", passed=False, message="leak detected", critical=True)
    assert not rep.passed
    with pytest.raises(AuditGateError):
        rep.enforce(strict=True)
