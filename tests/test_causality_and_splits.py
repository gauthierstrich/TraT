"""Tests for causal bar computation, ledger ordering, zero-saturation scaling, and embargo splits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from trat.data.features import (
    BAR_FEATURE_NAMES,
    NUM_BAR_FEATURES,
    NUM_STATIC_FEATURES,
    RobustFeatureScaler,
    compute_causal_bars_from_swaps,
)
from trat.data.pipeline import compute_decision_labels_for_token
from trat.data.splits import assign_chronological_splits_with_embargo


def test_causal_bars_strict_future_invariance() -> None:
    rng = np.random.default_rng(7)
    n_swaps = 200
    rel_sec = np.sort(rng.uniform(1.0, 2400.0, size=n_swaps))
    slots = (1000 + (rel_sec / 0.4)).astype(np.int64)
    txi = rng.integers(1, 500, size=n_swaps)
    prices = np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n_swaps))) * 1e-5
    vols = rng.uniform(0.05, 3.0, size=n_swaps)
    tok_vols = vols / prices
    is_buy = rng.random(n_swaps) > 0.45
    traders = rng.integers(0, 25, size=n_swaps)
    is_arb = rng.random(n_swaps) > 0.85
    is_ss = np.zeros(n_swaps, dtype=bool)

    orig = compute_causal_bars_from_swaps(
        rel_sec, prices, vols, is_buy, traders, is_arb,
        grad_init_price=1e-5, num_bars=30, bar_seconds=60,
        slots=slots, tx_indices=txi, token_vols=tok_vols, is_same_grad_slot=is_ss,
    )[0]

    for cutoff_bar in (4, 10, 20):
        cutoff_sec = float((cutoff_bar + 1) * 60)
        future = rel_sec > cutoff_sec
        p_mut = prices.copy()
        v_mut = vols.copy()
        tv_mut = tok_vols.copy()
        b_mut = is_buy.copy()
        arb_mut = is_arb.copy()
        p_mut[future] *= 999.0
        v_mut[future] *= 100.0
        tv_mut[future] *= 100.0
        b_mut[future] = ~b_mut[future]
        arb_mut[future] = ~arb_mut[future]

        mut = compute_causal_bars_from_swaps(
            rel_sec, p_mut, v_mut, b_mut, traders, arb_mut,
            grad_init_price=1e-5, num_bars=30, bar_seconds=60,
            slots=slots, tx_indices=txi, token_vols=tv_mut, is_same_grad_slot=is_ss,
        )[0]
        np.testing.assert_allclose(orig[: cutoff_bar + 1], mut[: cutoff_bar + 1], atol=0.0, rtol=0.0)


def test_ledger_slot_tx_index_ordering_and_same_slot_snipe() -> None:
    # Two swaps in the EXACT same slot where block_time jitter arrives inverted relative to tx_index!
    # Plus a huge same-slot Jito snipe (tx_index=632) right after graduation.
    rel_sec = np.array([-0.1, 10.5, 10.2], dtype=np.float64)  # jitter: 10.5 arrived after 10.2!
    slots = np.array([100, 125, 125], dtype=np.int64)
    txi = np.array([632, 10, 99], dtype=np.int64)             # canonical order: (100,632) -> (125,10) -> (125,99)
    prices = np.array([2e-5, 3e-5, 4e-5], dtype=np.float64)
    vols = np.array([500.0, 1.0, 2.0], dtype=np.float64)
    tok_vols = np.array([150_000_000.0, 33_333.0, 50_000.0], dtype=np.float64)
    is_buy = np.array([True, True, True], dtype=bool)
    traders = np.array([1, 2, 3], dtype=np.int64)
    is_arb = np.array([False, False, False], dtype=bool)
    is_ss = np.array([True, False, False], dtype=bool)

    feats, close_p, bar_vols, cum_sw, _, est_pool, drain = compute_causal_bars_from_swaps(
        rel_sec, prices, vols, is_buy, traders, is_arb,
        grad_init_price=1e-5, num_bars=5, bar_seconds=60,
        slots=slots, tx_indices=txi, token_vols=tok_vols, is_same_grad_slot=is_ss,
        grad_sol_amount=85.0, grad_mint_amount=206_900_000.0,
    )
    # Last swap in consensus order is (slot=125, txi=99) -> price=4e-5 (NOT 3e-5 from jittered block_time!)
    assert close_p[0] == pytest.approx(4e-5)
    assert cum_sw[0] == 3
    assert bar_vols[0] == pytest.approx(503.0)
    # Same-slot snipe volume & pool token drain ratio are cleanly captured!
    idx_ss = BAR_FEATURE_NAMES.index("same_slot_snipe_vol_log")
    assert feats[0, idx_ss] == pytest.approx(np.log1p(500.0), rel=1e-5)
    assert drain[0] > 0.70
    assert est_pool[0] == pytest.approx(85.0 + 503.0)


def test_zero_selection_bias_keeps_empty_entry_window_with_amm_fallback() -> None:
    # Swaps exist in bars 0..4 (satisfying causal past filter), NONE in future [315s, 375s],
    # and a crash occurs at 900s -> MUST NOT drop decision bar 4!
    rel_sec = np.array([10.0, 40.0, 90.0, 150.0, 210.0, 250.0, 260.0, 270.0, 280.0, 290.0, 900.0])
    prices = np.array([1e-5] * 10 + [1e-6])
    vols = np.array([1.0] * 10 + [0.5])
    close_p = np.full(10, 1e-5)
    bar_vols = np.array([2.0, 1.0, 1.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cum_sw = np.array([2, 3, 4, 5, 10, 10, 10, 10, 10, 10], dtype=np.int64)
    bar_sw = np.array([2, 1, 1, 1, 5, 0, 0, 0, 0, 0], dtype=np.int64)
    est_pool = np.full(10, 90.0)
    drain = np.full(10, 0.1)

    decs = compute_decision_labels_for_token(
        rel_times_sec=rel_sec,
        prices=prices,
        sol_vols=vols,
        bar_close_prices=close_p,
        bar_sol_volumes=bar_vols,
        cum_swaps=cum_sw,
        bar_swaps=bar_sw,
        est_pool_sol_reserves=est_pool,
        pool_token_drain_ratios=drain,
        decision_bars=[4],
        bar_seconds=60,
        horizon_bars=30,
        execution_delay_seconds=15,
        execution_window_seconds=60,
        min_cum_sol_volume=5.0,
        min_cum_swaps=10,
        min_recent_5m_swaps=1,
        rug_drawdown_threshold=-0.50,
    )
    assert len(decs) == 1
    assert decs[0]["entry_has_live_swap"] is False
    assert decs[0]["entry_fill_rel_sec"] == pytest.approx(315.0)
    assert decs[0]["is_rug"] == 1.0


def test_typed_scaler_zero_saturation_with_inactive_bars() -> None:
    rng = np.random.default_rng(11)
    n_tok, n_bars = 100, 20
    static_raw = np.zeros((n_tok, NUM_STATIC_FEATURES), dtype=np.float32)
    static_raw[:, 0] = rng.normal(4.4, 0.5, size=n_tok)
    static_raw[:, 3] = (rng.random(n_tok) > 0.85).astype(np.float32)  # binary is_mayhem_mode

    bars_raw = np.zeros((n_tok, n_bars, NUM_BAR_FEATURES), dtype=np.float32)
    # 60% dead bars (0.0), 40% active bars with heavy-tailed Solana returns
    active = rng.random((n_tok, n_bars)) > 0.60
    bars_raw[:, :, 0] = active.astype(np.float32)
    bars_raw[:, :, 1] = np.where(active, rng.standard_t(df=2.5, size=(n_tok, n_bars)) * 0.25, 0.0)
    bars_raw[:, :, 8] = np.where(active, rng.uniform(-1.0, 1.0, size=(n_tok, n_bars)), 0.0)

    scaler = RobustFeatureScaler.fit(static_raw, bars_raw)
    s_sc = scaler.transform_static(static_raw)
    b_sc = scaler.transform_bars(bars_raw)

    # Binary feature preserved cleanly in {0, 1} (never blown up to +-8.0!)
    assert set(np.unique(s_sc[:, 3]).tolist()).issubset({0.0, 1.0})
    # Bounded OFI preserved in [-1, 1] with zero saturation
    assert np.max(np.abs(b_sc[:, :, 8])) <= 1.0 + 1e-6
    # Heavy-tailed active log_ret_1m has 0% hard clipping and strict monotonicity
    act_ret_raw = bars_raw[active, 1]
    act_ret_sc = b_sc[active, 1]
    assert np.mean(np.abs(act_ret_sc) >= 7.99) == 0.0
    order = np.argsort(act_ret_raw)
    assert np.all(np.diff(act_ret_sc[order]) >= -1e-6)


def test_chronological_splits_enforce_embargo() -> None:
    t0 = datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc)
    times = [t0 + timedelta(minutes=10 * i) for i in range(200)]
    labels, bounds = assign_chronological_splits_with_embargo(
        grad_times=times, train_ratio=0.60, val_ratio=0.20, embargo_minutes=120
    )
    tr_t = [t for t, l in zip(times, labels) if l == "train"]
    va_t = [t for t, l in zip(times, labels) if l == "val"]
    te_t = [t for t, l in zip(times, labels) if l == "test"]
    assert (min(va_t) - max(tr_t)).total_seconds() >= 120 * 60
    assert (min(te_t) - max(va_t)).total_seconds() >= 120 * 60
    assert bounds.embargo_minutes == 120
