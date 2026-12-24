"""Tests for causal bar computation, future-perturbation invariance, and embargo splits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from trat.data.features import compute_causal_bars_from_swaps
from trat.data.splits import assign_chronological_splits_with_embargo


def test_causal_bars_strict_future_invariance() -> None:
    rng = np.random.default_rng(7)
    n_swaps = 200
    rel_sec = np.sort(rng.uniform(1.0, 2400.0, size=n_swaps))
    prices = np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n_swaps))) * 1e-5
    vols = rng.uniform(0.05, 3.0, size=n_swaps)
    is_buy = rng.random(n_swaps) > 0.45
    traders = rng.integers(0, 25, size=n_swaps)
    is_ps = rng.random(n_swaps) > 0.1

    orig, _, _, _ = compute_causal_bars_from_swaps(
        rel_sec, prices, vols, is_buy, traders, is_ps,
        grad_init_price=1e-5, num_bars=30, bar_seconds=60,
    )

    for cutoff_bar in (4, 10, 20):
        cutoff_sec = float((cutoff_bar + 1) * 60)
        future = rel_sec > cutoff_sec
        p_mut = prices.copy()
        v_mut = vols.copy()
        b_mut = is_buy.copy()
        arb_mut = is_ps.copy()
        p_mut[future] *= 999.0
        v_mut[future] *= 100.0
        b_mut[future] = ~b_mut[future]
        arb_mut[future] = ~arb_mut[future]

        mut, _, _, _ = compute_causal_bars_from_swaps(
            rel_sec, p_mut, v_mut, b_mut, traders, arb_mut,
            grad_init_price=1e-5, num_bars=30, bar_seconds=60,
        )
        np.testing.assert_allclose(orig[: cutoff_bar + 1], mut[: cutoff_bar + 1], atol=0.0, rtol=0.0)


def test_pre_migration_swaps_are_ignored_in_bars() -> None:
    rel_sec = np.array([-30.0, -1.0, 0.0, 10.0, 45.0], dtype=np.float64)
    prices = np.array([999.0, 999.0, 999.0, 1e-5, 1.1e-5], dtype=np.float64)
    vols = np.array([500.0, 500.0, 500.0, 1.0, 2.0], dtype=np.float64)
    is_buy = np.array([True, True, True, True, False], dtype=bool)
    traders = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    is_ps = np.array([True, True, True, True, True], dtype=bool)

    bars, close_p, bar_vols, cum_sw = compute_causal_bars_from_swaps(
        rel_sec, prices, vols, is_buy, traders, is_ps,
        grad_init_price=1e-5, num_bars=5, bar_seconds=60,
    )
    assert cum_sw[0] == 2
    assert bar_vols[0] == pytest.approx(3.0)
    assert close_p[0] == pytest.approx(1.1e-5)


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
