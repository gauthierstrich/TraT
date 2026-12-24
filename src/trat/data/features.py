"""Strictly causal feature extraction (24 static, 30 bar) & zero-saturation typed scaling."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Pre-migration & graduation context [MIG] (strictly <= grad_slot, grad_tx_index)
STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "log_grad_sol_amount",            # 0  cont
    "log_grad_mint_amount",           # 1  cont
    "log_init_price",                 # 2  cont
    "is_mayhem_mode",                 # 3  binary
    "has_create_record",              # 4  binary
    "log_time_to_grad_sec",           # 5  cont
    "log_pre_trade_count",            # 6  cont
    "log_pre_sol_volume",             # 7  cont
    "pre_buy_ratio",                  # 8  bounded [0, 1]
    "log_pre_unique_traders",         # 9  cont
    "pre_trader_concentration",       # 10 bounded [0, 1]
    "pre_creator_sell_ratio",         # 11 bounded [0, 1] (fixed trade.is_buy null bug!)
    "hour_sin",                       # 12 bounded [-1, 1]
    "hour_cos",                       # 13 bounded [-1, 1]
    "is_token_2022",                  # 14 binary
    "creator_neq_signer",             # 15 binary
    "pre_first_30s_vol_share",        # 16 bounded [0, 1]
    "pre_last_30s_vol_share",         # 17 bounded [0, 1] (last-second pump forcing graduation)
    "pre_create_slot_bundle_share",   # 18 bounded [0, 1] (same-slot launch sniper bundle share)
    "pre_jito_tip_rate",              # 19 bounded [0, 1]
    "log_pre_total_tip_sol",          # 20 cont
    "log_pre_mean_prio_fee_lamports", # 21 cont
    "log_grad_prio_fee_lamports",     # 22 cont
    "log_pre_mean_iix_count",         # 23 cont
)

STATIC_FEATURE_TYPES: tuple[str, ...] = (
    "cont", "cont", "cont", "binary", "binary", "cont",
    "cont", "cont", "bounded", "cont", "bounded", "bounded",
    "bounded", "bounded", "binary", "binary", "bounded", "bounded",
    "bounded", "bounded", "cont", "cont", "cont", "cont",
)

# Post-migration 1-minute bars (strictly causal, ledger-ordered by (slot, tx_index))
BAR_FEATURE_NAMES: tuple[str, ...] = (
    "has_activity",                   # 0  binary (predicted by Bernoulli BCE head)
    "log_ret_1m",                     # 1  cont_active (anomaly target)
    "log_price_vs_grad",              # 2  cont_state
    "log_hl_range",                   # 3  cont_active (anomaly target)
    "log_vwap_vs_close",              # 4  cont_active (anomaly target)
    "log_buy_vol_sol",                # 5  cont_active (anomaly target)
    "log_sell_vol_sol",               # 6  cont_active (anomaly target)
    "log_total_vol_sol",              # 7  cont_active (anomaly target)
    "order_flow_imbalance",           # 8  bounded [-1, 1] (anomaly target)
    "log_swap_count",                 # 9  cont_active (anomaly target)
    "log_unique_traders",             # 10 cont_active (anomaly target)
    "buyer_seller_ratio",             # 11 bounded [-1, 1] (anomaly target)
    "whale_vol_share",                # 12 bounded [0, 1] (anomaly target)
    "top_trader_share",               # 13 bounded [0, 1] (anomaly target)
    "avg_trade_size_log",             # 14 cont_active (anomaly target)
    "arb_bot_vol_share",              # 15 bounded [0, 1] (anomaly target)
    "log_organic_vol_sol",            # 16 cont_active (anomaly target)
    "organic_ofi",                    # 17 bounded [-1, 1] (anomaly target)
    "buy_sell_size_log_ratio",        # 18 cont_active (anomaly target)
    "repeat_trader_ratio",            # 19 bounded [0, 1] (anomaly target)
    "intra_bar_realized_vol",         # 20 cont_active (anomaly target)
    # Enriched same-slot snipe & live AMM pool state features
    "same_slot_snipe_vol_log",        # 21 cont_state (bar 0 Jito snipe volume)
    "pool_token_drain_ratio",         # 22 bounded [-1, 1] (cum net LP token drain -> detects 97% rug-farms!)
    "log_est_pool_sol_reserve",       # 23 cont_state (estimated live AMM pool SOL reserve)
    "vol_to_pool_sol_ratio",          # 24 cont_active (anomaly target: bar turnover vs pool depth)
    "log_sec_since_last_swap",        # 25 cont_state (staleness / liquidity freeze detector)
    "log_cum_vol_sol",                # 26 cont_state
    "cum_ofi",                        # 27 bounded [-1, 1]
    "drawdown_from_peak",             # 28 bounded [-1, 0]
    "log_minutes_since_grad",         # 29 cont_state (deterministic time index; excluded from anomaly NLL)
)

BAR_FEATURE_TYPES: tuple[str, ...] = (
    "binary", "cont_active", "cont_state", "cont_active", "cont_active", "cont_active",
    "cont_active", "cont_active", "bounded", "cont_active", "cont_active", "bounded",
    "bounded", "bounded", "cont_active", "bounded", "cont_active", "bounded",
    "cont_active", "bounded", "cont_active",
    "cont_state", "bounded", "cont_state", "cont_active", "cont_state",
    "cont_state", "bounded", "bounded", "cont_state",
)

# Stochastic active-bar microstructure features modeled by the Student-t predictive anomaly head.
# Excludes binary `has_activity` (modeled by Bernoulli BCE), deterministic `log_minutes_since_grad`,
# and cumulative integrals so the anomaly score measures genuine microstructure surprises!
ANOMALY_CONT_INDICES: tuple[int, ...] = (
    1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24
)

NUM_STATIC_FEATURES = len(STATIC_FEATURE_NAMES)
NUM_BAR_FEATURES = len(BAR_FEATURE_NAMES)
NUM_ANOMALY_CONT_FEATURES = len(ANOMALY_CONT_INDICES)

assert len(STATIC_FEATURE_TYPES) == NUM_STATIC_FEATURES
assert len(BAR_FEATURE_TYPES) == NUM_BAR_FEATURES


def compute_causal_bars_from_swaps(
    rel_times_sec: np.ndarray,
    prices: np.ndarray,
    sol_vols: np.ndarray,
    is_buy: np.ndarray,
    trader_ids: np.ndarray,
    is_arb_bot: np.ndarray,
    grad_init_price: float,
    num_bars: int,
    bar_seconds: int,
    slots: np.ndarray | None = None,
    tx_indices: np.ndarray | None = None,
    token_vols: np.ndarray | None = None,
    is_same_grad_slot: np.ndarray | None = None,
    grad_sol_amount: float = 85.0,
    grad_mint_amount: float = 206_900_000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal bar matrix [num_bars, NUM_BAR_FEATURES] from post-migration swaps.

    Bar b covers strictly (b * bar_seconds, (b + 1) * bar_seconds] — with same-slot post-graduation
    swaps (`is_same_grad_slot == True`) mapped cleanly to bar 0 even if stream clock jitter gives
    `rel_time <= 0`. Within each bar, swaps are ordered strictly by Solana ledger consensus
    `(slot, tx_index)` when provided (eliminating 17% microsecond-jitter intra-block inversions!).

    Returns:
        feats:               [num_bars, NUM_BAR_FEATURES] float32
        close_prices:        [num_bars] float64
        bar_sol_vols:        [num_bars] float64
        cum_swaps_arr:       [num_bars] int64
        bar_swaps_arr:       [num_bars] int64
        est_pool_sol_arr:    [num_bars] float64 (causal AMM SOL reserve estimate)
        pool_drain_arr:      [num_bars] float64 (causal cumulative LP token drain ratio)
    """
    feats = np.zeros((num_bars, NUM_BAR_FEATURES), dtype=np.float32)
    close_prices = np.full(num_bars, grad_init_price, dtype=np.float64)
    bar_sol_vols = np.zeros(num_bars, dtype=np.float64)
    cum_swaps_arr = np.zeros(num_bars, dtype=np.int64)
    bar_swaps_arr = np.zeros(num_bars, dtype=np.int64)
    est_pool_sol_arr = np.full(num_bars, max(grad_sol_amount, 0.1), dtype=np.float64)
    pool_drain_arr = np.zeros(num_bars, dtype=np.float64)

    n_raw = rel_times_sec.size
    if is_same_grad_slot is None:
        same_slot_in = np.zeros(n_raw, dtype=bool)
    else:
        same_slot_in = is_same_grad_slot.astype(bool, copy=False)

    if token_vols is None:
        tok_vols_in = sol_vols / np.maximum(prices, 1e-12)
    else:
        tok_vols_in = token_vols.astype(np.float64, copy=False)

    max_t = float(num_bars * bar_seconds)
    # Same-slot post-graduation swaps are valid for bar 0 even if stream timestamp has tiny jitter
    eff_rel_t = np.where(same_slot_in & (rel_times_sec <= 0.0), 1e-3, rel_times_sec)
    valid = ((eff_rel_t > 0.0) | same_slot_in) & (eff_rel_t <= max_t)

    t_arr = eff_rel_t[valid]
    p_arr = prices[valid]
    v_arr = sol_vols[valid]
    tv_arr = tok_vols_in[valid]
    b_arr = is_buy[valid]
    tr_arr = trader_ids[valid]
    arb_arr = is_arb_bot[valid]
    ss_arr = same_slot_in[valid]

    if t_arr.size > 0:
        bar_idx = np.where(
            ss_arr,
            0,
            np.clip(np.ceil(t_arr / float(bar_seconds)).astype(np.int64) - 1, 0, num_bars - 1),
        )
        # Canonical Solana consensus ordering within each bar: (bar_idx, slot, tx_index)
        if slots is not None and tx_indices is not None:
            sl_arr = slots[valid]
            tx_arr = tx_indices[valid]
            order = np.lexsort((tx_arr, sl_arr, bar_idx))
        elif slots is not None:
            sl_arr = slots[valid]
            order = np.lexsort((t_arr, sl_arr, bar_idx))
        else:
            order = np.lexsort((t_arr, bar_idx))

        t_arr = t_arr[order]
        p_arr = p_arr[order]
        v_arr = v_arr[order]
        tv_arr = tv_arr[order]
        b_arr = b_arr[order]
        tr_arr = tr_arr[order]
        arb_arr = arb_arr[order]
        ss_arr = ss_arr[order]
        bar_idx = bar_idx[order]
    else:
        bar_idx = np.empty(0, dtype=np.int64)

    prev_close = max(grad_init_price, 1e-12)
    running_peak = prev_close
    cum_vol = 0.0
    cum_signed_vol = 0.0
    cum_signed_tok = 0.0  # net tokens bought OUT of the AMM pool
    cum_swaps = 0
    last_swap_t = 0.0
    seen_traders: set[int] = set()

    ptr = 0
    n_total = bar_idx.size
    eps = 1e-6
    safe_grad_mint = max(grad_mint_amount, 1.0)
    safe_grad_sol = max(grad_sol_amount, 0.1)

    for b in range(num_bars):
        start = ptr
        while ptr < n_total and bar_idx[ptr] == b:
            ptr += 1
        end = ptr
        n_sw = end - start
        bar_end_t = float((b + 1) * bar_seconds)

        if n_sw > 0:
            p_sl = p_arr[start:end]
            v_sl = v_arr[start:end]
            tv_sl = tv_arr[start:end]
            buy_sl = b_arr[start:end]
            tr_sl = tr_arr[start:end]
            arb_sl = arb_arr[start:end]
            ss_sl = ss_arr[start:end]
            t_sl = t_arr[start:end]

            close_p = float(p_sl[-1])
            high_p = float(np.max(p_sl))
            low_p = float(np.min(p_sl))
            tot_v = float(np.sum(v_sl))
            buy_v = float(np.sum(v_sl[buy_sl]))
            sell_v = tot_v - buy_v
            vwap_p = float(np.sum(p_sl * v_sl) / max(tot_v, 1e-12))

            buy_tok = float(np.sum(tv_sl[buy_sl]))
            sell_tok = float(np.sum(tv_sl[~buy_sl]))
            same_slot_buy_v = float(np.sum(v_sl[ss_sl & buy_sl])) if np.any(ss_sl) else 0.0

            # Organic vs atomic arb/MEV bot decomposition
            arb_v = float(np.sum(v_sl[arb_sl]))
            org_mask = ~arb_sl
            org_v = tot_v - arb_v
            org_buy_v = float(np.sum(v_sl[org_mask & buy_sl]))
            org_sell_v = org_v - org_buy_v
            arb_share = arb_v / (tot_v + eps)
            org_ofi = (org_buy_v - org_sell_v) / (org_v + eps)

            # Average buy vs sell trade size ratio
            n_buy_sw = int(np.sum(buy_sl))
            n_sell_sw = n_sw - n_buy_sw
            avg_buy = buy_v / max(n_buy_sw, 1) if n_buy_sw > 0 else 0.0
            avg_sell = sell_v / max(n_sell_sw, 1) if n_sell_sw > 0 else 0.0
            bs_size_log_ratio = math.log((avg_buy + 1e-4) / (avg_sell + 1e-4))

            # Strictly causal repeat-trader ratio (traders already active in bars < b)
            uniq_tr, inv = np.unique(tr_sl, return_inverse=True)
            n_uniq = int(uniq_tr.size)
            tr_vols = np.bincount(inv, weights=v_sl)
            top_tr_share = float(np.max(tr_vols) / (tot_v + eps))
            whale_share = float(np.max(v_sl) / (tot_v + eps))

            if seen_traders:
                repeat_count = sum(1 for t_id in tr_sl.tolist() if t_id in seen_traders)
                repeat_ratio = float(repeat_count) / float(n_sw)
            else:
                repeat_ratio = 0.0
            seen_traders.update(uniq_tr.tolist())

            # Intra-bar consensus-ordered tick-to-tick realized volatility
            if n_sw >= 2:
                tick_log_rets = np.diff(np.log(np.maximum(p_sl, 1e-12)))
                intra_vol = float(np.std(tick_log_rets))
            else:
                intra_vol = 0.0

            running_peak = max(running_peak, high_p)
            cum_vol += tot_v
            cum_signed_vol += buy_v - sell_v
            cum_signed_tok += buy_tok - sell_tok
            cum_swaps += n_sw
            last_swap_t = float(np.max(t_sl))

            est_pool_sol = max(safe_grad_sol + cum_signed_vol, 0.05)
            vol_to_pool = math.log1p(tot_v / max(est_pool_sol, 0.1))

            n_buyers = int(np.unique(tr_sl[buy_sl]).size) if n_buy_sw > 0 else 0
            n_sellers = int(np.unique(tr_sl[~buy_sl]).size) if n_sell_sw > 0 else 0

            log_ret_1m = math.log(max(close_p, 1e-12) / max(prev_close, 1e-12))
            log_p_vs_grad = math.log(max(close_p, 1e-12) / max(grad_init_price, 1e-12))
            log_hl = math.log(max(high_p, 1e-12) / max(low_p, 1e-12))
            log_vwap_vs_close = math.log(max(close_p, 1e-12) / max(vwap_p, 1e-12))
            ofi = (buy_v - sell_v) / (tot_v + eps)
            bs_ratio = (n_buyers - n_sellers) / (n_buyers + n_sellers + eps)
            avg_sz = math.log1p(tot_v / n_sw)

            feats[b, 0] = 1.0
            feats[b, 1] = np.clip(log_ret_1m, -6.0, 6.0)
            feats[b, 2] = np.clip(log_p_vs_grad, -10.0, 10.0)
            feats[b, 3] = np.clip(log_hl, 0.0, 6.0)
            feats[b, 4] = np.clip(log_vwap_vs_close, -4.0, 4.0)
            feats[b, 5] = math.log1p(max(buy_v, 0.0))
            feats[b, 6] = math.log1p(max(sell_v, 0.0))
            feats[b, 7] = math.log1p(max(tot_v, 0.0))
            feats[b, 8] = ofi
            feats[b, 9] = math.log1p(n_sw)
            feats[b, 10] = math.log1p(n_uniq)
            feats[b, 11] = bs_ratio
            feats[b, 12] = whale_share
            feats[b, 13] = top_tr_share
            feats[b, 14] = avg_sz
            feats[b, 15] = arb_share
            feats[b, 16] = math.log1p(max(org_v, 0.0))
            feats[b, 17] = org_ofi
            feats[b, 18] = np.clip(bs_size_log_ratio, -6.0, 6.0)
            feats[b, 19] = repeat_ratio
            feats[b, 20] = np.clip(intra_vol, 0.0, 5.0)
            feats[b, 21] = math.log1p(max(same_slot_buy_v, 0.0))
            feats[b, 24] = vol_to_pool
            prev_close = close_p
            bar_sol_vols[b] = tot_v
            bar_swaps_arr[b] = n_sw
        else:
            close_p = prev_close
            est_pool_sol = max(safe_grad_sol + cum_signed_vol, 0.05)
            feats[b, 0] = 0.0
            feats[b, 1] = 0.0
            feats[b, 2] = np.clip(
                math.log(max(close_p, 1e-12) / max(grad_init_price, 1e-12)), -10.0, 10.0
            )
            bar_sol_vols[b] = 0.0
            bar_swaps_arr[b] = 0

        # Cumulative strictly causal AMM & temporal state features updated for every bar
        pool_drain = float(np.clip(cum_signed_tok / safe_grad_mint, -1.0, 1.0))
        sec_since_swap = max(0.0, bar_end_t - last_swap_t)

        feats[b, 22] = pool_drain
        feats[b, 23] = math.log1p(est_pool_sol)
        feats[b, 25] = math.log1p(sec_since_swap)
        feats[b, 26] = math.log1p(max(cum_vol, 0.0))
        feats[b, 27] = cum_signed_vol / (cum_vol + eps)
        feats[b, 28] = (prev_close - running_peak) / (running_peak + 1e-12)
        feats[b, 29] = math.log1p(b + 1)

        close_prices[b] = prev_close
        cum_swaps_arr[b] = cum_swaps
        est_pool_sol_arr[b] = est_pool_sol
        pool_drain_arr[b] = pool_drain

    return (
        feats,
        close_prices,
        bar_sol_vols,
        cum_swaps_arr,
        bar_swaps_arr,
        est_pool_sol_arr,
        pool_drain_arr,
    )


def _robust_scale_1d(vals: np.ndarray, min_scale: float = 0.05) -> tuple[float, float]:
    """Compute robust (median, scale) with std fallback so sparse features never divide by ~0."""
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    q75, q25 = np.percentile(vals, [75, 25])
    iqr = float(q75 - q25)
    if iqr >= min_scale:
        scale = iqr
    else:
        q90, q10 = np.percentile(vals, [90, 10])
        p90_10 = float(q90 - q10) * 0.5
        std = float(np.std(vals))
        scale = max(iqr, p90_10, std, min_scale)
    return med, scale


@dataclass
class RobustFeatureScaler:
    """Zero-saturation typed train-only scaler.

    - `binary` features ({0, 1}) and `bounded` features ([-1, 1] or [0, 1]): left in natural units
      (zero IQR collapse, zero distortion).
    - `cont` / `cont_state` features: robust (median, scale) fitted on TRAIN tokens + smooth
      `asinh((x - med) / scale)` tail compression (strictly monotonic, zero hard-clipping!).
    - `cont_active` bar features: robust (median, scale) fitted EXCLUSIVELY on ACTIVE TRAIN BARS
      (`has_activity > 0.5`) + smooth `asinh`, with inactive bars cleanly set to `0.0`.
    """

    static_median: np.ndarray
    static_scale: np.ndarray
    bar_median: np.ndarray
    bar_scale: np.ndarray
    fit_num_tokens: int = 0
    fit_num_active_bars: int = 0
    scaler_version: str = "typed_asinh_v2"

    @classmethod
    def fit(
        cls,
        static_train: np.ndarray,
        bars_train: np.ndarray,
    ) -> RobustFeatureScaler:
        if static_train.ndim != 2 or bars_train.ndim != 3:
            raise ValueError("Expected static [N, F_s] and bars [N, T, F_b]")

        n_s = static_train.shape[1]
        n_b = bars_train.shape[2]
        s_med = np.zeros(n_s, dtype=np.float32)
        s_scale = np.ones(n_s, dtype=np.float32)
        for j in range(n_s):
            ftype = STATIC_FEATURE_TYPES[j] if j < len(STATIC_FEATURE_TYPES) else "cont"
            if ftype == "cont":
                m, sc = _robust_scale_1d(static_train[:, j])
                s_med[j] = m
                s_scale[j] = sc

        flat_bars = bars_train.reshape(-1, n_b)
        act_mask = flat_bars[:, 0] > 0.5
        act_bars = flat_bars[act_mask] if np.any(act_mask) else flat_bars

        b_med = np.zeros(n_b, dtype=np.float32)
        b_scale = np.ones(n_b, dtype=np.float32)
        for j in range(n_b):
            ftype = BAR_FEATURE_TYPES[j] if j < len(BAR_FEATURE_TYPES) else "cont_state"
            if ftype == "cont_active":
                m, sc = _robust_scale_1d(act_bars[:, j])
                b_med[j] = m
                b_scale[j] = sc
            elif ftype == "cont_state":
                m, sc = _robust_scale_1d(flat_bars[:, j])
                b_med[j] = m
                b_scale[j] = sc

        return cls(
            static_median=s_med,
            static_scale=s_scale,
            bar_median=b_med,
            bar_scale=b_scale,
            fit_num_tokens=int(static_train.shape[0]),
            fit_num_active_bars=int(np.sum(act_mask)),
        )

    def transform_static(self, x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float32, copy=True)
        for j in range(out.shape[-1]):
            ftype = STATIC_FEATURE_TYPES[j] if j < len(STATIC_FEATURE_TYPES) else "cont"
            if ftype == "cont":
                z = (out[..., j] - self.static_median[j]) / self.static_scale[j]
                out[..., j] = np.arcsinh(z)
        return out.astype(np.float32, copy=False)

    def transform_bars(self, x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float32, copy=True)
        active = x[..., 0] > 0.5
        for j in range(out.shape[-1]):
            ftype = BAR_FEATURE_TYPES[j] if j < len(BAR_FEATURE_TYPES) else "cont_state"
            if ftype == "cont_active":
                z = (out[..., j] - self.bar_median[j]) / self.bar_scale[j]
                out[..., j] = np.where(active, np.arcsinh(z), 0.0)
            elif ftype == "cont_state":
                z = (out[..., j] - self.bar_median[j]) / self.bar_scale[j]
                out[..., j] = np.arcsinh(z)
        return out.astype(np.float32, copy=False)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "scaler_version": self.scaler_version,
            "static_feature_names": list(STATIC_FEATURE_NAMES),
            "static_feature_types": list(STATIC_FEATURE_TYPES),
            "bar_feature_names": list(BAR_FEATURE_NAMES),
            "bar_feature_types": list(BAR_FEATURE_TYPES),
            "static_median": self.static_median.tolist(),
            "static_scale": self.static_scale.tolist(),
            "bar_median": self.bar_median.tolist(),
            "bar_scale": self.bar_scale.tolist(),
            "fit_num_tokens": self.fit_num_tokens,
            "fit_num_active_bars": self.fit_num_active_bars,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RobustFeatureScaler:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            static_median=np.asarray(payload["static_median"], dtype=np.float32),
            static_scale=np.asarray(payload.get("static_scale", payload.get("static_iqr")), dtype=np.float32),
            bar_median=np.asarray(payload["bar_median"], dtype=np.float32),
            bar_scale=np.asarray(payload.get("bar_scale", payload.get("bar_iqr")), dtype=np.float32),
            fit_num_tokens=int(payload["fit_num_tokens"]),
            fit_num_active_bars=int(payload.get("fit_num_active_bars", 0)),
            scaler_version=str(payload.get("scaler_version", "typed_asinh_v2")),
        )
