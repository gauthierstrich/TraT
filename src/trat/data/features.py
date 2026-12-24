"""Strictly causal feature extraction for pre-migration context (22 features) and post-migration bars (24 features)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STATIC_FEATURE_NAMES: tuple[str, ...] = (
    "log_grad_sol_amount",
    "log_grad_mint_amount",
    "log_init_price",
    "is_mayhem_mode",
    "has_create_record",
    "log_time_to_grad_sec",
    "log_pre_trade_count",
    "log_pre_sol_volume",
    "pre_buy_ratio",
    "log_pre_unique_traders",
    "pre_trader_concentration",
    "pre_creator_sell_ratio",
    "hour_sin",
    "hour_cos",
    # Enriched on-chain pre-migration & txmeta MEV/Jito signals (strictly <= t_grad)
    "is_token_2022",
    "creator_neq_signer",
    "pre_first_30s_vol_share",
    "pre_jito_tip_rate",
    "log_pre_total_tip_sol",
    "log_pre_mean_prio_fee_lamports",
    "log_grad_prio_fee_lamports",
    "log_pre_mean_iix_count",
)

BAR_FEATURE_NAMES: tuple[str, ...] = (
    "has_activity",
    "log_ret_1m",
    "log_price_vs_grad",
    "log_hl_range",
    "log_vwap_vs_close",
    "log_buy_vol_sol",
    "log_sell_vol_sol",
    "log_total_vol_sol",
    "order_flow_imbalance",
    "log_swap_count",
    "log_unique_traders",
    "buyer_seller_ratio",
    "whale_vol_share",
    "top_trader_share",
    "avg_trade_size_log",
    # Enriched canonical PumpSwap microstructure & organic-vs-MEV anomaly signals
    "arb_bot_vol_share",
    "log_organic_vol_sol",
    "organic_ofi",
    "buy_sell_size_log_ratio",
    "repeat_trader_ratio",
    "intra_bar_realized_vol",
    "log_cum_vol_sol",
    "cum_ofi",
    "drawdown_from_peak",
    "log_minutes_since_grad",
)

NUM_STATIC_FEATURES = len(STATIC_FEATURE_NAMES)
NUM_BAR_FEATURES = len(BAR_FEATURE_NAMES)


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal bar matrix [num_bars, NUM_BAR_FEATURES] from post-migration swaps.

    Bar b covers strictly (b * bar_seconds, (b + 1) * bar_seconds].
    No swap with rel_time > (b + 1) * bar_seconds is ever read when computing bar b.
    """
    feats = np.zeros((num_bars, NUM_BAR_FEATURES), dtype=np.float32)
    close_prices = np.full(num_bars, grad_init_price, dtype=np.float64)
    bar_sol_vols = np.zeros(num_bars, dtype=np.float64)
    cum_swaps_arr = np.zeros(num_bars, dtype=np.int64)

    max_t = float(num_bars * bar_seconds)
    valid = (rel_times_sec > 0.0) & (rel_times_sec <= max_t)
    t_arr = rel_times_sec[valid]
    p_arr = prices[valid]
    v_arr = sol_vols[valid]
    b_arr = is_buy[valid]
    tr_arr = trader_ids[valid]
    arb_arr = is_arb_bot[valid]

    if t_arr.size > 0:
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        p_arr = p_arr[order]
        v_arr = v_arr[order]
        b_arr = b_arr[order]
        tr_arr = tr_arr[order]
        arb_arr = arb_arr[order]
        bar_idx = np.clip(np.ceil(t_arr / float(bar_seconds)).astype(np.int64) - 1, 0, num_bars - 1)
    else:
        bar_idx = np.empty(0, dtype=np.int64)

    prev_close = max(grad_init_price, 1e-12)
    running_peak = prev_close
    cum_vol = 0.0
    cum_signed_vol = 0.0
    cum_swaps = 0
    seen_traders: set[int] = set()

    ptr = 0
    n_total = bar_idx.size
    eps = 1e-6

    for b in range(num_bars):
        start = ptr
        while ptr < n_total and bar_idx[ptr] == b:
            ptr += 1
        end = ptr
        n_sw = end - start

        if n_sw > 0:
            p_sl = p_arr[start:end]
            v_sl = v_arr[start:end]
            buy_sl = b_arr[start:end]
            tr_sl = tr_arr[start:end]
            arb_sl = arb_arr[start:end]

            close_p = float(p_sl[-1])
            high_p = float(np.max(p_sl))
            low_p = float(np.min(p_sl))
            tot_v = float(np.sum(v_sl))
            buy_v = float(np.sum(v_sl[buy_sl]))
            sell_v = tot_v - buy_v
            vwap_p = float(np.sum(p_sl * v_sl) / max(tot_v, 1e-12))

            # Organic vs atomic arb/MEV bot decomposition
            arb_v = float(np.sum(v_sl[arb_sl]))
            org_mask = ~arb_sl
            org_v = tot_v - arb_v
            org_buy_v = float(np.sum(v_sl[org_mask & buy_sl]))
            org_sell_v = org_v - org_buy_v
            arb_share = arb_v / (tot_v + eps)
            org_ofi = (org_buy_v - org_sell_v) / (org_v + eps)

            # Average buy vs sell trade size ratio (whale accumulation vs retail exit)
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

            # Intra-bar tick-to-tick realized volatility
            if n_sw >= 2:
                tick_log_rets = np.diff(np.log(np.maximum(p_sl, 1e-12)))
                intra_vol = float(np.std(tick_log_rets))
            else:
                intra_vol = 0.0

            running_peak = max(running_peak, high_p)
            cum_vol += tot_v
            cum_signed_vol += buy_v - sell_v
            cum_swaps += n_sw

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
            feats[b, 1] = np.clip(log_ret_1m, -5.0, 5.0)
            feats[b, 2] = np.clip(log_p_vs_grad, -10.0, 10.0)
            feats[b, 3] = np.clip(log_hl, 0.0, 5.0)
            feats[b, 4] = np.clip(log_vwap_vs_close, -3.0, 3.0)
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
            prev_close = close_p
            bar_sol_vols[b] = tot_v
        else:
            close_p = prev_close
            feats[b, 0] = 0.0
            feats[b, 1] = 0.0
            feats[b, 2] = np.clip(
                math.log(max(close_p, 1e-12) / max(grad_init_price, 1e-12)), -10.0, 10.0
            )
            bar_sol_vols[b] = 0.0

        # Cumulative strictly causal state features updated for every bar
        feats[b, 21] = math.log1p(max(cum_vol, 0.0))
        feats[b, 22] = cum_signed_vol / (cum_vol + eps)
        feats[b, 23] = (prev_close - running_peak) / (running_peak + 1e-12)
        feats[b, 24] = math.log1p(b + 1)

        close_prices[b] = prev_close
        cum_swaps_arr[b] = cum_swaps

    return feats, close_prices, bar_sol_vols, cum_swaps_arr


@dataclass
class RobustFeatureScaler:
    """Train-only robust median/IQR scaler with outlier clipping (zero test leakage)."""

    static_median: np.ndarray
    static_iqr: np.ndarray
    bar_median: np.ndarray
    bar_iqr: np.ndarray
    clip_value: float = 8.0
    fit_num_tokens: int = 0

    @classmethod
    def fit(
        cls,
        static_train: np.ndarray,
        bars_train: np.ndarray,
        clip_value: float = 8.0,
    ) -> RobustFeatureScaler:
        if static_train.ndim != 2 or bars_train.ndim != 3:
            raise ValueError("Expected static [N, F_s] and bars [N, T, F_b]")
        s_med = np.median(static_train, axis=0).astype(np.float32)
        s_q75, s_q25 = np.percentile(static_train, [75, 25], axis=0)
        s_iqr = np.maximum(s_q75 - s_q25, 1e-3).astype(np.float32)

        flat_bars = bars_train.reshape(-1, bars_train.shape[-1])
        b_med = np.median(flat_bars, axis=0).astype(np.float32)
        b_q75, b_q25 = np.percentile(flat_bars, [75, 25], axis=0)
        b_iqr = np.maximum(b_q75 - b_q25, 1e-3).astype(np.float32)

        return cls(
            static_median=s_med,
            static_iqr=s_iqr,
            bar_median=b_med,
            bar_iqr=b_iqr,
            clip_value=clip_value,
            fit_num_tokens=int(static_train.shape[0]),
        )

    def transform_static(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.static_median) / self.static_iqr
        return np.clip(z, -self.clip_value, self.clip_value).astype(np.float32)

    def transform_bars(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.bar_median) / self.bar_iqr
        return np.clip(z, -self.clip_value, self.clip_value).astype(np.float32)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "static_feature_names": list(STATIC_FEATURE_NAMES),
            "bar_feature_names": list(BAR_FEATURE_NAMES),
            "static_median": self.static_median.tolist(),
            "static_iqr": self.static_iqr.tolist(),
            "bar_median": self.bar_median.tolist(),
            "bar_iqr": self.bar_iqr.tolist(),
            "clip_value": self.clip_value,
            "fit_num_tokens": self.fit_num_tokens,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> RobustFeatureScaler:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            static_median=np.asarray(payload["static_median"], dtype=np.float32),
            static_iqr=np.asarray(payload["static_iqr"], dtype=np.float32),
            bar_median=np.asarray(payload["bar_median"], dtype=np.float32),
            bar_iqr=np.asarray(payload["bar_iqr"], dtype=np.float32),
            clip_value=float(payload["clip_value"]),
            fit_num_tokens=int(payload["fit_num_tokens"]),
        )
