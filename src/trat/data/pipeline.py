"""Streaming, chunked low-RAM Polars ETL pipeline with zero selection bias & ledger ordering."""

from __future__ import annotations

import gc
import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from trat.audit.stage0_raw import detect_subsumed_shards
from trat.config import ExperimentConfig
from trat.data.features import (
    BAR_FEATURE_NAMES,
    NUM_BAR_FEATURES,
    NUM_STATIC_FEATURES,
    STATIC_FEATURE_NAMES,
    RobustFeatureScaler,
    compute_causal_bars_from_swaps,
)
from trat.data.schemas import (
    LAMPORTS_PER_SOL,
    read_graduate_shards,
    scan_create_shard,
    scan_post_migration_swaps_shard,
    scan_trade_shard,
    scan_txmeta_shard,
)
from trat.data.splits import SplitBoundaries, assign_chronological_splits_with_embargo
from trat.provenance import ProvenanceReceipt, discover_table_shards, verify_dataset_provenance


def _current_peak_rss_gb() -> float:
    """Return process peak resident memory in GB (macOS returns bytes, Linux returns KB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 ** 3)
    return rss / (1024.0 ** 2)


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


@dataclass
class BuiltDatasetArtifacts:
    processed_dir: Path
    tokens_path: Path
    decisions_path: Path
    tensors_path: Path
    scaler_path: Path
    manifest_path: Path
    sample_raw_swaps_path: Path
    split_boundaries: SplitBoundaries
    summary: dict[str, Any]


def _shard_time_bounds(path: Path) -> tuple[datetime, datetime]:
    pf = pq.ParquetFile(path)
    bt_idx = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))].index("block_time")
    t_min = None
    t_max = None
    for rg in range(pf.metadata.num_row_groups):
        st = pf.metadata.row_group(rg).column(bt_idx).statistics
        if st and st.has_min_max:
            t_min = st.min if t_min is None or st.min < t_min else t_min
            t_max = st.max if t_max is None or st.max > t_max else t_max
    assert t_min is not None and t_max is not None
    if t_min.tzinfo is None:
        t_min = t_min.replace(tzinfo=timezone.utc)
    if t_max.tzinfo is None:
        t_max = t_max.replace(tzinfo=timezone.utc)
    return t_min, t_max


def compute_decision_labels_for_token(
    rel_times_sec: np.ndarray,
    prices: np.ndarray,
    sol_vols: np.ndarray,
    bar_close_prices: np.ndarray,
    bar_sol_volumes: np.ndarray,
    cum_swaps: np.ndarray,
    bar_swaps: np.ndarray,
    est_pool_sol_reserves: np.ndarray,
    pool_token_drain_ratios: np.ndarray,
    decision_bars: list[int],
    bar_seconds: int,
    horizon_bars: int,
    execution_delay_seconds: int,
    execution_window_seconds: int,
    min_cum_sol_volume: float,
    min_cum_swaps: int,
    min_recent_5m_swaps: int,
    rug_drawdown_threshold: float,
) -> list[dict[str, Any]]:
    """Compute strictly post-decision, delay-buffered execution prices & forward labels.

    ZERO SELECTION BIAS GUARANTEE:
      - Eligibility at decision_bar `b` depends EXCLUSIVELY on causal past state <= t_dec:
            past_cum_vol >= min_cum_sol_volume
            AND past_cum_swaps >= min_cum_swaps
            AND recent_5m_swaps (bars b-4..b) >= min_recent_5m_swaps
      - We NEVER drop a decision if no external swap occurs in the future window
        [t_dec + delay, t_dec + delay + exec_window]. On an AMM (PumpSwap), our buy still
        executes at `entry_start` against the last observed AMM price with `entry_has_live_swap=False`
        so downstream backtests apply realistic AMM impact + illiquidity penalties!
    """
    records: list[dict[str, Any]] = []
    cum_vol_bars = np.cumsum(bar_sol_volumes)
    horizon_sec = float(horizon_bars * bar_seconds)
    recent_window_bars = max(1, int(round(300.0 / float(bar_seconds))))

    for b in decision_bars:
        t_dec = float((b + 1) * bar_seconds)
        entry_start = t_dec + float(execution_delay_seconds)
        entry_end = entry_start + float(execution_window_seconds)
        exit_start = entry_start + horizon_sec
        exit_end = exit_start + float(execution_window_seconds)

        # Strictly causal eligibility checks (ONLY information <= t_dec!)
        past_cum_vol = float(cum_vol_bars[b])
        past_cum_sw = int(cum_swaps[b])
        recent_sw = int(np.sum(bar_swaps[max(0, b - recent_window_bars + 1) : b + 1]))
        if (
            past_cum_vol < min_cum_sol_volume
            or past_cum_sw < min_cum_swaps
            or recent_sw < min_recent_5m_swaps
        ):
            continue

        # Entry fill price in [entry_start, entry_end], or AMM fallback if no external swap occurs
        e_mask = (rel_times_sec >= entry_start) & (rel_times_sec <= entry_end)
        if np.any(e_mask):
            e_prices = prices[e_mask]
            e_vols = sol_vols[e_mask]
            e_times = rel_times_sec[e_mask]
            entry_sol_vol = float(np.sum(e_vols))
            entry_price = float(np.sum(e_prices * e_vols) / max(entry_sol_vol, 1e-12))
            entry_fill_rel_sec = float(e_times[0])
            entry_has_live_swap = True
        else:
            # AMM fallback: order hits pool at `entry_start` at last observed pool price <= entry_start
            before_entry = (rel_times_sec > 0.0) & (rel_times_sec < entry_start)
            if np.any(before_entry):
                entry_price = float(prices[int(np.where(before_entry)[0][-1])])
            else:
                entry_price = float(bar_close_prices[b])
            entry_sol_vol = 0.0
            entry_fill_rel_sec = entry_start
            entry_has_live_swap = False

        # Exit fill price in [exit_start, exit_end], with conservative haircut when illiquid/rugged
        x_mask = (rel_times_sec >= exit_start) & (rel_times_sec <= exit_end)
        if np.any(x_mask):
            x_prices = prices[x_mask]
            x_vols = sol_vols[x_mask]
            exit_sol_vol = float(np.sum(x_vols))
            exit_price = float(np.sum(x_prices * x_vols) / max(exit_sol_vol, 1e-12))
            exit_has_live_swap = True
            exit_stale_sec = 0.0
        else:
            between_mask = (rel_times_sec > entry_end) & (rel_times_sec < exit_start)
            if np.any(between_mask):
                last_idx = int(np.where(between_mask)[0][-1])
                last_p = float(prices[last_idx])
                exit_stale_sec = float(exit_start - rel_times_sec[last_idx])
                haircut = 0.70 if exit_stale_sec > 600.0 else 0.90
                exit_price = last_p * haircut
            else:
                exit_stale_sec = horizon_sec
                exit_price = entry_price * 0.25
            exit_sol_vol = 0.0
            exit_has_live_swap = False

        path_mask = (rel_times_sec >= entry_start) & (rel_times_sec <= exit_end)
        if np.any(path_mask):
            min_path_price = float(np.min(prices[path_mask]))
            max_path_price = float(np.max(prices[path_mask]))
        else:
            min_path_price = min(entry_price, exit_price)
            max_path_price = max(entry_price, exit_price)

        min_path_price = min(min_path_price, exit_price)
        mae = (min_path_price - entry_price) / max(entry_price, 1e-12)
        mfe = (max_path_price - entry_price) / max(entry_price, 1e-12)

        gross_simple_ret = (exit_price - entry_price) / max(entry_price, 1e-12)
        gross_log_ret = math.log(max(exit_price, 1e-12) / max(entry_price, 1e-12))
        is_rug = (
            1.0
            if (mae <= rug_drawdown_threshold or (not exit_has_live_swap and exit_stale_sec > 900.0))
            else 0.0
        )

        records.append(
            {
                "decision_bar": int(b),
                "decision_rel_sec": t_dec,
                "entry_fill_rel_sec": entry_fill_rel_sec,
                "exit_target_rel_sec": exit_start,
                "decision_close_price": float(bar_close_prices[b]),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "entry_window_sol_vol": entry_sol_vol,
                "exit_window_sol_vol": exit_sol_vol,
                "entry_has_live_swap": entry_has_live_swap,
                "exit_has_live_swap": exit_has_live_swap,
                "exit_stale_sec": exit_stale_sec,
                "past_cum_sol_vol": past_cum_vol,
                "past_cum_swaps": past_cum_sw,
                "recent_5m_swaps": recent_sw,
                "est_pool_sol_reserve": float(est_pool_sol_reserves[b]),
                "pool_token_drain_ratio": float(pool_token_drain_ratios[b]),
                "gross_simple_ret": gross_simple_ret,
                "gross_log_ret": gross_log_ret,
                "mae": mae,
                "mfe": mfe,
                "is_rug": is_rug,
            }
        )

    return records


def build_post_migration_dataset(
    cfg: ExperimentConfig,
    project_root: Path | None = None,
    receipt: ProvenanceReceipt | None = None,
    chunk_size_tokens: int = 1500,
) -> BuiltDatasetArtifacts:
    """Build leakage-free post-migration tensors & labels using chunked low-RAM streaming."""
    t_etl_start = time.perf_counter()
    receipt = receipt or verify_dataset_provenance(cfg.provenance, project_root=project_root)

    swap_shards_all = discover_table_shards("swap", receipt)
    grad_shards_all = discover_table_shards("graduate", receipt)
    create_shards_all = discover_table_shards("create", receipt)
    trade_shards_all = discover_table_shards("trade", receipt)
    txmeta_shards_all = discover_table_shards("txmeta", receipt)

    # Automatically skip subsumed swap shards (e.g. shard 0 and shard 14) to save I/O & prevent dupes
    subsumed_swap_idx = {item["subsumed_idx"] for item in detect_subsumed_shards(swap_shards_all)}
    start_i = cfg.data.shard_slice_start
    end_i = cfg.data.shard_slice_end
    raw_slice = list(enumerate(swap_shards_all))[start_i:end_i]
    swap_shards = [p for idx, p in raw_slice if idx not in subsumed_swap_idx]
    if not swap_shards:
        raise ValueError(f"Empty swap shard slice [{start_i}:{end_i}] after skipping subsumed shards.")

    print(
        f"[ETL] Indexing Parquet footers across {len(swap_shards)} swap (skipped subsumed {sorted(subsumed_swap_idx)}), "
        f"{len(trade_shards_all)} trade, {len(txmeta_shards_all)} txmeta shards..."
    )
    swap_bounds = [(p, *_shard_time_bounds(p)) for p in swap_shards]
    trade_bounds = [(p, *_shard_time_bounds(p)) for p in trade_shards_all]
    txmeta_bounds = [(p, *_shard_time_bounds(p)) for p in txmeta_shards_all]

    swap_t_min = min(b[1] for b in swap_bounds)
    swap_t_max = max(b[2] for b in swap_bounds)

    total_needed_sec = (
        (cfg.data.max_obs_bars + cfg.data.horizon_bars) * cfg.data.bar_seconds
        + cfg.data.execution_delay_seconds
        + cfg.data.execution_window_seconds
        + 120
    )
    grad_t_max_allowed = swap_t_max - timedelta(seconds=total_needed_sec)

    # 1. Load canonical deduplicated graduated tokens inside [swap_t_min, grad_t_max_allowed]
    grad_df = read_graduate_shards(grad_shards_all)
    grad_df = (
        grad_df.filter(
            (pl.col("block_time") >= swap_t_min) & (pl.col("block_time") <= grad_t_max_allowed)
        )
        .sort(["block_time", "slot", "tx_index", "mint"])
    )

    if cfg.data.max_tokens_per_run is not None and grad_df.height > cfg.data.max_tokens_per_run:
        grad_df = grad_df.head(cfg.data.max_tokens_per_run)

    if grad_df.height < 30:
        raise RuntimeError(
            f"Only {grad_df.height} graduated tokens found inside [{swap_t_min}, {grad_t_max_allowed}]."
        )

    # 2. Assign chronological splits WITH embargo across the full selected token universe
    grad_times_list: list[datetime] = grad_df["block_time"].to_list()
    split_labels, split_bounds = assign_chronological_splits_with_embargo(
        grad_times=grad_times_list,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        embargo_minutes=cfg.data.embargo_minutes,
    )
    grad_df = grad_df.with_columns(pl.Series("split", split_labels.tolist()))

    # 2b. Pre-index lightweight `create` records ONCE across all shards (eliminates 72h truncation!)
    all_target_mints = grad_df["mint"].to_list()
    create_max_t = grad_df["block_time"].max()
    create_frames_all: list[pl.DataFrame] = []
    subsumed_create_idx = {item["subsumed_idx"] for item in detect_subsumed_shards(create_shards_all)}
    for idx, p in enumerate(create_shards_all):
        if idx in subsumed_create_idx:
            continue
        c_min, _ = _shard_time_bounds(p)
        if c_min > create_max_t:
            continue
        part = scan_create_shard(p, all_target_mints)
        if part.height > 0:
            create_frames_all.append(part)

    if create_frames_all:
        create_all_df = (
            pl.concat(create_frames_all, how="vertical")
            .sort(["slot", "block_time"])
            .unique(subset=["mint"], keep="first")
            .rename(
                {
                    "block_time": "create_block_time",
                    "slot": "create_slot",
                    "creator": "create_creator",
                }
            )
        )
    else:
        create_all_df = pl.DataFrame(
            schema={
                "mint": pl.String,
                "create_block_time": pl.Datetime("us", "UTC"),
                "create_slot": pl.Int64,
                "create_creator": pl.String,
                "is_mayhem_mode": pl.Boolean,
                "is_token_2022": pl.Boolean,
                "creator_neq_signer": pl.Boolean,
                "token_total_supply": pl.Int64,
            }
        )
    del create_frames_all

    num_tokens = grad_df.height
    num_bars = cfg.data.max_obs_bars
    static_raw = np.zeros((num_tokens, NUM_STATIC_FEATURES), dtype=np.float32)
    bars_raw = np.zeros((num_tokens, num_bars, NUM_BAR_FEATURES), dtype=np.float32)

    decision_bars = list(
        range(cfg.data.min_obs_bars - 1, cfg.data.max_obs_bars, cfg.data.decision_stride_bars)
    )

    decision_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    audit_swap_samples: list[pl.DataFrame] = []
    audit_target_count = max(cfg.audit.causality_sample_tokens * 2, 40)
    audit_collected_mints = 0

    n_chunks = math.ceil(num_tokens / chunk_size_tokens)
    total_bytes_scanned = 0
    total_swaps_processed = 0
    tokens_done = 0

    print(
        f"[ETL] Starting low-RAM chunked build: {num_tokens:,} tokens in {n_chunks} chunk(s) "
        f"| features: static={NUM_STATIC_FEATURES}, bar={NUM_BAR_FEATURES} "
        f"| min_swap_sol={cfg.data.min_swap_sol_vol}"
    )

    pbar = tqdm(
        total=num_tokens,
        desc="ETL Pumpfun_v2 -> Tensors",
        unit="tok",
        dynamic_ncols=True,
    )

    subsumed_trade_idx = {item["subsumed_idx"] for item in detect_subsumed_shards(trade_shards_all)}

    for chunk_i in range(n_chunks):
        c_start = chunk_i * chunk_size_tokens
        c_end = min(num_tokens, c_start + chunk_size_tokens)
        chunk_grad = grad_df.slice(c_start, c_end - c_start)
        chunk_mints = chunk_grad["mint"].to_list()
        c_first_t = chunk_grad["block_time"].min()
        c_last_t = chunk_grad["block_time"].max()

        create_df = create_all_df.filter(pl.col("mint").is_in(chunk_mints))

        # 3b. Pre-migration bonding-curve trades strictly <= (grad_slot, grad_tx_index) + txmeta
        grad_cut = chunk_grad.select(
            [
                "mint",
                pl.col("block_time").alias("grad_block_time"),
                pl.col("slot").alias("grad_slot"),
                pl.col("tx_index").alias("grad_tx_index"),
                pl.col("signature").alias("grad_signature"),
            ]
        ).join(
            create_df.select(["mint", "create_block_time", "create_slot", "create_creator"]),
            on="mint",
            how="left",
        )

        # Look back dynamically using actual earliest create_block_time in this chunk (capped at 7 days)
        earliest_create = create_df["create_block_time"].min() if create_df.height > 0 else None
        trade_lookback_start = (
            max(earliest_create - timedelta(minutes=5), c_first_t - timedelta(days=7))
            if earliest_create is not None
            else c_first_t - timedelta(hours=48)
        )

        trade_frames: list[pl.DataFrame] = []
        for t_idx, (p, tr_min, tr_max) in enumerate(trade_bounds):
            if t_idx in subsumed_trade_idx:
                continue
            if tr_min > c_last_t or tr_max < trade_lookback_start:
                continue
            total_bytes_scanned += p.stat().st_size
            part = scan_trade_shard(p, chunk_mints)
            if part.height > 0:
                trade_frames.append(part)

        if trade_frames:
            trades_chunk = (
                pl.concat(trade_frames, how="vertical")
                .unique(subset=["signature", "tx_index", "mint", "sol_amount", "token_amount"])
                .join(grad_cut, on="mint", how="inner")
                .filter(
                    (pl.col("slot") < pl.col("grad_slot"))
                    | (
                        (pl.col("slot") == pl.col("grad_slot"))
                        & (
                            pl.col("grad_tx_index").is_null()
                            | (pl.col("tx_index") <= pl.col("grad_tx_index"))
                        )
                    )
                )
                .with_columns((pl.col("sol_amount").cast(pl.Float64) / LAMPORTS_PER_SOL).alias("sol_f"))
            )
            tr_sigs = trades_chunk["signature"].unique().to_list()
        else:
            trades_chunk = None
            tr_sigs = []

        grad_sigs = chunk_grad["signature"].unique().to_list()
        needed_tx_sigs = list(set(tr_sigs) | set(grad_sigs))

        txm_frames: list[pl.DataFrame] = []
        if needed_tx_sigs:
            for p, tm_min, tm_max in txmeta_bounds:
                if tm_min > c_last_t + timedelta(minutes=5) or tm_max < trade_lookback_start:
                    continue
                total_bytes_scanned += p.stat().st_size
                part = scan_txmeta_shard(p, needed_tx_sigs)
                if part.height > 0:
                    txm_frames.append(part)

        if txm_frames:
            txm_df = pl.concat(txm_frames, how="vertical").unique(subset=["signature"], keep="first")
        else:
            txm_df = pl.DataFrame(
                schema={
                    "signature": pl.String,
                    "priority_fee": pl.Int64,
                    "tip_amount": pl.Int64,
                    "ix_count": pl.Int64,
                    "iix_count": pl.Int64,
                }
            )
        del txm_frames

        grad_txm = (
            chunk_grad.select(["mint", "signature"])
            .join(
                txm_df.select(["signature", pl.col("priority_fee").alias("grad_prio_fee")]),
                on="signature",
                how="left",
            )
            .select(["mint", pl.col("grad_prio_fee").fill_null(0)])
        )

        if trades_chunk is not None and trades_chunk.height > 0:
            trades_enriched = trades_chunk.join(txm_df, on="signature", how="left").with_columns(
                pl.col("priority_fee").fill_null(0).cast(pl.Float64),
                pl.col("tip_amount").fill_null(0).cast(pl.Float64),
                pl.col("iix_count").fill_null(0).cast(pl.Float64),
                (
                    pl.col("create_block_time").is_not_null()
                    & ((pl.col("block_time") - pl.col("create_block_time")).dt.total_seconds() <= 30)
                ).alias("in_first_30s"),
                (
                    (pl.col("grad_block_time") - pl.col("block_time")).dt.total_seconds() <= 30
                ).alias("in_last_30s"),
                (
                    pl.col("create_slot").is_not_null()
                    & (pl.col("slot") == pl.col("create_slot"))
                ).alias("in_create_slot"),
                (
                    (~pl.col("is_buy"))
                    & (
                        (pl.col("trade_user") == pl.col("creator"))
                        | (
                            pl.col("create_creator").is_not_null()
                            & (pl.col("trade_user") == pl.col("create_creator"))
                        )
                    )
                ).alias("is_creator_sell"),
            )
            per_trader = trades_enriched.group_by(["mint", "trade_user"]).agg(pl.col("sol_f").sum().alias("u_vol"))
            top_trader = per_trader.group_by("mint").agg(pl.col("u_vol").max().alias("pre_top_trader_sol"))
            pre_agg = (
                trades_enriched.group_by("mint")
                .agg(
                    pl.len().alias("pre_trade_count"),
                    pl.col("sol_f").sum().alias("pre_sol_volume"),
                    pl.col("sol_f").filter(pl.col("is_buy")).sum().fill_null(0.0).alias("pre_buy_sol"),
                    pl.col("sol_f").filter(pl.col("in_first_30s")).sum().fill_null(0.0).alias("pre_first_30s_sol"),
                    pl.col("sol_f").filter(pl.col("in_last_30s")).sum().fill_null(0.0).alias("pre_last_30s_sol"),
                    pl.col("sol_f").filter(pl.col("in_create_slot")).sum().fill_null(0.0).alias("pre_create_slot_sol"),
                    pl.col("trade_user").n_unique().alias("pre_unique_traders"),
                    pl.col("sol_f").filter(pl.col("is_creator_sell")).sum().fill_null(0.0).alias("pre_creator_sell_sol"),
                    (pl.col("tip_amount") > 0).mean().fill_null(0.0).alias("pre_jito_tip_rate"),
                    (pl.col("tip_amount").sum() / LAMPORTS_PER_SOL).fill_null(0.0).alias("pre_total_tip_sol"),
                    pl.col("priority_fee").mean().fill_null(0.0).alias("pre_mean_prio_fee"),
                    pl.col("iix_count").mean().fill_null(0.0).alias("pre_mean_iix_count"),
                )
                .join(top_trader, on="mint", how="left")
            )
            del trades_enriched, per_trader, top_trader
        else:
            pre_agg = pl.DataFrame(
                schema={
                    "mint": pl.String,
                    "pre_trade_count": pl.UInt32,
                    "pre_sol_volume": pl.Float64,
                    "pre_buy_sol": pl.Float64,
                    "pre_first_30s_sol": pl.Float64,
                    "pre_last_30s_sol": pl.Float64,
                    "pre_create_slot_sol": pl.Float64,
                    "pre_unique_traders": pl.UInt32,
                    "pre_creator_sell_sol": pl.Float64,
                    "pre_jito_tip_rate": pl.Float64,
                    "pre_total_tip_sol": pl.Float64,
                    "pre_mean_prio_fee": pl.Float64,
                    "pre_mean_iix_count": pl.Float64,
                    "pre_top_trader_sol": pl.Float64,
                }
            )
        del trade_frames, trades_chunk, txm_df

        # 3c. Post-migration canonical PumpSwap swaps strictly > (grad_slot, grad_tx_index)
        chunk_bounds = chunk_grad.select(
            [
                "mint",
                pl.col("pool").alias("grad_pool"),
                pl.col("block_time").alias("grad_block_time"),
                pl.col("slot").alias("grad_slot"),
                pl.col("tx_index").alias("grad_tx_index"),
                (pl.col("block_time") + pl.duration(seconds=total_needed_sec)).alias("max_needed_time"),
            ]
        )
        swap_frames: list[pl.DataFrame] = []
        for p, s_min, s_max in swap_bounds:
            if s_max < c_first_t - timedelta(seconds=10) or s_min > c_last_t + timedelta(seconds=total_needed_sec):
                continue
            total_bytes_scanned += p.stat().st_size
            part = scan_post_migration_swaps_shard(
                p, chunk_bounds, min_swap_sol_vol=cfg.data.min_swap_sol_vol
            )
            if part.height > 0:
                swap_frames.append(part)

        if swap_frames:
            swaps_chunk = (
                pl.concat(swap_frames, how="vertical")
                .unique(subset=["signature", "tx_index", "pool", "mint", "is_buy", "sol_vol", "token_vol"])
                .sort(["mint", "slot", "tx_index", "signature"])
            )
            total_swaps_processed += swaps_chunk.height
            swaps_by_mint: dict[str, pl.DataFrame] = {
                k[0]: df for k, df in swaps_chunk.partition_by("mint", as_dict=True).items()
            }
            del swaps_chunk
        else:
            swaps_by_mint = {}
        del swap_frames

        meta_chunk = (
            chunk_grad.join(create_df, on="mint", how="left")
            .join(pre_agg, on="mint", how="left")
            .join(grad_txm, on="mint", how="left")
            .sort(["block_time", "slot", "tx_index", "mint"])
        )

        for local_i, row in enumerate(meta_chunk.iter_rows(named=True)):
            tok_idx = c_start + local_i
            mint = row["mint"]
            pool = row["pool"]
            grad_bt: datetime = row["block_time"]
            grad_slot = int(row["slot"])
            grad_tx_idx = int(row["tx_index"]) if row["tx_index"] is not None else -1
            split_name = str(row["split"])

            grad_sol = float(row["sol_amount"]) / LAMPORTS_PER_SOL
            grad_mint_amt = float(row["mint_amount"]) / 1e6
            init_price = max(grad_sol / max(grad_mint_amt, 1e-9), 1e-12)

            create_bt = row.get("create_block_time")
            has_create = 1.0 if create_bt is not None else 0.0
            time_to_grad = max(0.0, (grad_bt - create_bt).total_seconds()) if create_bt is not None else 0.0
            is_mayhem = 1.0 if row.get("is_mayhem_mode") else 0.0
            is_tok2022 = 1.0 if row.get("is_token_2022") else 0.0
            creator_neq = 1.0 if row.get("creator_neq_signer") else 0.0

            pre_n = float(row.get("pre_trade_count") or 0.0)
            pre_vol = float(row.get("pre_sol_volume") or 0.0)
            pre_buy = float(row.get("pre_buy_sol") or 0.0)
            pre_30s = float(row.get("pre_first_30s_sol") or 0.0)
            pre_last_30s = float(row.get("pre_last_30s_sol") or 0.0)
            pre_cslot_sol = float(row.get("pre_create_slot_sol") or 0.0)
            pre_uniq = float(row.get("pre_unique_traders") or 0.0)
            pre_top = float(row.get("pre_top_trader_sol") or 0.0)
            pre_cr_sell = float(row.get("pre_creator_sell_sol") or 0.0)
            pre_tip_rate = float(row.get("pre_jito_tip_rate") or 0.0)
            pre_tip_sol = float(row.get("pre_total_tip_sol") or 0.0)
            pre_prio = float(row.get("pre_mean_prio_fee") or 0.0)
            grad_prio = float(row.get("grad_prio_fee") or 0.0)
            pre_iix = float(row.get("pre_mean_iix_count") or 0.0)

            hour_angle = 2.0 * math.pi * (grad_bt.hour + grad_bt.minute / 60.0) / 24.0

            static_raw[tok_idx] = np.array(
                [
                    math.log1p(max(grad_sol, 0.0)),
                    math.log1p(max(grad_mint_amt, 0.0)),
                    math.log(init_price),
                    is_mayhem,
                    has_create,
                    math.log1p(time_to_grad),
                    math.log1p(pre_n),
                    math.log1p(pre_vol),
                    pre_buy / (pre_vol + 1e-6),
                    math.log1p(pre_uniq),
                    pre_top / (pre_vol + 1e-6),
                    min(pre_cr_sell / (pre_vol + 1e-6), 1.0),
                    math.sin(hour_angle),
                    math.cos(hour_angle),
                    is_tok2022,
                    creator_neq,
                    min(pre_30s / (pre_vol + 1e-6), 1.0),
                    min(pre_last_30s / (pre_vol + 1e-6), 1.0),
                    min(pre_cslot_sol / (pre_vol + 1e-6), 1.0),
                    pre_tip_rate,
                    math.log1p(max(pre_tip_sol, 0.0)),
                    math.log1p(max(pre_prio, 0.0)),
                    math.log1p(max(grad_prio, 0.0)),
                    math.log1p(max(pre_iix, 0.0)),
                ],
                dtype=np.float32,
            )

            tok_swaps = swaps_by_mint.get(mint)
            if tok_swaps is not None and tok_swaps.height > 0:
                grad_us = int(grad_bt.timestamp() * 1_000_000)
                bt_us = tok_swaps["block_time"].dt.epoch("us").to_numpy()
                rel_sec = (bt_us - grad_us).astype(np.float64) / 1_000_000.0
                slots_arr = tok_swaps["slot"].to_numpy().astype(np.int64)
                txi_arr = tok_swaps["tx_index"].to_numpy().astype(np.int64)
                prices = tok_swaps["price_sol"].to_numpy().astype(np.float64)
                vols = tok_swaps["sol_vol"].to_numpy().astype(np.float64)
                tok_vols = tok_swaps["token_vol"].to_numpy().astype(np.float64)
                is_buy_arr = tok_swaps["is_buy"].to_numpy().astype(bool)
                is_same_slot_arr = tok_swaps["is_same_grad_slot"].to_numpy().astype(bool)
                trader_codes = (
                    tok_swaps["trader"].fill_null("unknown").cast(pl.Categorical).to_physical().to_numpy()
                )
                is_arb_arr = tok_swaps["is_arb_bot"].to_numpy().astype(bool)
                n_post_swaps = int(tok_swaps.height)

                if audit_collected_mints < audit_target_count and n_post_swaps >= 25:
                    audit_swap_samples.append(tok_swaps)
                    audit_collected_mints += 1
            else:
                rel_sec = np.empty(0, dtype=np.float64)
                slots_arr = np.empty(0, dtype=np.int64)
                txi_arr = np.empty(0, dtype=np.int64)
                prices = np.empty(0, dtype=np.float64)
                vols = np.empty(0, dtype=np.float64)
                tok_vols = np.empty(0, dtype=np.float64)
                is_buy_arr = np.empty(0, dtype=bool)
                is_same_slot_arr = np.empty(0, dtype=bool)
                trader_codes = np.empty(0, dtype=np.int64)
                is_arb_arr = np.empty(0, dtype=bool)
                n_post_swaps = 0

            (
                bar_mat,
                close_p,
                bar_vols,
                cum_sw,
                bar_sw,
                est_pool_sol,
                pool_drain,
            ) = compute_causal_bars_from_swaps(
                rel_times_sec=rel_sec,
                prices=prices,
                sol_vols=vols,
                is_buy=is_buy_arr,
                trader_ids=trader_codes,
                is_arb_bot=is_arb_arr,
                grad_init_price=init_price,
                num_bars=num_bars,
                bar_seconds=cfg.data.bar_seconds,
                slots=slots_arr,
                tx_indices=txi_arr,
                token_vols=tok_vols,
                is_same_grad_slot=is_same_slot_arr,
                grad_sol_amount=grad_sol,
                grad_mint_amount=grad_mint_amt,
            )
            bars_raw[tok_idx] = bar_mat

            token_rows.append(
                {
                    "token_idx": tok_idx,
                    "mint": mint,
                    "pool": pool,
                    "grad_block_time": grad_bt,
                    "grad_slot": grad_slot,
                    "grad_tx_index": grad_tx_idx,
                    "grad_init_price": init_price,
                    "grad_sol_amount": grad_sol,
                    "grad_mint_amount": grad_mint_amt,
                    "split": split_name,
                    "post_migration_swaps_in_window": n_post_swaps,
                }
            )

            if split_name == "embargo" or n_post_swaps == 0:
                continue

            # Effective relative seconds with same-slot jitter normalized cleanly for labels
            eff_rel_sec = np.where(is_same_slot_arr & (rel_sec <= 0.0), 1e-3, rel_sec)
            decs = compute_decision_labels_for_token(
                rel_times_sec=eff_rel_sec,
                prices=prices,
                sol_vols=vols,
                bar_close_prices=close_p,
                bar_sol_volumes=bar_vols,
                cum_swaps=cum_sw,
                bar_swaps=bar_sw,
                est_pool_sol_reserves=est_pool_sol,
                pool_token_drain_ratios=pool_drain,
                decision_bars=decision_bars,
                bar_seconds=cfg.data.bar_seconds,
                horizon_bars=cfg.data.horizon_bars,
                execution_delay_seconds=cfg.data.execution_delay_seconds,
                execution_window_seconds=cfg.data.execution_window_seconds,
                min_cum_sol_volume=cfg.data.min_cum_sol_volume,
                min_cum_swaps=cfg.data.min_cum_swaps,
                min_recent_5m_swaps=cfg.data.min_recent_5m_swaps,
                rug_drawdown_threshold=cfg.data.rug_drawdown_threshold,
            )
            for d in decs:
                d["token_idx"] = tok_idx
                d["mint"] = mint
                d["pool"] = pool
                d["grad_block_time"] = grad_bt
                d["decision_block_time"] = grad_bt + timedelta(seconds=float(d["decision_rel_sec"]))
                d["entry_fill_block_time"] = grad_bt + timedelta(seconds=float(d["entry_fill_rel_sec"]))
                d["split"] = split_name
                decision_rows.append(d)

        chunk_len = c_end - c_start
        tokens_done += chunk_len
        elapsed = max(time.perf_counter() - t_etl_start, 1e-6)
        tok_per_s = tokens_done / elapsed
        mb_per_s = (total_bytes_scanned / 1e6) / elapsed
        eta_sec = (num_tokens - tokens_done) / max(tok_per_s, 1e-6)
        rss_gb = _current_peak_rss_gb()

        pbar.update(chunk_len)
        pbar.set_postfix(
            chunk=f"{chunk_i + 1}/{n_chunks}",
            io=f"{mb_per_s:.0f}MB/s",
            swaps=f"{total_swaps_processed / 1e6:.2f}M",
            ram_peak=f"{rss_gb:.2f}GB",
            eta=_fmt_duration(eta_sec),
        )

        del swaps_by_mint, meta_chunk, create_df, pre_agg, grad_txm
        gc.collect()

    pbar.close()
    total_elapsed = time.perf_counter() - t_etl_start
    print(
        f"[ETL] Completed {num_tokens:,} tokens ({len(decision_rows):,} decisions, "
        f"{total_swaps_processed:,} canonical swaps) in {_fmt_duration(total_elapsed)} "
        f"| throughput={num_tokens / max(total_elapsed, 1e-6):.1f} tok/s, "
        f"I/O={(total_bytes_scanned / 1e6) / max(total_elapsed, 1e-6):.1f} MB/s, "
        f"peak_RAM={_current_peak_rss_gb():.2f} GB"
    )

    # 4. Fit zero-saturation typed scaler EXCLUSIVELY on TRAIN tokens (zero val/test leakage!)
    train_mask = split_labels == "train"
    scaler = RobustFeatureScaler.fit(static_raw[train_mask], bars_raw[train_mask])
    static_scaled = scaler.transform_static(static_raw)
    bars_scaled = scaler.transform_bars(bars_raw)

    # 5. Persist compact artifacts
    out_dir = Path(cfg.data.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = out_dir / "tokens.parquet"
    decisions_path = out_dir / "decisions.parquet"
    tensors_path = out_dir / "tensors.npz"
    scaler_path = out_dir / "scaler_train_only.json"
    manifest_path = out_dir / "dataset_manifest.json"
    sample_raw_swaps_path = out_dir / "audit_sample_swaps.parquet"

    tokens_df = pl.DataFrame(token_rows)
    decisions_df = pl.DataFrame(decision_rows)
    tokens_df.write_parquet(tokens_path)
    decisions_df.write_parquet(decisions_path)

    np.savez_compressed(
        tensors_path,
        static_raw=static_raw,
        bars_raw=bars_raw,
        static_scaled=static_scaled,
        bars_scaled=bars_scaled,
    )
    scaler.save(scaler_path)

    if audit_swap_samples:
        pl.concat(audit_swap_samples, how="vertical").write_parquet(sample_raw_swaps_path)
    else:
        raise RuntimeError("No active tokens collected for Audit Gate 2 future-perturbation proof.")

    split_token_counts = {
        s: int(np.sum(split_labels == s)) for s in ("train", "val", "test", "embargo")
    }
    split_decision_counts = {
        s: int(decisions_df.filter(pl.col("split") == s).height) for s in ("train", "val", "test")
    }

    summary = {
        "experiment_name": cfg.experiment_name,
        "provenance_resolved_root": str(receipt.resolved_root),
        "expected_dataset_dirname": cfg.provenance.expected_dataset_dirname,
        "swap_shards_used": [p.name for p in swap_shards],
        "swap_coverage_utc": [swap_t_min.isoformat(), swap_t_max.isoformat()],
        "grad_cutoff_utc": grad_t_max_allowed.isoformat(),
        "total_tokens": num_tokens,
        "split_token_counts": split_token_counts,
        "total_decisions": decisions_df.height,
        "split_decision_counts": split_decision_counts,
        "etl_seconds": round(total_elapsed, 2),
        "etl_peak_ram_gb": round(_current_peak_rss_gb(), 3),
        "split_boundaries_utc": {
            "train_end": split_bounds.train_end.isoformat(),
            "val_start": split_bounds.val_start.isoformat(),
            "val_end": split_bounds.val_end.isoformat(),
            "test_start": split_bounds.test_start.isoformat(),
            "embargo_minutes": split_bounds.embargo_minutes,
        },
        "static_features": list(STATIC_FEATURE_NAMES),
        "bar_features": list(BAR_FEATURE_NAMES),
    }
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return BuiltDatasetArtifacts(
        processed_dir=out_dir,
        tokens_path=tokens_path,
        decisions_path=decisions_path,
        tensors_path=tensors_path,
        scaler_path=scaler_path,
        manifest_path=manifest_path,
        sample_raw_swaps_path=sample_raw_swaps_path,
        split_boundaries=split_bounds,
        summary=summary,
    )
