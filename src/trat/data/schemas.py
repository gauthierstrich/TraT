"""Canonical Parquet schemas, schema-drift normalization, and ledger ordering for Pumpfun_v2_dataset."""

from __future__ import annotations

from pathlib import Path

import polars as pl

WSOL_MINT = "So11111111111111111111111111111111111111112"
TOKEN_2022_PROGRAM = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
LAMPORTS_PER_SOL = 1_000_000_000.0
DEFAULT_TOKEN_DECIMALS = 6

GRADUATE_COLUMNS = [
    "block_time",
    "slot",
    "tx_index",
    "signature",
    "mint",
    "pool",
    "bonding_curve",
    "triggered_by",
    "mint_amount",
    "sol_amount",
    "pool_migration_fee",
]

CREATE_COLUMNS = [
    "block_time",
    "slot",
    "mint",
    "creator",
    "tx_signer",
    "token_program",
    "is_mayhem_mode",
    "token_total_supply",
]

TRADE_COLUMNS = [
    "block_time",
    "slot",
    "tx_index",
    "signature",
    "mint",
    "trade_user",
    "creator",
    "is_buy",
    "ix_name",
    "sol_amount",
    "token_amount",
]

TXMETA_COLUMNS = [
    "signature",
    "priority_fee",
    "tip_amount",
    "ix_count",
    "iix_count",
]

SWAP_COLUMNS = [
    "block_time",
    "slot",
    "tx_index",
    "signature",
    "dex",
    "trader",
    "pool",
    "input_mint",
    "output_mint",
    "input_amount",
    "output_amount",
    "input_decimals",
    "output_decimals",
    "net_sol",
    "is_atomic",
]


def read_graduate_shards(shards: list[Path]) -> pl.DataFrame:
    """Read and deduplicate graduate events across shards, normalizing schema drift."""
    frames: list[pl.DataFrame] = []
    for path in shards:
        df = pl.read_parquet(path, columns=GRADUATE_COLUMNS)
        df = df.with_columns(
            pl.col("block_time").cast(pl.Datetime("us", "UTC")),
            pl.col("slot").cast(pl.Int64),
            pl.col("tx_index").cast(pl.Int64),
            pl.col("mint_amount").cast(pl.Int64),
            pl.col("sol_amount").cast(pl.Int64),
            pl.col("pool_migration_fee").cast(pl.Int64),
        )
        frames.append(df)

    combined = pl.concat(frames, how="vertical")
    deduped = (
        combined.sort(["slot", "tx_index", "block_time", "signature"])
        .unique(subset=["mint"], keep="first", maintain_order=True)
        .filter((pl.col("mint_amount") > 0) & (pl.col("sol_amount") > 0))
    )
    return deduped


def scan_create_shard(path: Path, target_mints: list[str]) -> pl.DataFrame:
    """Stream-filter a create shard for target graduated mints."""
    return (
        pl.scan_parquet(path)
        .select(CREATE_COLUMNS)
        .filter(pl.col("mint").is_in(target_mints))
        .with_columns(
            pl.col("block_time").cast(pl.Datetime("us", "UTC")),
            pl.col("slot").cast(pl.Int64),
            pl.col("is_mayhem_mode").cast(pl.Boolean).fill_null(False),
            pl.col("token_total_supply").cast(pl.Int64),
            (pl.col("token_program") == TOKEN_2022_PROGRAM).fill_null(False).alias("is_token_2022"),
            (pl.col("creator") != pl.col("tx_signer")).fill_null(False).alias("creator_neq_signer"),
        )
        .select(
            [
                "block_time",
                "slot",
                "mint",
                "creator",
                "is_mayhem_mode",
                "is_token_2022",
                "creator_neq_signer",
                "token_total_supply",
            ]
        )
        .collect()
    )


def scan_trade_shard(path: Path, target_mints: list[str]) -> pl.DataFrame:
    """Stream-filter a bonding-curve trade shard for target graduated mints.

    CRITICAL FIX: In Pumpfun_v2_dataset, `trade.is_buy` is `null` (not `false`) for 100% of
    `sell` rows (`ix_name == 'sell'`). We normalize `is_buy` via `.fill_null(False)` and
    cross-check against `ix_name != 'sell'` so creator sells are never silently dropped.
    """
    return (
        pl.scan_parquet(path)
        .select(TRADE_COLUMNS)
        .filter(pl.col("mint").is_in(target_mints))
        .with_columns(
            pl.col("block_time").cast(pl.Datetime("us", "UTC")),
            pl.col("slot").cast(pl.Int64),
            pl.col("tx_index").cast(pl.Int64).fill_null(0),
            (
                pl.col("is_buy").cast(pl.Boolean).fill_null(False)
                & (pl.col("ix_name").fill_null("") != "sell")
            ).alias("is_buy"),
            pl.col("sol_amount").cast(pl.Int64),
            pl.col("token_amount").cast(pl.Int64),
        )
        .select(
            [
                "block_time",
                "slot",
                "tx_index",
                "signature",
                "mint",
                "trade_user",
                "creator",
                "is_buy",
                "sol_amount",
                "token_amount",
            ]
        )
        .collect()
    )


def scan_txmeta_shard(path: Path, target_signatures: list[str]) -> pl.DataFrame:
    """Stream-filter a txmeta shard for pre-migration trade & graduation signatures."""
    if not target_signatures:
        return pl.DataFrame(
            schema={
                "signature": pl.String,
                "priority_fee": pl.Int64,
                "tip_amount": pl.Int64,
                "ix_count": pl.Int64,
                "iix_count": pl.Int64,
            }
        )
    return (
        pl.scan_parquet(path)
        .select(TXMETA_COLUMNS)
        .filter(pl.col("signature").is_in(target_signatures))
        .with_columns(
            pl.col("priority_fee").cast(pl.Int64).fill_null(0),
            pl.col("tip_amount").cast(pl.Int64).fill_null(0),
            pl.col("ix_count").cast(pl.Int64).fill_null(0),
            pl.col("iix_count").cast(pl.Int64).fill_null(0),
        )
        .collect()
    )


def scan_post_migration_swaps_shard(
    path: Path,
    grad_bounds: pl.DataFrame,
    min_swap_sol_vol: float = 0.005,
) -> pl.DataFrame:
    """Stream-filter a swap shard strictly to canonical post-migration PumpSwap AMM swaps.

    Enforces:
      - dex == 'pumpswap' AND pool == grad_pool (canonical graduated AMM pool)
      - WSOL-paired swap involving the graduated mint
      - strict consensus post-migration causal boundary including same-slot post-graduation
        Jito snipes:
            (swap.slot > grad_slot) OR (swap.slot == grad_slot AND swap.tx_index > grad_tx_index)
      - mint-aware decimal fallback (WSOL=9, token=6) preventing 10^6x inversion if ever null
      - anti-dust filter (`sol_vol >= min_swap_sol_vol`) blocking spam ping swaps
      - preserves `tx_index`, `is_same_grad_slot`, and `is_arb_bot` for canonical ledger order.
    """
    mints = grad_bounds["mint"].to_list()
    pools = grad_bounds["grad_pool"].to_list()
    lf = (
        pl.scan_parquet(path)
        .select(SWAP_COLUMNS)
        .filter(
            (pl.col("dex") == "pumpswap")
            & pl.col("pool").is_in(pools)
            & (
                ((pl.col("input_mint") == WSOL_MINT) & pl.col("output_mint").is_in(mints))
                | ((pl.col("output_mint") == WSOL_MINT) & pl.col("input_mint").is_in(mints))
            )
            & (pl.col("input_amount") > 0)
            & (pl.col("output_amount") > 0)
        )
        .with_columns(
            pl.col("block_time").cast(pl.Datetime("us", "UTC")),
            pl.col("slot").cast(pl.Int64),
            pl.col("tx_index").cast(pl.Int64).fill_null(0),
            pl.col("input_amount").cast(pl.Float64),
            pl.col("output_amount").cast(pl.Float64),
            pl.when(pl.col("input_decimals").is_not_null())
            .then(pl.col("input_decimals").cast(pl.Int64))
            .otherwise(pl.when(pl.col("input_mint") == WSOL_MINT).then(9).otherwise(DEFAULT_TOKEN_DECIMALS))
            .alias("input_decimals"),
            pl.when(pl.col("output_decimals").is_not_null())
            .then(pl.col("output_decimals").cast(pl.Int64))
            .otherwise(pl.when(pl.col("output_mint") == WSOL_MINT).then(9).otherwise(DEFAULT_TOKEN_DECIMALS))
            .alias("output_decimals"),
            pl.col("net_sol").cast(pl.Float64),
            pl.col("is_atomic").cast(pl.Boolean).fill_null(False),
            pl.when(pl.col("input_mint") == WSOL_MINT)
            .then(pl.col("output_mint"))
            .otherwise(pl.col("input_mint"))
            .alias("mint"),
            (pl.col("input_mint") == WSOL_MINT).alias("is_buy"),
        )
        .join(grad_bounds.lazy(), on="mint", how="inner")
        .filter(
            (pl.col("pool") == pl.col("grad_pool"))
            & (
                (pl.col("slot") > pl.col("grad_slot"))
                | (
                    (pl.col("slot") == pl.col("grad_slot"))
                    & (
                        pl.col("grad_tx_index").is_null()
                        | (pl.col("tx_index") > pl.col("grad_tx_index"))
                    )
                )
            )
            & (pl.col("block_time") <= pl.col("max_needed_time"))
        )
        .with_columns(
            (pl.col("slot") == pl.col("grad_slot")).alias("is_same_grad_slot"),
            pl.when(pl.col("is_buy"))
            .then(pl.col("input_amount") / (10.0 ** pl.col("input_decimals")))
            .otherwise(pl.col("output_amount") / (10.0 ** pl.col("output_decimals")))
            .alias("sol_vol"),
            pl.when(pl.col("is_buy"))
            .then(pl.col("output_amount") / (10.0 ** pl.col("output_decimals")))
            .otherwise(pl.col("input_amount") / (10.0 ** pl.col("input_decimals")))
            .alias("token_vol"),
        )
        .filter((pl.col("sol_vol") >= float(min_swap_sol_vol)) & (pl.col("token_vol") > 1e-6))
        .with_columns(
            (pl.col("sol_vol") / pl.col("token_vol")).alias("price_sol"),
            (
                pl.col("is_atomic")
                | (
                    pl.col("net_sol").is_not_null()
                    & (pl.col("net_sol").abs() < 0.05 * pl.col("sol_vol"))
                )
            ).alias("is_arb_bot"),
        )
        .filter(pl.col("price_sol").is_finite() & (pl.col("price_sol") > 0.0))
        .select(
            [
                "mint",
                "block_time",
                "slot",
                "tx_index",
                "signature",
                "dex",
                "trader",
                "pool",
                "is_buy",
                "is_same_grad_slot",
                "sol_vol",
                "token_vol",
                "price_sol",
                "is_arb_bot",
            ]
        )
    )
    return lf.collect()
