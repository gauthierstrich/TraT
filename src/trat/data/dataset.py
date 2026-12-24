"""PyTorch Dataset and batch collation for causal post-migration Transformer training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class PostMigrationDecisionDataset(Dataset):
    """Serves strictly causal sequences [0..decision_bar] for each post-migration decision point.

    Each item masks out ALL bars strictly after `decision_bar` (zeroed + pad_mask=True)
    so even if a downstream module forgot causal masking, future bars are physically absent
    from the tensor returned by the Dataset!
    """

    def __init__(
        self,
        static_scaled: np.ndarray,
        bars_scaled: np.ndarray,
        decisions_df: pl.DataFrame,
        return_clip_train: float | None = None,
        net_cost_bps_roundtrip: float = 130.0,
    ) -> None:
        self.static = static_scaled.astype(np.float32, copy=False)
        self.bars = bars_scaled.astype(np.float32, copy=False)
        self.max_bars = int(self.bars.shape[1])
        self.n_bar_feats = int(self.bars.shape[2])

        self.token_idx = decisions_df["token_idx"].to_numpy().astype(np.int64)
        self.decision_bar = decisions_df["decision_bar"].to_numpy().astype(np.int64)
        self.gross_log_ret = decisions_df["gross_log_ret"].to_numpy().astype(np.float32)
        self.gross_simple_ret = decisions_df["gross_simple_ret"].to_numpy().astype(np.float32)
        self.is_rug = decisions_df["is_rug"].to_numpy().astype(np.float32)

        # Approximate baseline net log return for training targets (full realistic cost is in backtest)
        cost_frac = net_cost_bps_roundtrip / 10_000.0
        net_simple = (1.0 + self.gross_simple_ret) * (1.0 - cost_frac) - 1.0
        self.net_log_ret_raw = np.log(np.maximum(1.0 + net_simple, 1e-4)).astype(np.float32)
        if return_clip_train is not None:
            self.target_return = np.clip(self.net_log_ret_raw, -return_clip_train, return_clip_train)
        else:
            self.target_return = self.net_log_ret_raw.copy()
        self.target_win = (self.net_log_ret_raw > 0.0).astype(np.float32)

    def __len__(self) -> int:
        return int(self.token_idx.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tok_i = int(self.token_idx[idx])
        dec_b = int(self.decision_bar[idx])

        static_x = self.static[tok_i]

        # Physically zero out ALL bars > dec_b (belt-and-suspenders anti-lookahead guarantee!)
        bars_x = np.zeros((self.max_bars, self.n_bar_feats), dtype=np.float32)
        bars_x[: dec_b + 1] = self.bars[tok_i, : dec_b + 1]

        # Valid mask: True for observed bars [0..dec_b], False for future/padding
        valid_mask = np.zeros(self.max_bars, dtype=np.bool_)
        valid_mask[: dec_b + 1] = True

        return {
            "static_x": torch.from_numpy(static_x),
            "bars_x": torch.from_numpy(bars_x),
            "valid_mask": torch.from_numpy(valid_mask),
            "decision_bar": torch.tensor(dec_b, dtype=torch.long),
            "target_return": torch.tensor(self.target_return[idx], dtype=torch.float32),
            "target_return_raw": torch.tensor(self.net_log_ret_raw[idx], dtype=torch.float32),
            "target_win": torch.tensor(self.target_win[idx], dtype=torch.float32),
            "target_rug": torch.tensor(self.is_rug[idx], dtype=torch.float32),
            "row_idx": torch.tensor(idx, dtype=torch.long),
        }


def load_processed_splits(
    processed_dir: str | Path,
    return_clip_train: float = 2.0,
    net_cost_bps_roundtrip: float = 130.0,
) -> tuple[dict[str, PostMigrationDecisionDataset], dict[str, pl.DataFrame], dict[str, Any]]:
    """Load train/val/test Datasets and metadata DataFrames from disk."""
    pdir = Path(processed_dir)
    arrays = np.load(pdir / "tensors.npz")
    static_scaled = arrays["static_scaled"]
    bars_scaled = arrays["bars_scaled"]
    decisions_df = pl.read_parquet(pdir / "decisions.parquet")

    datasets: dict[str, PostMigrationDecisionDataset] = {}
    dfs: dict[str, pl.DataFrame] = {}
    for split in ("train", "val", "test"):
        sub = decisions_df.filter(pl.col("split") == split)
        dfs[split] = sub
        datasets[split] = PostMigrationDecisionDataset(
            static_scaled=static_scaled,
            bars_scaled=bars_scaled,
            decisions_df=sub,
            return_clip_train=return_clip_train if split == "train" else None,
            net_cost_bps_roundtrip=net_cost_bps_roundtrip,
        )

    meta = {
        "static_dim": int(static_scaled.shape[1]),
        "bar_dim": int(bars_scaled.shape[2]),
        "max_bars": int(bars_scaled.shape[1]),
    }
    return datasets, dfs, meta
