"""Token-level GPU-resident Dataset (zero early-bar bias, 5x-10x faster) & Decision view."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class PostMigrationTokenDataset(Dataset):
    """Token-level sequence dataset: 1 item = 1 full token trajectory [0..max_bars-1].

    Why token-level instead of decision-level:
      1. Because the Transformer is strictly causal, ONE forward pass per token computes
         hidden states and predictions for ALL decision bars simultaneously (5x-9x fewer FLOPs!).
      2. Eliminates the 9x early-bar double-counting bias in self-supervised anomaly NLL.
      3. Enables Phase A self-supervised pre-training on 100% of Train tokens (including tokens
         without decision labels).
      4. Assigns `dec_weight = 1 / sqrt(n_decisions_in_token)` so surviving 9-decision tokens
         cannot drown out fast-rugging 1-decision tokens in supervised loss.
    """

    def __init__(
        self,
        static_scaled: np.ndarray,
        bars_scaled: np.ndarray,
        has_activity_raw: np.ndarray,
        token_indices: np.ndarray,
        decisions_df: pl.DataFrame,
        return_clip_upper_train: float | None = None,
        net_cost_bps_roundtrip: float = 130.0,
    ) -> None:
        self.token_indices = np.asarray(token_indices, dtype=np.int64)
        self.num_tokens = int(self.token_indices.shape[0])
        self.max_bars = int(bars_scaled.shape[1])
        self.static_dim = int(static_scaled.shape[1])
        self.bar_dim = int(bars_scaled.shape[2])

        self.static = np.ascontiguousarray(static_scaled[self.token_indices], dtype=np.float32)
        self.bars = np.ascontiguousarray(bars_scaled[self.token_indices], dtype=np.float32)
        self.has_activity = np.ascontiguousarray(
            (has_activity_raw[self.token_indices] > 0.5).astype(np.float32)
        )

        # Map global token_idx -> local position in [0..num_tokens-1]
        tok_to_local = {int(t): i for i, t in enumerate(self.token_indices.tolist())}

        self.dec_mask = np.zeros((self.num_tokens, self.max_bars), dtype=np.bool_)
        self.target_simple_ret = np.zeros((self.num_tokens, self.max_bars), dtype=np.float32)
        self.target_simple_ret_raw = np.zeros((self.num_tokens, self.max_bars), dtype=np.float32)
        self.target_log_ret_raw = np.zeros((self.num_tokens, self.max_bars), dtype=np.float32)
        self.target_win = np.zeros((self.num_tokens, self.max_bars), dtype=np.float32)
        self.target_rug = np.zeros((self.num_tokens, self.max_bars), dtype=np.float32)
        self.dec_weight = np.zeros((self.num_tokens, self.max_bars), dtype=np.float32)
        self.dec_row_idx = np.full((self.num_tokens, self.max_bars), -1, dtype=np.int64)

        self.num_decisions = int(decisions_df.height)
        cost_frac = net_cost_bps_roundtrip / 10_000.0

        if self.num_decisions > 0:
            d_tok = decisions_df["token_idx"].to_numpy().astype(np.int64)
            d_bar = decisions_df["decision_bar"].to_numpy().astype(np.int64)
            d_gsr = decisions_df["gross_simple_ret"].to_numpy().astype(np.float32)
            d_rug = decisions_df["is_rug"].to_numpy().astype(np.float32)

            net_simple_raw = ((1.0 + d_gsr) * (1.0 - cost_frac) - 1.0).astype(np.float32)
            net_simple_raw = np.maximum(net_simple_raw, -1.0)
            net_log_raw = np.log(np.maximum(1.0 + net_simple_raw, 1e-4)).astype(np.float32)
            if return_clip_upper_train is not None:
                # Clip ONLY extreme upside outliers on train; NEVER hide -1.0 (-100%) rug losses!
                net_simple_train = np.clip(net_simple_raw, -1.0, float(return_clip_upper_train))
            else:
                net_simple_train = net_simple_raw.copy()
            win_arr = (net_simple_raw > 0.0).astype(np.float32)

            per_tok_counts = np.zeros(self.num_tokens, dtype=np.int64)
            for row_i in range(self.num_decisions):
                loc_i = tok_to_local.get(int(d_tok[row_i]))
                if loc_i is None:
                    continue
                b = int(d_bar[row_i])
                if 0 <= b < self.max_bars:
                    self.dec_mask[loc_i, b] = True
                    self.target_simple_ret[loc_i, b] = net_simple_train[row_i]
                    self.target_simple_ret_raw[loc_i, b] = net_simple_raw[row_i]
                    self.target_log_ret_raw[loc_i, b] = net_log_raw[row_i]
                    self.target_win[loc_i, b] = win_arr[row_i]
                    self.target_rug[loc_i, b] = d_rug[row_i]
                    self.dec_row_idx[loc_i, b] = row_i
                    per_tok_counts[loc_i] += 1

            for loc_i in range(self.num_tokens):
                cnt = int(per_tok_counts[loc_i])
                if cnt > 0:
                    self.dec_weight[loc_i, self.dec_mask[loc_i]] = float(1.0 / np.sqrt(cnt))

        # Precompute positive class weights for BCE calibration
        if self.num_decisions > 0 and np.any(self.dec_mask):
            rug_vals = self.target_rug[self.dec_mask]
            win_vals = self.target_win[self.dec_mask]
            rug_pos = float(np.mean(rug_vals))
            win_pos = float(np.mean(win_vals))
            self.rug_pos_weight = float(np.clip((1.0 - rug_pos) / max(rug_pos, 1e-4), 0.5, 5.0))
            self.win_pos_weight = float(np.clip((1.0 - win_pos) / max(win_pos, 1e-4), 0.5, 5.0))
        else:
            self.rug_pos_weight = 1.0
            self.win_pos_weight = 1.0

    def __len__(self) -> int:
        return self.num_tokens

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "static_x": torch.from_numpy(self.static[idx]),
            "bars_x": torch.from_numpy(self.bars[idx]),
            "has_activity": torch.from_numpy(self.has_activity[idx]),
            "dec_mask": torch.from_numpy(self.dec_mask[idx]),
            "target_simple_ret": torch.from_numpy(self.target_simple_ret[idx]),
            "target_simple_ret_raw": torch.from_numpy(self.target_simple_ret_raw[idx]),
            "target_log_ret_raw": torch.from_numpy(self.target_log_ret_raw[idx]),
            "target_win": torch.from_numpy(self.target_win[idx]),
            "target_rug": torch.from_numpy(self.target_rug[idx]),
            "dec_weight": torch.from_numpy(self.dec_weight[idx]),
            "dec_row_idx": torch.from_numpy(self.dec_row_idx[idx]),
        }

    def estimated_bytes(self) -> int:
        return int(
            self.static.nbytes
            + self.bars.nbytes
            + self.has_activity.nbytes
            + self.dec_mask.nbytes
            + 6 * self.target_simple_ret.nbytes
            + self.dec_row_idx.nbytes
        )


class TensorBatcher:
    """Zero-overhead GPU/MPS-resident (or pinned CPU) batch slicer for PostMigrationTokenDataset.

    Eliminates 100% of Python DataLoader per-item collation overhead so Colab L4/A100 GPUs
    and Apple Silicon M3 MPS stay saturated at full utilization.
    """

    def __init__(
        self,
        ds: PostMigrationTokenDataset,
        batch_size: int,
        device: torch.device,
        shuffle: bool = False,
        only_with_decisions: bool = False,
        gpu_resident: bool = True,
        max_resident_gb: float = 2.5,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.device = device
        self.shuffle = shuffle

        if only_with_decisions:
            keep_idx = np.where(np.any(ds.dec_mask, axis=1))[0]
        else:
            keep_idx = np.arange(ds.num_tokens, dtype=np.int64)
        self.num_samples = int(keep_idx.size)

        fits_resident = gpu_resident and (ds.estimated_bytes() <= int(max_resident_gb * (1024 ** 3)))
        target_dev = device if fits_resident else torch.device("cpu")
        self._resident_on_device = target_dev == device

        self._tensors: dict[str, torch.Tensor] = {
            "static_x": torch.from_numpy(ds.static[keep_idx]).to(target_dev),
            "bars_x": torch.from_numpy(ds.bars[keep_idx]).to(target_dev),
            "has_activity": torch.from_numpy(ds.has_activity[keep_idx]).to(target_dev),
            "dec_mask": torch.from_numpy(ds.dec_mask[keep_idx]).to(target_dev),
            "target_simple_ret": torch.from_numpy(ds.target_simple_ret[keep_idx]).to(target_dev),
            "target_simple_ret_raw": torch.from_numpy(ds.target_simple_ret_raw[keep_idx]).to(target_dev),
            "target_log_ret_raw": torch.from_numpy(ds.target_log_ret_raw[keep_idx]).to(target_dev),
            "target_win": torch.from_numpy(ds.target_win[keep_idx]).to(target_dev),
            "target_rug": torch.from_numpy(ds.target_rug[keep_idx]).to(target_dev),
            "dec_weight": torch.from_numpy(ds.dec_weight[keep_idx]).to(target_dev),
            "dec_row_idx": torch.from_numpy(ds.dec_row_idx[keep_idx]).to(target_dev),
        }

    def __len__(self) -> int:
        if self.num_samples == 0:
            return 0
        return (self.num_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        if self.num_samples == 0:
            return
        idx_dev = self.device if self._resident_on_device else torch.device("cpu")
        if self.shuffle:
            perm = torch.randperm(self.num_samples, device=idx_dev)
        else:
            perm = torch.arange(self.num_samples, device=idx_dev)

        for start in range(0, self.num_samples, self.batch_size):
            sl = perm[start : start + self.batch_size]
            if self._resident_on_device:
                yield {k: v.index_select(0, sl) for k, v in self._tensors.items()}
            else:
                yield {
                    k: v.index_select(0, sl).to(self.device, non_blocking=(self.device.type == "cuda"))
                    for k, v in self._tensors.items()
                }


class PostMigrationDecisionDataset(Dataset):
    """Per-decision causal view (used by tabular baselines & single-decision diagnostics)."""

    def __init__(
        self,
        static_scaled: np.ndarray,
        bars_scaled: np.ndarray,
        decisions_df: pl.DataFrame,
        return_clip_upper_train: float | None = None,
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

        cost_frac = net_cost_bps_roundtrip / 10_000.0
        net_simple = np.maximum((1.0 + self.gross_simple_ret) * (1.0 - cost_frac) - 1.0, -1.0).astype(
            np.float32
        )
        self.net_simple_ret_raw = net_simple
        self.net_log_ret_raw = np.log(np.maximum(1.0 + net_simple, 1e-4)).astype(np.float32)
        if return_clip_upper_train is not None:
            self.target_return = np.clip(net_simple, -1.0, float(return_clip_upper_train))
        else:
            self.target_return = net_simple.copy()
        self.target_win = (net_simple > 0.0).astype(np.float32)

    def __len__(self) -> int:
        return int(self.token_idx.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        tok_i = int(self.token_idx[idx])
        dec_b = int(self.decision_bar[idx])
        static_x = self.static[tok_i]
        bars_x = np.zeros((self.max_bars, self.n_bar_feats), dtype=np.float32)
        bars_x[: dec_b + 1] = self.bars[tok_i, : dec_b + 1]
        valid_mask = np.zeros(self.max_bars, dtype=np.bool_)
        valid_mask[: dec_b + 1] = True
        return {
            "static_x": torch.from_numpy(static_x),
            "bars_x": torch.from_numpy(bars_x),
            "valid_mask": torch.from_numpy(valid_mask),
            "decision_bar": torch.tensor(dec_b, dtype=torch.long),
            "target_return": torch.tensor(self.target_return[idx], dtype=torch.float32),
            "target_return_raw": torch.tensor(self.net_simple_ret_raw[idx], dtype=torch.float32),
            "target_log_ret_raw": torch.tensor(self.net_log_ret_raw[idx], dtype=torch.float32),
            "target_win": torch.tensor(self.target_win[idx], dtype=torch.float32),
            "target_rug": torch.tensor(self.is_rug[idx], dtype=torch.float32),
            "row_idx": torch.tensor(idx, dtype=torch.long),
        }


def load_processed_splits(
    processed_dir: str | Path,
    return_clip_upper_train: float = 3.0,
    net_cost_bps_roundtrip: float = 130.0,
) -> tuple[
    dict[str, PostMigrationTokenDataset],
    dict[str, PostMigrationDecisionDataset],
    dict[str, pl.DataFrame],
    dict[str, Any],
]:
    """Load token-level & decision-level train/val/test Datasets and metadata from disk."""
    pdir = Path(processed_dir)
    arrays = np.load(pdir / "tensors.npz")
    static_scaled = arrays["static_scaled"]
    bars_scaled = arrays["bars_scaled"]
    bars_raw = arrays["bars_raw"]
    has_activity_raw = bars_raw[:, :, 0]

    tokens_df = pl.read_parquet(pdir / "tokens.parquet")
    decisions_df = pl.read_parquet(pdir / "decisions.parquet")

    token_datasets: dict[str, PostMigrationTokenDataset] = {}
    decision_datasets: dict[str, PostMigrationDecisionDataset] = {}
    dfs: dict[str, pl.DataFrame] = {}

    for split in ("train", "val", "test"):
        tok_ids = tokens_df.filter(pl.col("split") == split)["token_idx"].to_numpy().astype(np.int64)
        sub_dec = decisions_df.filter(pl.col("split") == split)
        dfs[split] = sub_dec
        clip_hi = return_clip_upper_train if split == "train" else None
        token_datasets[split] = PostMigrationTokenDataset(
            static_scaled=static_scaled,
            bars_scaled=bars_scaled,
            has_activity_raw=has_activity_raw,
            token_indices=tok_ids,
            decisions_df=sub_dec,
            return_clip_upper_train=clip_hi,
            net_cost_bps_roundtrip=net_cost_bps_roundtrip,
        )
        decision_datasets[split] = PostMigrationDecisionDataset(
            static_scaled=static_scaled,
            bars_scaled=bars_scaled,
            decisions_df=sub_dec,
            return_clip_upper_train=clip_hi,
            net_cost_bps_roundtrip=net_cost_bps_roundtrip,
        )

    meta = {
        "static_dim": int(static_scaled.shape[1]),
        "bar_dim": int(bars_scaled.shape[2]),
        "max_bars": int(bars_scaled.shape[1]),
    }
    return token_datasets, decision_datasets, dfs, meta
