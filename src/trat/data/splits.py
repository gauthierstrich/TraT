"""Chronological token-level Train/Val/Test splitter with strict Purge/Embargo gaps."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np


@dataclass(frozen=True)
class SplitBoundaries:
    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: datetime
    embargo_minutes: int


def assign_chronological_splits_with_embargo(
    grad_times: list[datetime],
    train_ratio: float,
    val_ratio: float,
    embargo_minutes: int,
) -> tuple[np.ndarray, SplitBoundaries]:
    """Assign each token to 'train', 'val', 'test', or 'embargo' strictly chronologically.

    Any token graduating inside [train_end, train_end + embargo] or
    [val_end, val_end + embargo] is purged ('embargo') so no forward label window
    can ever bleed across split boundaries.
    """
    n = len(grad_times)
    if n < 20:
        raise ValueError(f"Too few tokens ({n}) to create chronological splits with embargo.")

    ts_sec = np.array([dt.timestamp() for dt in grad_times], dtype=np.float64)
    order = np.argsort(ts_sec, kind="mergesort")
    sorted_ts = ts_sec[order]

    train_cut_idx = max(1, int(n * train_ratio) - 1)
    train_end_ts = float(sorted_ts[train_cut_idx])
    embargo_sec = float(embargo_minutes * 60)
    val_start_ts = train_end_ts + embargo_sec

    # Remaining tokens strictly after val_start_ts are partitioned between val and test
    post_train_mask = sorted_ts >= val_start_ts
    post_train_ts = sorted_ts[post_train_mask]
    if post_train_ts.size < 10:
        raise ValueError(
            "Embargo window consumed too many tokens after train split. "
            "Increase shard span or reduce embargo_minutes within legal horizon bounds."
        )

    val_share_of_rem = val_ratio / max(1.0 - train_ratio, 1e-6)
    val_cut_idx = max(1, int(post_train_ts.size * val_share_of_rem) - 1)
    val_end_ts = float(post_train_ts[val_cut_idx])
    test_start_ts = val_end_ts + embargo_sec

    labels = np.full(n, "embargo", dtype="<U8")
    labels[ts_sec <= train_end_ts] = "train"
    labels[(ts_sec >= val_start_ts) & (ts_sec <= val_end_ts)] = "val"
    labels[ts_sec >= test_start_ts] = "test"

    tz = grad_times[0].tzinfo
    bounds = SplitBoundaries(
        train_end=datetime.fromtimestamp(train_end_ts, tz=tz),
        val_start=datetime.fromtimestamp(val_start_ts, tz=tz),
        val_end=datetime.fromtimestamp(val_end_ts, tz=tz),
        test_start=datetime.fromtimestamp(test_start_ts, tz=tz),
        embargo_minutes=embargo_minutes,
    )

    if not (np.any(labels == "train") and np.any(labels == "val") and np.any(labels == "test")):
        counts = {k: int(np.sum(labels == k)) for k in ("train", "val", "test", "embargo")}
        raise ValueError(f"Degenerate chronological split produced: {counts}")

    return labels, bounds
