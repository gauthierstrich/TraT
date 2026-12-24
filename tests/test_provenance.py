"""Tests for strict LaCie Pumpfun_v2_dataset provenance enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest

from trat.config import ProvenanceConfig
from trat.provenance import ProvenanceError, assert_path_within_dataset, verify_dataset_provenance


def test_provenance_blocks_external_path(tmp_path: Path) -> None:
    fake_dataset = tmp_path / "Pumpfun_v2_dataset"
    fake_dataset.mkdir()
    outside = tmp_path / "other_data" / "sneaky.parquet"
    outside.parent.mkdir()
    outside.write_text("bad", encoding="utf-8")

    proj = tmp_path / "repo"
    (proj / "data" / "raw").mkdir(parents=True)
    link = proj / "data" / "raw" / "Pumpfun_v2_dataset"
    link.symlink_to(fake_dataset)

    cfg = ProvenanceConfig(
        raw_dataset_link="data/raw/Pumpfun_v2_dataset",
        expected_dataset_dirname="Pumpfun_v2_dataset",
        require_symlink=True,
    )
    receipt = verify_dataset_provenance(cfg, project_root=proj)
    assert receipt.resolved_root == fake_dataset.resolve()

    inside = fake_dataset / "ok.parquet"
    inside.write_text("ok", encoding="utf-8")
    assert assert_path_within_dataset(inside, receipt) == inside.resolve()

    with pytest.raises(ProvenanceError):
        assert_path_within_dataset(outside, receipt)


def test_provenance_rejects_wrong_dirname(tmp_path: Path) -> None:
    wrong_dataset = tmp_path / "Pumpfun_v2_snapshot_batch1"
    wrong_dataset.mkdir()

    proj = tmp_path / "repo"
    (proj / "data" / "raw").mkdir(parents=True)
    (proj / "data" / "raw" / "Pumpfun_v2_dataset").symlink_to(wrong_dataset)

    cfg = ProvenanceConfig()
    with pytest.raises(ProvenanceError):
        verify_dataset_provenance(cfg, project_root=proj)
