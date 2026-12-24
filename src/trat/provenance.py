"""Strict dataset provenance guard ensuring ONLY Pumpfun_v2_dataset is accessed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from trat.config import ProvenanceConfig


class ProvenanceError(RuntimeError):
    """Raised when a path violates the Pumpfun_v2_dataset provenance contract."""


@dataclass(frozen=True)
class ProvenanceReceipt:
    link_path: Path
    resolved_root: Path
    is_symlink: bool
    symlink_target: str | None


def resolve_project_root() -> Path:
    """Resolve the TraT repository root."""
    return Path(__file__).resolve().parents[2]


def verify_dataset_provenance(
    cfg: ProvenanceConfig,
    project_root: Path | None = None,
) -> ProvenanceReceipt:
    """Verify the raw dataset link exists and resolves strictly to Pumpfun_v2_dataset."""
    root = project_root or resolve_project_root()
    link_path = (root / cfg.raw_dataset_link)

    if not link_path.exists():
        raise ProvenanceError(
            f"Raw dataset link does not exist or target volume is unmounted: {link_path}"
        )

    is_symlink = link_path.is_symlink()
    if cfg.require_symlink and not is_symlink:
        raise ProvenanceError(
            f"Expected symlink at {link_path}, found regular directory/file. "
            "Run: ln -sfn /Volumes/LaCie/Pumpfun_v2_dataset data/raw/Pumpfun_v2_dataset"
        )

    resolved_root = link_path.resolve(strict=True)
    if resolved_root.name != cfg.expected_dataset_dirname:
        raise ProvenanceError(
            f"Provenance mismatch: expected directory '{cfg.expected_dataset_dirname}', "
            f"got '{resolved_root.name}' ({resolved_root})"
        )

    return ProvenanceReceipt(
        link_path=link_path,
        resolved_root=resolved_root,
        is_symlink=is_symlink,
        symlink_target=str(link_path.readlink()) if is_symlink else None,
    )


def assert_path_within_dataset(path: Path, receipt: ProvenanceReceipt) -> Path:
    """Hard runtime guard refusing any file read outside the verified dataset root."""
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(receipt.resolved_root)
    except ValueError as exc:
        raise ProvenanceError(
            f"Blocked unauthorized data read outside {receipt.resolved_root}: {resolved}"
        ) from exc
    return resolved


def discover_table_shards(
    table_name: str,
    receipt: ProvenanceReceipt,
) -> list[Path]:
    """Return sorted Parquet shard paths for a table after provenance verification."""
    shards = sorted(receipt.resolved_root.rglob(f"{table_name}/*.parquet"))
    verified: list[Path] = []
    for shard in shards:
        assert_path_within_dataset(shard, receipt)
        verified.append(shard)
    if not verified:
        raise ProvenanceError(
            f"No parquet shards found for table '{table_name}' under {receipt.resolved_root}"
        )
    return verified
