"""Core audit gate primitives: structured checks, hard gates, JSON & Markdown reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class AuditStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class AuditGateError(RuntimeError):
    """Raised when a strict audit gate fails one or more mandatory invariants."""


@dataclass
class AuditCheck:
    name: str
    status: AuditStatus
    message: str
    metrics: dict[str, Any] = field(default_factory=dict)
    critical: bool = True


@dataclass
class AuditReport:
    stage: str
    title: str
    experiment_name: str
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    checks: list[AuditCheck] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_check(
        self,
        name: str,
        passed: bool,
        message: str,
        metrics: dict[str, Any] | None = None,
        critical: bool = True,
        warn_only: bool = False,
    ) -> AuditCheck:
        if passed:
            status = AuditStatus.PASS
        elif warn_only or not critical:
            status = AuditStatus.WARN
        else:
            status = AuditStatus.FAIL
        chk = AuditCheck(
            name=name,
            status=status,
            message=message,
            metrics=metrics or {},
            critical=critical,
        )
        self.checks.append(chk)
        return chk

    @property
    def passed(self) -> bool:
        return all(c.status != AuditStatus.FAIL for c in self.checks)

    @property
    def summary_counts(self) -> dict[str, int]:
        return {
            "PASS": sum(1 for c in self.checks if c.status == AuditStatus.PASS),
            "WARN": sum(1 for c in self.checks if c.status == AuditStatus.WARN),
            "FAIL": sum(1 for c in self.checks if c.status == AuditStatus.FAIL),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "title": self.title,
            "experiment_name": self.experiment_name,
            "created_at_utc": self.created_at_utc,
            "overall_status": "PASS" if self.passed else "FAIL",
            "summary_counts": self.summary_counts,
            "metadata": self.metadata,
            "checks": [
                {
                    **asdict(c),
                    "status": c.status.value,
                }
                for c in self.checks
            ],
        }

    def to_markdown(self) -> str:
        badge = "PASS" if self.passed else "FAIL"
        lines = [
            f"# Audit Report — {self.stage}: {self.title}",
            "",
            f"- **Experiment**: `{self.experiment_name}`",
            f"- **Timestamp (UTC)**: `{self.created_at_utc}`",
            f"- **Overall Gate Status**: **{badge}**",
            f"- **Checks**: `{self.summary_counts}`",
            "",
            "## Check Results",
            "",
            "| Status | Critical | Check | Details |",
            "|---|---|---|---|",
        ]
        for chk in self.checks:
            icon = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}[chk.status.value]
            crit = "YES" if chk.critical else "no"
            msg = chk.message.replace("|", "\\|")
            lines.append(f"| **{icon}** | {crit} | `{chk.name}` | {msg} |")

        lines.extend(["", "## Detailed Metrics", ""])
        for chk in self.checks:
            if chk.metrics:
                lines.append(f"### `{chk.name}`")
                lines.append("```json")
                lines.append(json.dumps(chk.metrics, indent=2, default=str))
                lines.append("```")
                lines.append("")

        if self.metadata:
            lines.extend(["## Stage Metadata", "", "```json", json.dumps(self.metadata, indent=2, default=str), "```", ""])

        return "\n".join(lines)

    def save(self, reports_dir: str | Path) -> tuple[Path, Path]:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{self.stage}.json"
        md_path = out_dir / f"{self.stage}.md"
        json_path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path

    def enforce(self, strict: bool = True) -> None:
        if strict and not self.passed:
            failed = [f"{c.name}: {c.message}" for c in self.checks if c.status == AuditStatus.FAIL]
            raise AuditGateError(
                f"Audit Gate [{self.stage}] FAILED ({len(failed)} critical failures):\n"
                + "\n".join(f"  - {item}" for item in failed)
            )
