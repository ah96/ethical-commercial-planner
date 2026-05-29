"""Constraint configuration — enable/disable individual constraints and override severity.

Example config file (JSON):
    {
        "disabled": ["C4"],
        "severity_overrides": {"C3": "warning"}
    }

Constraint codes: C0, C1, C2, C3, C4, C5
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Severity = Literal["error", "warning"]

CONSTRAINT_CODES = frozenset({"C0", "C1", "C2", "C3", "C4", "C5"})


@dataclass
class ConstraintConfig:
    """Controls which constraints are active and what severity they report at."""

    disabled: frozenset[str] = field(default_factory=frozenset)
    severity_overrides: dict[str, Severity] = field(default_factory=dict)

    def is_enabled(self, code_prefix: str) -> bool:
        return code_prefix not in self.disabled

    def effective_severity(self, violation_code: str, default: Severity) -> Severity:
        """Return the configured severity for *violation_code*, falling back to *default*."""
        for prefix, sev in self.severity_overrides.items():
            if violation_code.startswith(prefix):
                return sev
        return default

    def filter_violations(self, violations: list) -> list:
        """Remove disabled violations and apply severity overrides."""
        result = []
        for v in violations:
            constraint_prefix = v.code.split("_")[0]
            if constraint_prefix in self.disabled:
                continue
            new_sev = self.effective_severity(v.code, v.severity)
            if new_sev == v.severity:
                result.append(v)
            else:
                from ethical_planner.constraints import Violation
                result.append(
                    Violation(
                        code=v.code,
                        message=v.message,
                        severity=new_sev,
                        step_index=v.step_index,
                        step_action=v.step_action,
                    )
                )
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "ConstraintConfig":
        disabled = frozenset(str(c) for c in data.get("disabled", []))
        severity_overrides: dict[str, Severity] = {}
        for k, v in data.get("severity_overrides", {}).items():
            if v in ("error", "warning"):
                severity_overrides[str(k)] = v  # type: ignore[assignment]
        return cls(disabled=disabled, severity_overrides=severity_overrides)

    @classmethod
    def from_file(cls, path: Path) -> "ConstraintConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def default(cls) -> "ConstraintConfig":
        return cls()
