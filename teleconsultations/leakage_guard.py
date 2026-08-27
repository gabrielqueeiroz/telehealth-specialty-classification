"""Regras simples de detecção de leakage temporal e por colunas proibidas."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_FORBIDDEN_TOKENS = [
    "resolved",
    "closed",
    "completion",
    "outcome",
    "final",
    "specialist_response",
    "answer",
    "sla_breach",
]


@dataclass
class LeakageReport:
    ok: bool
    suspicious_columns: list[str]
    missing_time_col: bool
    invalid_time_rate: float | None
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "suspicious_columns": self.suspicious_columns,
            "missing_time_col": self.missing_time_col,
            "invalid_time_rate": self.invalid_time_rate,
            "notes": self.notes,
        }


def inspect_leakage(
    df: pd.DataFrame,
    *,
    used_feature_columns: list[str] | None = None,
    time_col: str = "registration_datetime",
    forbidden_tokens: list[str] | None = None,
) -> LeakageReport:
    cols = used_feature_columns or df.columns.astype(str).tolist()
    forbidden = [x.lower() for x in (forbidden_tokens or DEFAULT_FORBIDDEN_TOKENS)]
    suspicious: list[str] = []
    for c in cols:
        lc = c.lower()
        if any(tok in lc for tok in forbidden):
            suspicious.append(c)

    missing_time_col = time_col not in df.columns
    invalid_time_rate: float | None = None
    notes: list[str] = []
    if missing_time_col:
        notes.append(f"Coluna temporal ausente: {time_col}")
    else:
        ts = pd.to_datetime(df[time_col], errors="coerce", utc=True)
        invalid_time_rate = float(ts.isna().mean())
        if invalid_time_rate > 0.05:
            notes.append(f"Taxa alta de datas inválidas em {time_col}: {invalid_time_rate:.3f}")

    if suspicious:
        notes.append(f"Colunas potencialmente vazadas detectadas: {suspicious}")

    ok = (not suspicious) and (not missing_time_col) and ((invalid_time_rate or 0.0) <= 0.05)
    return LeakageReport(
        ok=ok,
        suspicious_columns=suspicious,
        missing_time_col=missing_time_col,
        invalid_time_rate=invalid_time_rate,
        notes=notes,
    )


def save_report(report: LeakageReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
