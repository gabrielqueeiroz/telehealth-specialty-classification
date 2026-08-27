"""Compara dataset legado de experimento com snapshot atual."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.leakage_guard import inspect_leakage


CORE_MODEL_COLUMNS = [
    "teleconsultation_id",
    "medicalspecialty",
    "medicalspecialty_first",
    "status_normalized",
    "registration_datetime",
    "doubts",
    "casedescription",
    "clinicalexam",
    "diagnostichypothesis",
    "medicalprescription",
]


def _report_for_pair(old_df: pd.DataFrame, new_df: pd.DataFrame) -> dict[str, Any]:
    old_cols = set(old_df.columns.astype(str).tolist())
    new_cols = set(new_df.columns.astype(str).tolist())
    overlap = sorted(old_cols.intersection(new_cols))
    only_old = sorted(old_cols - new_cols)
    only_new = sorted(new_cols - old_cols)

    core_in_old = [c for c in CORE_MODEL_COLUMNS if c in old_cols]
    core_in_new = [c for c in CORE_MODEL_COLUMNS if c in new_cols]
    core_missing_in_new = [c for c in CORE_MODEL_COLUMNS if c in old_cols and c not in new_cols]

    old_leak = inspect_leakage(old_df, used_feature_columns=core_in_old or old_df.columns.tolist())
    new_leak = inspect_leakage(new_df, used_feature_columns=core_in_new or new_df.columns.tolist())

    return {
        "old_rows": int(len(old_df)),
        "new_rows": int(len(new_df)),
        "old_columns_count": int(len(old_cols)),
        "new_columns_count": int(len(new_cols)),
        "column_overlap_count": int(len(overlap)),
        "columns_only_old": only_old,
        "columns_only_new": only_new,
        "core_model_columns_present_old": core_in_old,
        "core_model_columns_present_new": core_in_new,
        "core_model_columns_missing_in_new": core_missing_in_new,
        "potential_feature_loss_for_current_pipeline": len(core_missing_in_new) > 0,
        "leakage_old": old_leak.to_dict(),
        "leakage_new": new_leak.to_dict(),
    }


def _write_markdown(report: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Comparação de datasets",
        "",
        "## Tamanho",
        f"- antigo (experimentos): {report['old_rows']} linhas, {report['old_columns_count']} colunas",
        f"- novo (snapshot): {report['new_rows']} linhas, {report['new_columns_count']} colunas",
        "",
        "## Compatibilidade de colunas",
        f"- colunas em comum: {report['column_overlap_count']}",
        f"- apenas no antigo: {len(report['columns_only_old'])}",
        f"- apenas no novo: {len(report['columns_only_new'])}",
        "",
        "## Pipeline atual (features esperadas)",
        f"- presentes no antigo: {report['core_model_columns_present_old']}",
        f"- presentes no novo: {report['core_model_columns_present_new']}",
        f"- ausentes no novo (impacto): {report['core_model_columns_missing_in_new']}",
        f"- perda potencial de features para pipeline atual: {report['potential_feature_loss_for_current_pipeline']}",
        "",
        "## Leakage guard (heurístico)",
        f"- antigo ok: {report['leakage_old']['ok']}",
        f"- novo ok: {report['leakage_new']['ok']}",
        f"- notas antigo: {report['leakage_old']['notes']}",
        f"- notas novo: {report['leakage_new']['notes']}",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-input",
        type=Path,
        default=Path("teleconsultations/internal/teleconsultations_internal.csv"),
    )
    parser.add_argument(
        "--new-input",
        type=Path,
        default=Path("data/internal/patients_internal.csv"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("teleconsultations/processed/dataset_comparison_report.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("teleconsultations/processed/dataset_comparison_report.md"),
    )
    args = parser.parse_args()

    if not args.old_input.is_file():
        raise FileNotFoundError(f"Dataset antigo não encontrado: {args.old_input}")
    if not args.new_input.is_file():
        raise FileNotFoundError(f"Dataset novo não encontrado: {args.new_input}")

    old_df = pd.read_csv(args.old_input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    new_df = pd.read_csv(args.new_input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    report = _report_for_pair(old_df, new_df)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, args.output_md)

    print(f"Relatório JSON: {args.output_json}")
    print(f"Relatório MD: {args.output_md}")
    print(f"Perda potencial de features: {report['potential_feature_loss_for_current_pipeline']}")


if __name__ == "__main__":
    main()

