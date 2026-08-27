"""Deriva versão compatível do dataset de teleconsultas a partir do snapshot novo."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pandas as pd


def _first_specialty(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list) and parsed:
            first = str(parsed[0]).strip()
            return first or None
        return str(parsed).strip() or None
    except Exception:
        # fallback: strings separadas por ';'
        first = raw.split(";")[0].strip()
        return first or None


def _normalize_status(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "unknown"
    s = str(v).strip().lower()
    if s in {"done", "closed", "finished", "finalizado", "concluido", "concluída"}:
        return "completed"
    if s in {"open", "pending", "in_progress", "novo"}:
        return "pending"
    return s or "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/internal/teleconsultations_internal.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("teleconsultations/internal/teleconsultations_internal_v2.csv"),
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {args.input}")

    df = pd.read_csv(args.input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    out = df.copy()

    if "teleconsultation_id" not in out.columns and "doc_id" in out.columns:
        out["teleconsultation_id"] = out["doc_id"].astype(str)
    if "registration_datetime" not in out.columns and "registrationdate" in out.columns:
        out["registration_datetime"] = pd.to_datetime(
            out["registrationdate"], errors="coerce", utc=True, dayfirst=True
        ).astype("string")
    if "status_normalized" not in out.columns and "status" in out.columns:
        out["status_normalized"] = out["status"].map(_normalize_status)
    if "medicalspecialty_first" not in out.columns and "medicalspecialty" in out.columns:
        out["medicalspecialty_first"] = out["medicalspecialty"].map(_first_specialty)
    if "medicalspecialty_joined" not in out.columns and "medicalspecialty" in out.columns:
        out["medicalspecialty_joined"] = out["medicalspecialty"].astype(str)
    if "source_path" not in out.columns:
        out["source_path"] = "firestore/patients/{patient_id}/teleconsultations/{doc_id}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8")

    print(f"Escrito: {args.output} ({len(out)} linhas, {len(out.columns)} colunas)")
    check_cols = [
        "teleconsultation_id",
        "registration_datetime",
        "status_normalized",
        "medicalspecialty_first",
        "doubts",
        "casedescription",
        "clinicalexam",
        "diagnostichypothesis",
        "medicalprescription",
    ]
    print("Colunas-chave presentes:")
    for c in check_cols:
        print(f"- {c}: {c in out.columns}")


if __name__ == "__main__":
    main()

