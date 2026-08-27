"""
Audita cobertura e qualidade do dataset de treino.

Uso:
  python teleconsultations/audit_training_dataset.py
  python teleconsultations/audit_training_dataset.py --input teleconsultations/processed/teleconsultations_for_training.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from teleconsultations.config import PROCESSED_DIR


def _safe_json_load(value: Any) -> dict[str, Any]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, dict):
        return value
    s = str(value).strip()
    if not s:
        return {}
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _safe_list_json_load(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    s = str(value).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if str(x).strip()]
    except Exception:
        pass
    return []


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["n_rows"] = int(len(df))
    out["columns"] = sorted(df.columns.astype(str).tolist())

    required_cols = ["primary_text", "code_json"]
    required_missing = [c for c in required_cols if c not in df.columns]
    out["missing_required_columns"] = required_missing
    out["has_required_columns"] = len(required_missing) == 0

    if "teleconsultation_id" in df.columns:
        ids = df["teleconsultation_id"]
        out["duplicate_teleconsultation_id_count"] = int(ids.duplicated().sum())
    else:
        out["duplicate_teleconsultation_id_count"] = None

    if "registration_datetime" in df.columns:
        ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
        valid = ts.dropna()
        out["registration_datetime_valid_rate"] = float(valid.shape[0] / max(1, len(df)))
        out["registration_min"] = valid.min().isoformat() if len(valid) else None
        out["registration_max"] = valid.max().isoformat() if len(valid) else None
    else:
        out["registration_datetime_valid_rate"] = None
        out["registration_min"] = None
        out["registration_max"] = None

    if "primary_text" in df.columns:
        txt = df["primary_text"].fillna("").astype(str)
        lengths = txt.str.len()
        out["text_empty_rate"] = float((lengths == 0).mean())
        out["text_length_p50"] = float(lengths.quantile(0.50))
        out["text_length_p95"] = float(lengths.quantile(0.95))
        out["text_length_max"] = int(lengths.max()) if len(lengths) else 0
    else:
        out["text_empty_rate"] = None
        out["text_length_p50"] = None
        out["text_length_p95"] = None
        out["text_length_max"] = None

    code_col = "code_json" if "code_json" in df.columns else None
    if code_col:
        code_dicts = df[code_col].map(_safe_json_load)
        ciap_counts = code_dicts.map(lambda d: sum(1 for k in d if str(k).startswith("ciap_")))
        cid_counts = code_dicts.map(lambda d: sum(1 for k in d if str(k).startswith("cid_")))
        out["rows_with_any_code_rate"] = float(((ciap_counts + cid_counts) > 0).mean())
        out["rows_with_ciap_rate"] = float((ciap_counts > 0).mean())
        out["rows_with_cid_rate"] = float((cid_counts > 0).mean())
        out["ciap_features_p50"] = float(ciap_counts.quantile(0.50))
        out["ciap_features_p95"] = float(ciap_counts.quantile(0.95))
        out["cid_features_p50"] = float(cid_counts.quantile(0.50))
        out["cid_features_p95"] = float(cid_counts.quantile(0.95))
    else:
        out["rows_with_any_code_rate"] = None
        out["rows_with_ciap_rate"] = None
        out["rows_with_cid_rate"] = None
        out["ciap_features_p50"] = None
        out["ciap_features_p95"] = None
        out["cid_features_p50"] = None
        out["cid_features_p95"] = None

    if "specialty_label" in df.columns:
        counts = df["specialty_label"].fillna("").astype(str).value_counts()
        out["label_mode"] = "single"
        out["n_classes"] = int((counts.index != "").sum())
        out["top_labels"] = {str(k): int(v) for k, v in counts.head(20).items()}
        out["rare_labels_lt_10"] = int((counts < 10).sum())
    elif "specialty_labels_json" in df.columns:
        labels_series = df["specialty_labels_json"].map(_safe_list_json_load)
        flat: list[str] = []
        for row in labels_series:
            flat.extend(row)
        counts = pd.Series(flat, dtype="object").value_counts() if flat else pd.Series(dtype="int64")
        out["label_mode"] = "multi"
        out["n_classes"] = int(len(counts))
        out["top_labels"] = {str(k): int(v) for k, v in counts.head(20).items()}
        out["rare_labels_lt_10"] = int((counts < 10).sum()) if len(counts) else 0
    else:
        out["label_mode"] = "none"
        out["n_classes"] = 0
        out["top_labels"] = {}
        out["rare_labels_lt_10"] = None

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROCESSED_DIR / "teleconsultations_for_training.csv",
        help="CSV de treino exportado por prepare_real_dataset.py",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROCESSED_DIR / "dataset_audit_summary.json",
        help="Resumo da auditoria em JSON",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Arquivo inexistente: {args.input}")

    df = pd.read_csv(args.input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    report = audit_dataset(df)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Auditoria salva em: {args.output_json}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
