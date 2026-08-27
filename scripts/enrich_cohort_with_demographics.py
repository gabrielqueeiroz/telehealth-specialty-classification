"""
Enriquece coorte random holdout com idade/sexo (patients) e primary_text_slm.

Uso:
  python scripts/enrich_cohort_with_demographics.py
  python scripts/enrich_cohort_with_demographics.py --split-dir split_20260529_193236
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.preprocessing.demographics import enrich_cohort_frame  # noqa: E402

DEFAULT_SPLIT = (
    REPO
    / "teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="_demog",
        help="Sufixo do diretorio de saida (split_..._demog).",
    )
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(split_dir)

    out_dir = split_dir.parent / f"{split_dir.name}{args.output_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(split_dir / "cohort_train.csv", encoding="utf-8")
    test = pd.read_csv(split_dir / "cohort_test.csv", encoding="utf-8")
    train_e = enrich_cohort_frame(train)
    test_e = enrich_cohort_frame(test)

    export_cols = [
        "teleconsultation_id",
        "registration_datetime",
        "specialty_label",
        "primary_text",
        "primary_text_slm",
        "patient_age",
        "patient_sex",
        "status_normalized",
        "case_id",
    ]
    for df in (train_e, test_e):
        if "case_id" not in df.columns and "teleconsultation_id" in df.columns:
            df["case_id"] = df["teleconsultation_id"].astype(str)

    train_out = train_e[[c for c in export_cols if c in train_e.columns]]
    test_out = test_e[[c for c in export_cols if c in test_e.columns]]
    train_out.to_csv(out_dir / "cohort_train.csv", index=False, encoding="utf-8")
    test_out.to_csv(out_dir / "cohort_test.csv", index=False, encoding="utf-8")

    vocab_src = split_dir / "vocabulario_14_elegiveis.json"
    if vocab_src.is_file():
        shutil.copy2(vocab_src, out_dir / "vocabulario_14_elegiveis.json")

    for extra in ("class_eligibility_and_split.csv", "split_assignments.csv"):
        src = split_dir / extra
        if src.is_file():
            shutil.copy2(src, out_dir / extra)

    def _cov(df: pd.DataFrame) -> dict:
        return {
            "n": int(len(df)),
            "age_known_rate": float(df["patient_age"].notna().mean()),
            "sex_known_rate": float((df["patient_sex"] != "desconhecido").mean()),
            "slm_prefix_rate": float(
                df["primary_text_slm"].astype(str).str.startswith("Idade:").mean()
            ),
        }

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_split_dir": str(split_dir),
        "cohort_split_id": f"{split_dir.name}{args.output_suffix}",
        "demographics_source": "data/internal/patients_internal.csv",
        "join_key": "teleconsultation_id -> patient_id -> patients.doc_id",
        "train": _cov(train_out),
        "test": _cov(test_out),
        "output_files": {
            "train_csv": str(out_dir / "cohort_train.csv"),
            "test_csv": str(out_dir / "cohort_test.csv"),
        },
    }
    (out_dir / "split_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "output_dir": str(out_dir), "meta": meta}, indent=2))


if __name__ == "__main__":
    main()
