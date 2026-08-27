"""
Gera coorte LoRA v2-stable com split random holdout estratificado por classe.

Regras:
- Elegibilidade: n >= min_class_n por especialidade (default 30).
- Treino: train_per_class amostras aleatorias por classe (default 25).
- Teste: demais casos das classes elegiveis (>= min_class_n - train_per_class).

Uso:
  python scripts/build_cohort_random_holdout.py
  python scripts/build_cohort_random_holdout.py --train-per-class 25 --min-class-n 30 --random-state 42
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import build_classification_table, load_internal  # noqa: E402

DEFAULT_OUT = (
    REPO
    / "teleconsultations"
    / "processed"
    / "experiments"
    / "cohort_random_holdout"
)

EXPORT_COLS = [
    "teleconsultation_id",
    "registration_datetime",
    "specialty_label",
    "primary_text",
    "status_normalized",
]


def _resolve_internal_path(path: Path | None) -> Path:
    if path and path.is_file():
        return path
    for candidate in (
        REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv",
        REPO / "data" / "internal" / "teleconsultations_internal.csv",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Nao foi encontrado teleconsultations_internal.csv")


def load_cohort_table(
    *,
    internal_csv: Path | None,
    cohort_start: str | None,
    min_label_count: int,
) -> pd.DataFrame:
    csv_path = _resolve_internal_path(internal_csv)
    df = build_classification_table(
        load_internal(csv_path, prefer_parquet=False),
        target_mode="single",
        status="completed",
        min_label_count=min_label_count,
        with_code_dict=False,
        include_cid10=False,
        normalize_specialties=True,
        split_unspecified_neurology=True,
    )
    ts = pd.to_datetime(df["registration_datetime"], errors="coerce", utc=True)
    df = df.assign(_ts=ts).dropna(subset=["_ts"])
    if cohort_start:
        start = pd.Timestamp(cohort_start, tz="UTC")
        df = df[df["_ts"] >= start].copy()
    if "teleconsultation_id" not in df.columns and "doc_id" in df.columns:
        df["teleconsultation_id"] = df["doc_id"].astype(str)
    return df


def split_random_holdout(
    df: pd.DataFrame,
    *,
    train_per_class: int,
    min_class_n: int,
    random_state: int,
    label_col: str = "specialty_label",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = df[label_col].astype(str).value_counts()
    eligible = counts[counts >= min_class_n].index.tolist()
    excluded = counts[counts < min_class_n].index.tolist()

    eligible_df = df[df[label_col].isin(eligible)].copy()
    rng = np.random.default_rng(random_state)

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for label in sorted(eligible):
        group = eligible_df[eligible_df[label_col] == label]
        n_total = len(group)
        if n_total < train_per_class:
            raise ValueError(
                f"Classe {label!r}: n={n_total} < train_per_class={train_per_class}"
            )
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        train_parts.append(eligible_df.loc[idx[:train_per_class]])
        test_parts.append(eligible_df.loc[idx[train_per_class:]])
        summary_rows.append(
            {
                "specialty_label": label,
                "n_total": n_total,
                "n_train": train_per_class,
                "n_test": n_total - train_per_class,
                "elegivel": True,
            }
        )

    for label in sorted(excluded):
        summary_rows.append(
            {
                "specialty_label": label,
                "n_total": int(counts[label]),
                "n_train": 0,
                "n_test": 0,
                "elegivel": False,
            }
        )

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["elegivel", "n_total"], ascending=[False, False]
    )
    return train_df, test_df, summary_df


def _export_cols(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in EXPORT_COLS if c in df.columns]
    out = df[cols].copy()
    out["case_id"] = out["teleconsultation_id"].astype(str)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-csv", type=Path, default=None)
    parser.add_argument("--train-per-class", type=int, default=25)
    parser.add_argument("--min-class-n", type=int, default=30)
    parser.add_argument("--min-label-count", type=int, default=5)
    parser.add_argument("--cohort-start", type=str, default="2025-01-01")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.train_per_class >= args.min_class_n:
        raise ValueError(
            f"train_per_class ({args.train_per_class}) deve ser < min_class_n ({args.min_class_n})"
        )

    df = load_cohort_table(
        internal_csv=args.internal_csv,
        cohort_start=args.cohort_start,
        min_label_count=args.min_label_count,
    )
    train_df, test_df, summary_df = split_random_holdout(
        df,
        train_per_class=args.train_per_class,
        min_class_n=args.min_class_n,
        random_state=args.random_state,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / f"split_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    train_out = _export_cols(train_df)
    test_out = _export_cols(test_df)
    train_out.to_csv(run_dir / "cohort_train.csv", index=False, encoding="utf-8")
    test_out.to_csv(run_dir / "cohort_test.csv", index=False, encoding="utf-8")
    summary_df.to_csv(run_dir / "class_eligibility_and_split.csv", index=False, encoding="utf-8")

    assignments = pd.concat(
        [
            train_out[["case_id", "specialty_label"]].assign(split="train"),
            test_out[["case_id", "specialty_label"]].assign(split="test"),
        ],
        ignore_index=True,
    )
    assignments.to_csv(run_dir / "split_assignments.csv", index=False, encoding="utf-8")

    internal_path = _resolve_internal_path(args.internal_csv)
    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "internal_csv": str(internal_path),
        "cohort_start": args.cohort_start,
        "min_label_count": args.min_label_count,
        "min_class_n": args.min_class_n,
        "train_per_class": args.train_per_class,
        "random_state": args.random_state,
        "split_strategy": "random_holdout_stratified",
        "n_cohort_total": int(len(df)),
        "n_classes_total": int(df["specialty_label"].nunique()),
        "n_classes_eligible": int(summary_df["elegivel"].sum()),
        "n_classes_excluded": int((~summary_df["elegivel"]).sum()),
        "n_train": int(len(train_out)),
        "n_test": int(len(test_out)),
        "min_test_per_eligible_class": int(args.min_class_n - args.train_per_class),
        "output_files": {
            "train_csv": str(run_dir / "cohort_train.csv"),
            "test_csv": str(run_dir / "cohort_test.csv"),
            "summary_csv": str(run_dir / "class_eligibility_and_split.csv"),
            "assignments_csv": str(run_dir / "split_assignments.csv"),
        },
    }
    (run_dir / "split_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[ok] Coorte v2-stable: n={meta['n_cohort_total']} classes={meta['n_classes_total']}")
    print(f"[ok] Elegiveis (n>={args.min_class_n}): {meta['n_classes_eligible']}")
    print(f"[ok] Excluidas: {meta['n_classes_excluded']}")
    print(f"[ok] Train={meta['n_train']} Test={meta['n_test']} (seed={args.random_state})")
    print(f"[ok] Artefatos: {run_dir}")


if __name__ == "__main__":
    main()
