"""Emit per-specialty metrics from shadow_mode_predictions.csv (qualification text).

Uses the same label space as `run_shadow_mode_experiment` (all classes after
`build_classification_table`), so macro-F1 matches `shadow_mode_metrics.json`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from sklearn.metrics import classification_report

from teleconsultations.dataset import build_classification_table, load_internal


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--predictions-csv",
        type=Path,
        default=Path("teleconsultations/processed/experiments/v2_stable_from_2025_01/shadow_mode_predictions.csv"),
    )
    p.add_argument(
        "--internal-csv",
        type=Path,
        default=Path("teleconsultations/internal/teleconsultations_internal.csv"),
        help="Same input as the shadow run (for full label list / comparability).",
    )
    p.add_argument(
        "--min-label-count",
        type=int,
        default=5,
    )
    p.add_argument(
        "--pred-col",
        default="y_pred_top1_model",
        help="y_pred_top1_model = top-1 RF (same as global F1 in shadow).",
    )
    args = p.parse_args()

    df_full = build_classification_table(
        load_internal(path=args.internal_csv),
        min_label_count=args.min_label_count,
    )
    labels = sorted(df_full["specialty_label"].astype(str).unique())

    pred_df = pd.read_csv(args.predictions_csv)
    yt = pred_df["y_true"].astype(str)
    yp = pred_df[args.pred_col].astype(str)
    rep = classification_report(yt, yp, labels=labels, output_dict=True, zero_division=0)

    rows: list[tuple[str, float, float, float, int]] = []
    for lab in labels:
        block = rep[lab]
        assert isinstance(block, dict)
        rows.append(
            (
                lab,
                float(block["precision"]),
                float(block["recall"]),
                float(block["f1-score"]),
                int(block["support"]),
            )
        )
    rows.sort(key=lambda x: (-x[3], -x[4], x[0]))

    print(f"predictions: {args.predictions_csv}")
    print(f"internal snapshot: {args.internal_csv}")
    print(f"min_label_count: {args.min_label_count}")
    print(f"pred_col: {args.pred_col}")
    print(f"n_classes (label space): {len(labels)}")
    print(f"n_test: {len(pred_df)}")
    print(f"accuracy: {rep['accuracy']:.6f}")
    print(f"macro_f1: {rep['macro avg']['f1-score']:.6f}")
    print(f"weighted_f1: {rep['weighted avg']['f1-score']:.6f}")
    print()
    print("| Especialidade | Precisao | Revocacao | F1 | n (teste) |")
    print("|---|---:|---:|---:|---:|")
    for lab, pr, rc, f1, s in rows:
        print(f"| {lab} | {pr:.3f} | {rc:.3f} | {f1:.3f} | {s} |")


if __name__ == "__main__":
    main()
