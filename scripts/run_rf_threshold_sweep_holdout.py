"""
Curva threshold x cobertura x desempenho — TF-IDF+RF (holdout 14 classes, sem demog).

Métricas por threshold τ:
  - fallback_rate, coverage (= 1 - fallback_rate)
  - accuracy e macro-F1 apenas nos casos NÃO abstidos (top-1 da política de threshold)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_specialty_tfidf_rf_holdout import (  # noqa: E402
    DEFAULT_CONFIG,
    _feature_flags,
    _load_json,
    _load_split,
)
# Treino inline (uma vez) — sweep só reavalia thresholds nas probabilidades
from scipy.sparse import csr_matrix, hstack  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction import text as sk_text  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

from teleconsultations.inference import suggest_labels_with_threshold  # noqa: E402
from scripts.run_specialty_tfidf_rf_holdout import (  # noqa: E402
    _code_matrix,
    _demographics_enabled,
)

OUT_DIR = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout/threshold_sweep"
)

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]


def _fit_holdout_proba(
    cfg: dict,
    *,
    max_text_features: int,
    use_text: bool,
    use_ciap: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], LabelEncoder]:
    """Treina RF uma vez; retorna proba (n, n_classes), y_test encoded, nomes das classes."""
    use_demog = _demographics_enabled(cfg)
    train_df, test_df = _load_split(cfg, use_ciap=use_ciap)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["specialty_label"].astype(str))
    y_test = le.transform(test_df["specialty_label"].astype(str))

    x_code_train, x_code_test, _ = (
        _code_matrix(train_df, test_df)
        if use_ciap
        else (np.zeros((len(train_df), 0)), np.zeros((len(test_df), 0)), [])
    )

    x_parts_train: list = []
    x_parts_test: list = []

    if use_text:
        vec = sk_text.TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_text_features,
            min_df=2,
            sublinear_tf=True,
        )
        x_parts_train.append(vec.fit_transform(train_df["primary_text"].astype(str)))
        x_parts_test.append(vec.transform(test_df["primary_text"].astype(str)))

    if use_ciap and x_code_train.shape[1] > 0:
        x_parts_train.append(csr_matrix(x_code_train))
        x_parts_test.append(csr_matrix(x_code_test))

    if use_demog and "patient_age" in train_df.columns:
        from scripts.run_specialty_tfidf_rf_holdout import _demog_matrix  # noqa: E402

        xd_tr, xd_te, _ = _demog_matrix(train_df, test_df)
        x_parts_train.append(xd_tr)
        x_parts_test.append(xd_te)

    x_train = x_parts_train[0] if len(x_parts_train) == 1 else hstack(x_parts_train, format="csr")
    x_test = x_parts_test[0] if len(x_parts_test) == 1 else hstack(x_parts_test, format="csr")

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_test)
    label_names = le.inverse_transform(clf.classes_).tolist()
    return proba, y_test, label_names, le


def _eval_threshold(
    proba: np.ndarray,
    y_test: np.ndarray,
    label_names: list[str],
    y_true_names: np.ndarray,
    *,
    threshold: float,
    low_confidence_threshold: float,
    top_k: int,
) -> dict:
    suggestions = [
        suggest_labels_with_threshold(
            probs=row,
            labels=label_names,
            threshold=threshold,
            low_confidence_threshold=low_confidence_threshold,
            fallback_label="Sem sugestao",
            top_k=top_k,
        )
        for row in proba
    ]
    fallback_mask = np.array([s == ["Sem sugestao"] for s in suggestions], dtype=bool)
    n = len(suggestions)
    fb_n = int(fallback_mask.sum())
    fallback_rate = fb_n / n
    coverage = 1.0 - fallback_rate

    y_pred = np.array(
        ["Sem sugestao" if fb else s[0] for fb, s in zip(fallback_mask, suggestions)],
        dtype=object,
    )
    covered = ~fallback_mask
    n_covered = int(covered.sum())

    if n_covered == 0:
        acc_cov = 0.0
        macro_f1_cov = 0.0
    else:
        yt = y_true_names[covered]
        yp = y_pred[covered]
        acc_cov = float(accuracy_score(yt, yp))
        all_labels = sorted(set(y_true_names.tolist()))
        macro_f1_cov = float(
            f1_score(yt, yp, average="macro", zero_division=0, labels=all_labels)
        )

    return {
        "threshold": threshold,
        "n_eval": n,
        "fallback_count": fb_n,
        "fallback_rate": round(fallback_rate, 4),
        "coverage": round(coverage, 4),
        "n_covered": n_covered,
        "accuracy_covered": round(acc_cov, 4),
        "macro_f1_covered": round(macro_f1_cov, 4),
        "low_confidence_threshold": low_confidence_threshold,
        "top_k": top_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--thresholds",
        type=str,
        default=",".join(str(t) for t in THRESHOLDS),
    )
    parser.add_argument("--low-confidence-threshold", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-text-features", type=int, default=20000)
    args = parser.parse_args()

    cfg = _load_json(args.config)
    use_text, use_ciap, _ = _feature_flags(cfg, cli_use_text=None)
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    print("[sweep] Treinando RF (uma vez)...", flush=True)
    proba, y_test, label_names, le = _fit_holdout_proba(
        cfg,
        max_text_features=args.max_text_features,
        use_text=use_text,
        use_ciap=use_ciap,
    )
    y_true_names = le.inverse_transform(y_test)

    rows = [
        _eval_threshold(
            proba,
            y_test,
            label_names,
            y_true_names,
            threshold=t,
            low_confidence_threshold=args.low_confidence_threshold,
            top_k=args.top_k,
        )
        for t in thresholds
    ]
    df = pd.DataFrame(rows).sort_values("threshold")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "rf_threshold_sweep_sem_demog.csv"
    md_path = out_dir / "rf_threshold_sweep_sem_demog.md"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    lines = [
        "# TF-IDF + RF — sweep de threshold (sem demografia, texto + CIAP)",
        "",
        f"Holdout n={len(y_test)} | `low_confidence_threshold`={args.low_confidence_threshold} "
        f"| `top_k`={args.top_k}",
        "",
        "Métricas nos casos **cobertos** (não abstidos): top-1 da lista com prob ≥ τ.",
        "",
        "| τ | fallback rate | coverage | n cobertos | accuracy (cobertos) | macro-F1 (cobertos) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['threshold']:.2f} | {100 * r['fallback_rate']:.1f}% | "
            f"{100 * r['coverage']:.1f}% | {int(r['n_covered'])} | "
            f"{100 * r['accuracy_covered']:.1f}% | {r['macro_f1_covered']:.3f} |"
        )
    lines.append("")
    lines.append(f"_CSV: `{csv_path.relative_to(REPO)}`_")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    meta = {
        "feature_mode": "text+ciap",
        "cohort_split_id": cfg.get("dataset", {}).get("cohort_split_id"),
        "thresholds": thresholds,
        "low_confidence_threshold": args.low_confidence_threshold,
        "top_k": args.top_k,
    }
    (out_dir / "rf_threshold_sweep_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(df.to_string(index=False))
    print(f"\nCSV: {csv_path}\nMD:  {md_path}")


if __name__ == "__main__":
    main()
