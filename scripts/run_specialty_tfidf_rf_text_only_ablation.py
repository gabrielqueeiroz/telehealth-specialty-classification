"""Auditoria das 36 features CIAP + ablacao TF-IDF-only no holdout final.

Nao sobrescreve specialty_rh_tfidf_rf_* nem tfidf_rf_no_fallback.

Uso:
  python scripts/run_specialty_tfidf_rf_text_only_ablation.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import text as sk_text
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_specialty_tfidf_rf_holdout import _code_matrix, _load_json, _load_split, _resolve  # noqa: E402
from teleconsultations.config import CIAP2_JSON  # noqa: E402
from teleconsultations.dataset import _extract_code_dict  # noqa: E402
from teleconsultations.ontologies.ciap2 import load_ciap2_index  # noqa: E402
from teleconsultations.preprocessing.codes import extract_text_codes  # noqa: E402

SPLIT_DIR = REPO / "teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236"
PREV_PREDS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout"
    / "specialty_rh_tfidf_rf_predictions.csv"
)
PREV_METRICS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout"
    / "specialty_rh_tfidf_rf_metrics.json"
)
VOCAB_JSON = SPLIT_DIR / "vocabulario_14_elegiveis.json"

RF_HYPERPARAMS = {
    "n_estimators": 300,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": "balanced_subsample",
}


def _metrics(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> dict:
    y_true_s = y_true.astype(str)
    y_pred_s = y_pred.astype(str)
    report = classification_report(y_true_s, y_pred_s, labels=labels, output_dict=True, zero_division=0)
    p, r, f, _ = precision_recall_fscore_support(
        y_true_s, y_pred_s, labels=labels, average="macro", zero_division=0
    )
    _, _, fw, _ = precision_recall_fscore_support(
        y_true_s, y_pred_s, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": float((y_true_s == y_pred_s).mean()),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "weighted_f1": float(fw),
        "classification_report": report,
    }


def _per_class(report: dict, labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "specialty": lab,
                "precision": report[lab]["precision"],
                "recall": report[lab]["recall"],
                "f1": report[lab]["f1-score"],
                "support": int(report[lab]["support"]),
            }
            for lab in labels
        ]
    )


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _delta(a: float, b: float) -> str:
    return f"{b - a:+.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "configs/lora/specialty_random_holdout/tfidf_rf_no_fallback.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO
        / "teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_text_only",
    )
    parser.add_argument("--max-text-features", type=int, default=20000)
    args = parser.parse_args()

    cfg = _load_json(args.config)
    labels = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    prev_pred = pd.read_csv(PREV_PREDS, encoding="utf-8")
    prev_metrics = _load_json(PREV_METRICS)
    ciap_index = load_ciap2_index(CIAP2_JSON)
    display = ciap_index["code_to_display"]

    train_df, test_df = _load_split(cfg, use_ciap=True)
    x_code_train, x_code_test, ciap_names = _code_matrix(train_df, test_df)

    train_has = (x_code_train.sum(axis=1) > 0)
    test_has = (x_code_test.sum(axis=1) > 0)
    all_dicts = train_df["code_dict"].tolist() + test_df["code_dict"].tolist()
    n_empty = sum(1 for d in all_dicts if not d)

    feature_rows = []
    for i, name in enumerate(ciap_names):
        code = name.replace("ciap_", "", 1)
        n_tr = int(x_code_train[:, i].sum())
        n_te = int(x_code_test[:, i].sum())
        feature_rows.append(
            {
                "feature": name,
                "ciap_code": code,
                "display": display.get(code, ""),
                "n_train": n_tr,
                "n_test": n_te,
                "n_holdout_total": n_tr + n_te,
            }
        )
    features_df = pd.DataFrame(feature_rows).sort_values("n_holdout_total", ascending=False)

    # overlap with TF-IDF vocab (fit on train only, same hyperparams)
    vec = sk_text.TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=args.max_text_features,
        min_df=2,
        sublinear_tf=True,
    )
    x_txt_train = vec.fit_transform(train_df["primary_text"].astype(str))
    x_txt_test = vec.transform(test_df["primary_text"].astype(str))
    vocab = set(vec.get_feature_names_out())
    features_df["in_tfidf_vocab"] = features_df["ciap_code"].str.lower().isin(vocab)

    audit = {
        "n_ciap_features": len(ciap_names),
        "ciap_feature_names": ciap_names,
        "source": {
            "column_used_for_extraction": "primary_text",
            "not_a_dedicated_ciap_field": True,
            "extractor": "teleconsultations.preprocessing.codes.extract_text_codes",
            "wrapper": "teleconsultations.dataset._extract_code_dict(include_cid10=False)",
            "holdout_wiring": "scripts/run_specialty_tfidf_rf_holdout.py::_load_split + _code_matrix + hstack",
        },
        "missing_ciap_treatment": (
            "code_dict vazio -> fillna(0); caso sem codigo recebe vetor de zeros. "
            "Se nenhum codigo em nenhum caso, o runner aborta com RuntimeError."
        ),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_train_with_any_ciap": int(train_has.sum()),
        "n_test_with_any_ciap": int(test_has.sum()),
        "pct_test_with_any_ciap": float(test_has.mean()),
        "n_cases_empty_code_dict": int(n_empty),
        "n_ciap_codes_also_in_tfidf_vocab": int(features_df["in_tfidf_vocab"].sum()),
        "n_tfidf_features": int(x_txt_train.shape[1]),
    }

    # --- ablation: TF-IDF only ---
    started = datetime.now(timezone.utc).isoformat()
    le = LabelEncoder()
    y_train = le.fit_transform(train_df["specialty_label"].astype(str))
    y_true = test_df["specialty_label"].astype(str)

    clf = RandomForestClassifier(**RF_HYPERPARAMS)
    t0 = time.perf_counter()
    clf.fit(x_txt_train, y_train)
    train_elapsed_s = time.perf_counter() - t0
    proba = clf.predict_proba(x_txt_test)
    pred_idx = clf.classes_.take(np.argmax(proba, axis=1), axis=0)
    pred_sk = clf.predict(x_txt_test)
    y_pred = pd.Series(le.inverse_transform(pred_idx), dtype=str)
    n_predict_ne_argmax = int(np.sum(pred_sk != pred_idx))

    m_new = _metrics(y_true, y_pred, labels)
    m_with = _metrics(prev_pred["y_true"], prev_pred["y_pred_model"], labels)

    y_with = prev_pred["y_pred_model"].astype(str).to_numpy()
    y_true_np = y_true.to_numpy()
    y_abl = y_pred.to_numpy()
    changed = y_with != y_abl
    to_wrong = changed & (y_with == y_true_np) & (y_abl != y_true_np)
    to_right = changed & (y_with != y_true_np) & (y_abl == y_true_np)

    by_spec = []
    for lab in labels:
        mask = y_true_np == lab
        by_spec.append(
            {
                "specialty": lab,
                "n_test": int(mask.sum()),
                "n_changed": int(changed[mask].sum()),
                "correct_to_incorrect": int(to_wrong[mask].sum()),
                "incorrect_to_correct": int(to_right[mask].sum()),
                "acc_with_ciap": float((y_with[mask] == y_true_np[mask]).mean()) if mask.any() else None,
                "acc_text_only": float((y_abl[mask] == y_true_np[mask]).mean()) if mask.any() else None,
            }
        )
    by_spec_df = pd.DataFrame(by_spec).sort_values("n_changed", ascending=False)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_out = pd.DataFrame(
        {
            "case_id": test_df["case_id"].astype(str),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_pred_with_ciap_published": y_with,
            "changed": changed.astype(int),
            "decision": "argmax_predict_proba_tfidf_only",
        }
    )
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    per_class = _per_class(m_new["classification_report"], labels)

    metrics = {
        "experiment_id": "tfidf_rf_text_only",
        "decision_rule": "y_hat = argmax_i P(y=i|x)",
        "feature_mode": "text",
        "n_eval": int(len(test_df)),
        "n_train": int(len(train_df)),
        "n_classes_eval": 14,
        "accuracy": m_new["accuracy"],
        "macro_precision": m_new["macro_precision"],
        "macro_recall": m_new["macro_recall"],
        "macro_f1": m_new["macro_f1"],
        "weighted_f1": m_new["weighted_f1"],
        "n_features_text": int(x_txt_train.shape[1]),
        "n_features_ciap": 0,
        "predict_equals_argmax": n_predict_ne_argmax == 0,
        "train_elapsed_s": float(train_elapsed_s),
        "cohort_split_id": "split_20260529_193236",
        "rf_hyperparams": RF_HYPERPARAMS,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "note": "Ablacao: remove somente as 36 features CIAP. Nao substitui o baseline canonico.",
    }
    comparison = {
        "with_ciap_published_y_pred_model": m_with,
        "text_only_this_run": {k: v for k, v in m_new.items() if k != "classification_report"},
        "delta_text_only_minus_with_ciap": {
            k: m_new[k] - m_with[k]
            for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
        },
        "n_predictions_changed": int(changed.sum()),
        "correct_to_incorrect": int(to_wrong.sum()),
        "incorrect_to_correct": int(to_right.sum()),
        "net_correct_change": int(to_right.sum()) - int(to_wrong.sum()),
    }

    features_df.to_csv(out_dir / "ciap_36_features.csv", index=False, encoding="utf-8")
    pred_out.to_csv(out_dir / "tfidf_rf_text_only_predictions.csv", index=False, encoding="utf-8")
    cm.to_csv(out_dir / "tfidf_rf_text_only_confusion_matrix.csv", encoding="utf-8")
    per_class.to_csv(out_dir / "tfidf_rf_text_only_per_class.csv", index=False, encoding="utf-8")
    by_spec_df.to_csv(out_dir / "tfidf_rf_text_only_changes_by_specialty.csv", index=False, encoding="utf-8")
    (out_dir / "ciap_feature_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "tfidf_rf_text_only_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    cmp_dump = json.loads(json.dumps(comparison, default=lambda o: None))
    # drop nested report if present
    if isinstance(cmp_dump.get("with_ciap_published_y_pred_model"), dict):
        cmp_dump["with_ciap_published_y_pred_model"].pop("classification_report", None)
    (out_dir / "tfidf_rf_text_only_comparison.json").write_text(
        json.dumps(cmp_dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# Ablacao TF-IDF-only (sem 36 features CIAP)",
        "",
        "Nao substitui `specialty_rh_tfidf_rf_*`.",
        "",
        "## Comparacao (argmax)",
        "",
        "| Metrica | TF-IDF + CIAP + RF | TF-IDF-only + RF | Diferenca |",
        "| --- | ---: | ---: | ---: |",
        f"| Accuracy | {_fmt(m_with['accuracy'])} | {_fmt(m_new['accuracy'])} | {_delta(m_with['accuracy'], m_new['accuracy'])} |",
        f"| Macro-Precision | {_fmt(m_with['macro_precision'])} | {_fmt(m_new['macro_precision'])} | {_delta(m_with['macro_precision'], m_new['macro_precision'])} |",
        f"| Macro-Recall | {_fmt(m_with['macro_recall'])} | {_fmt(m_new['macro_recall'])} | {_delta(m_with['macro_recall'], m_new['macro_recall'])} |",
        f"| Macro-F1 | {_fmt(m_with['macro_f1'])} | {_fmt(m_new['macro_f1'])} | {_delta(m_with['macro_f1'], m_new['macro_f1'])} |",
        f"| Weighted-F1 | {_fmt(m_with['weighted_f1'])} | {_fmt(m_new['weighted_f1'])} | {_delta(m_with['weighted_f1'], m_new['weighted_f1'])} |",
        "",
        f"Predicoes que mudaram: **{int(changed.sum())} / 1315**. "
        f"Correto→incorreto: {int(to_wrong.sum())}. Incorreto→correto: {int(to_right.sum())}.",
        "",
        f"Casos de teste com algum CIAP extraido: {int(test_has.sum())}/{len(test_df)} "
        f"({100.0 * float(test_has.mean()):.1f}%). "
        f"Codigos CIAP tambem presentes no vocabulario TF-IDF: "
        f"{int(features_df['in_tfidf_vocab'].sum())}/{len(ciap_names)}.",
    ]
    (out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"audit": audit, "metrics": metrics, "comparison": cmp_dump}, ensure_ascii=False, indent=2))
    print(f"Saida: {out_dir}")


if __name__ == "__main__":
    main()
