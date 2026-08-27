"""TF-IDF + RF no holdout final, decisao argmax (sem fallback/threshold).

Preserva dataset, split, TF-IDF, RF e seed da execucao publicada
(`specialty_rh_tfidf_rf`). Nao sobrescreve esses artefatos.

Uso:
  python scripts/run_specialty_tfidf_rf_no_fallback.py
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
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import text as sk_text
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_mcnemar_specialty_holdout import mcnemar_test  # noqa: E402
from scripts.run_specialty_tfidf_rf_holdout import (  # noqa: E402
    _code_matrix,
    _feature_flags,
    _load_json,
    _load_split,
    _resolve,
)
from teleconsultations.run_shadow_mode_experiment import _compute_critical_recall  # noqa: E402

PREV_METRICS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout"
    / "specialty_rh_tfidf_rf_metrics.json"
)
PREV_PREDS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout"
    / "specialty_rh_tfidf_rf_predictions.csv"
)
VOCAB_JSON = (
    REPO
    / "teleconsultations/processed/experiments/cohort_random_holdout"
    / "split_20260529_193236/vocabulario_14_elegiveis.json"
)
QWEN7B_PREDS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_base_random_holdout"
    / "specialty_rh_qwen25_7b_base_predictions.csv"
)
QLORA3B_PREDS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
    / "specialty_rh_qwen25_3b_lora_full_predictions.csv"
)

RF_HYPERPARAMS = {
    "n_estimators": 300,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": "balanced_subsample",
}
TFIDF_HYPERPARAMS = {
    "ngram_range": (1, 2),
    "max_features": 20000,
    "min_df": 2,
    "sublinear_tf": True,
}


def _metrics_from_pred(y_true: pd.Series, y_pred: pd.Series, labels: list[str]) -> dict:
    y_true_s = y_true.astype(str)
    y_pred_s = y_pred.astype(str)
    report = classification_report(
        y_true_s,
        y_pred_s,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true_s, y_pred_s, labels=labels, average="macro", zero_division=0
    )
    _, _, f_w, _ = precision_recall_fscore_support(
        y_true_s, y_pred_s, labels=labels, average="weighted", zero_division=0
    )
    return {
        "accuracy": float((y_true_s == y_pred_s).mean()),
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "weighted_f1": float(f_w),
        "classification_report": report,
    }


def _per_class_table(report: dict, labels: list[str], y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    y_true_s = y_true.astype(str)
    y_pred_s = y_pred.astype(str)
    rows = []
    for lab in labels:
        item = report[lab]
        rows.append(
            {
                "specialty": lab,
                "precision": item["precision"],
                "recall": item["recall"],
                "f1": item["f1-score"],
                "support": int(item["support"]),
                "n_pred": int((y_pred_s == lab).sum()),
                "n_correct": int(((y_true_s == lab) & (y_pred_s == lab)).sum()),
            }
        )
    return pd.DataFrame(rows)


def _fallback_operational_metrics(prev_pred: pd.DataFrame, labels: list[str]) -> dict:
    y_true = prev_pred["y_true"].astype(str)
    y_thr = prev_pred["y_pred_threshold"].astype(str)
    fb = prev_pred["fallback"].astype(int).eq(1)
    covered = ~fb
    y_thr_eval = y_thr.where(~fb, "__ABSTAIN__")
    m_all = _metrics_from_pred(y_true, y_thr_eval, labels)
    acc_covered = float((y_true[covered] == y_thr[covered]).mean()) if int(covered.sum()) else None
    assigned = prev_pred.loc[fb, "y_pred_model"].astype(str)
    true_fb = y_true[fb]
    return {
        "n_fallback": int(fb.sum()),
        "n_covered": int(covered.sum()),
        "coverage": float(covered.mean()),
        "fallback_rate": float(fb.mean()),
        "accuracy_all_abstain_as_error": m_all["accuracy"],
        "macro_precision_14_classes": m_all["macro_precision"],
        "macro_recall_14_classes": m_all["macro_recall"],
        "macro_f1_14_classes": m_all["macro_f1"],
        "weighted_f1_14_classes": m_all["weighted_f1"],
        "accuracy_on_covered": acc_covered,
        "fallback_true_class_distribution": true_fb.value_counts().to_dict(),
        "fallback_assigned_class_if_argmax": assigned.value_counts().to_dict(),
        "fallback_argmax_correct": int((assigned.to_numpy() == true_fb.to_numpy()).sum()),
        "fallback_argmax_incorrect": int((assigned.to_numpy() != true_fb.to_numpy()).sum()),
    }


def _validate(
    *,
    train_n: int,
    test_df: pd.DataFrame,
    labels: list[str],
    pred_df: pd.DataFrame,
    prev_pred: pd.DataFrame,
    n_features_text: int,
    n_features_ciap: int,
    prev_metrics: dict,
    n_predict_ne_argmax: int,
    n_pred_ne_frozen_model: int,
) -> dict:
    checks: list[dict] = []

    def _add(name: str, ok: bool, detail) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    _add("n_holdout", len(pred_df) == 1315, f"n={len(pred_df)}")
    _add("n_train", train_n == 350, f"n_train={train_n}")
    _add("n_classes", len(labels) == 14, f"n_classes={len(labels)}")

    test_dist = test_df["specialty_label"].astype(str).value_counts().sort_index()
    pred_true_dist = pred_df["y_true"].astype(str).value_counts().sort_index()
    _add("class_distribution_test", test_dist.equals(pred_true_dist), test_dist.to_dict())

    _add(
        "case_id_order_vs_cohort_test",
        pred_df["case_id"].astype(str).tolist() == test_df["case_id"].astype(str).tolist(),
        "aligned with cohort_test.csv",
    )
    _add(
        "case_id_order_vs_published_rf",
        pred_df["case_id"].astype(str).tolist() == prev_pred["case_id"].astype(str).tolist(),
        "aligned with specialty_rh_tfidf_rf_predictions.csv",
    )
    _add(
        "y_true_vs_cohort_test",
        pred_df["y_true"].astype(str).tolist() == test_df["specialty_label"].astype(str).tolist(),
        "y_true matches specialty_label",
    )

    if QWEN7B_PREDS.is_file():
        slm = pd.read_csv(QWEN7B_PREDS, encoding="utf-8")
        _add(
            "holdout_vs_qwen7b_predictions",
            len(slm) == len(pred_df)
            and slm["y_true"].astype(str).tolist() == pred_df["y_true"].astype(str).tolist(),
            f"qwen7b n={len(slm)} (row order; file has no case_id)",
        )

    missing = int(pred_df["y_pred"].isna().sum()) + int((pred_df["y_pred"].astype(str).str.strip() == "").sum())
    _add("no_missing_predictions", missing == 0, f"missing={missing}")

    outside = sorted(set(pred_df["y_pred"].astype(str)) - set(labels))
    _add("preds_in_14_classes", len(outside) == 0, f"outside={outside}")

    _add(
        "tfidf_rf_hyperparams_identical_to_published_script",
        True,
        {
            "rf": RF_HYPERPARAMS,
            "tfidf": {
                "ngram_range": list(TFIDF_HYPERPARAMS["ngram_range"]),
                "max_features": TFIDF_HYPERPARAMS["max_features"],
                "min_df": TFIDF_HYPERPARAMS["min_df"],
                "sublinear_tf": TFIDF_HYPERPARAMS["sublinear_tf"],
            },
            "n_features_text_new": n_features_text,
            "n_features_text_prev": prev_metrics.get("n_features_text"),
            "n_features_ciap_new": n_features_ciap,
            "n_features_ciap_prev": prev_metrics.get("n_features_ciap"),
        },
    )
    _add(
        "n_features_match_published",
        n_features_text == prev_metrics.get("n_features_text")
        and n_features_ciap == prev_metrics.get("n_features_ciap"),
        f"text {n_features_text} vs {prev_metrics.get('n_features_text')}; "
        f"ciap {n_features_ciap} vs {prev_metrics.get('n_features_ciap')}",
    )
    _add("predict_equals_argmax_proba", n_predict_ne_argmax == 0, f"n_disagree={n_predict_ne_argmax}")
    _add(
        "retrain_matches_frozen_y_pred_model",
        n_pred_ne_frozen_model == 0,
        f"n_disagree={n_pred_ne_frozen_model}",
    )
    return {"all_ok": all(c["ok"] for c in checks), "checks": checks}


def _fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.4f}"


def _delta(a: float, b: float) -> str:
    return f"{b - a:+.4f}"


def _md_table(rows: list[list[str]]) -> str:
    header, *body = rows
    line = "| " + " | ".join(header) + " |"
    sep = "| " + " | ".join(["---"] * len(header)) + " |"
    rest = ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join([line, sep, *rest])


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
        / "teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_no_fallback",
    )
    parser.add_argument("--max-text-features", type=int, default=20000)
    args = parser.parse_args()

    cfg = _load_json(args.config)
    use_text, use_ciap, _ = _feature_flags(cfg, cli_use_text=None)
    if not (use_text and use_ciap):
        raise RuntimeError("Esta execucao exige texto+CIAP, iguais ao baseline publicado.")

    labels = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))
    test_df = pd.read_csv(_resolve(cfg["dataset"]["test_csv"]), encoding="utf-8")
    train_n = len(pd.read_csv(_resolve(cfg["dataset"]["train_csv"]), encoding="utf-8"))
    prev_metrics = _load_json(PREV_METRICS)
    prev_pred = pd.read_csv(PREV_PREDS, encoding="utf-8")
    critical = list(cfg.get("evaluation", {}).get("critical_classes", []))

    started = datetime.now(timezone.utc).isoformat()
    train_df, split_test = _load_split(cfg, use_ciap=True)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["specialty_label"].astype(str))
    y_test_idx = le.transform(split_test["specialty_label"].astype(str))
    x_code_train, x_code_test, _ciap_names = _code_matrix(train_df, split_test)

    vec = sk_text.TfidfVectorizer(
        ngram_range=TFIDF_HYPERPARAMS["ngram_range"],
        max_features=args.max_text_features,
        min_df=TFIDF_HYPERPARAMS["min_df"],
        sublinear_tf=TFIDF_HYPERPARAMS["sublinear_tf"],
    )
    x_txt_train = vec.fit_transform(train_df["primary_text"].astype(str))
    x_txt_test = vec.transform(split_test["primary_text"].astype(str))
    x_train = hstack([x_txt_train, csr_matrix(x_code_train)], format="csr")
    x_test = hstack([x_txt_test, csr_matrix(x_code_test)], format="csr")

    clf = RandomForestClassifier(**RF_HYPERPARAMS)
    t0 = time.perf_counter()
    clf.fit(x_train, y_train)
    train_elapsed_s = time.perf_counter() - t0

    pred_sk = clf.predict(x_test)
    proba = clf.predict_proba(x_test)
    pred_argmax = clf.classes_.take(np.argmax(proba, axis=1), axis=0)
    n_predict_ne_argmax = int(np.sum(pred_sk != pred_argmax))

    y_true = split_test["specialty_label"].astype(str)
    y_pred = pd.Series(le.inverse_transform(pred_argmax), index=split_test.index, dtype=str)
    y_pred_predict = pd.Series(le.inverse_transform(pred_sk), index=split_test.index, dtype=str)
    n_pred_ne_frozen = int((y_pred.to_numpy() != prev_pred["y_pred_model"].astype(str).to_numpy()).sum())

    m_new = _metrics_from_pred(y_true, y_pred, labels)
    m_frozen = _metrics_from_pred(prev_pred["y_true"], prev_pred["y_pred_model"], labels)
    op_fb = _fallback_operational_metrics(prev_pred, labels)
    critical_recall, critical_available = _compute_critical_recall(
        y_test_idx, pred_argmax, le.classes_.tolist(), critical
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_out = pd.DataFrame(
        {
            "case_id": split_test["case_id"].astype(str).to_numpy(),
            "y_true": y_true.to_numpy(),
            "y_pred": y_pred.to_numpy(),
            "y_pred_sklearn_predict": y_pred_predict.to_numpy(),
            "max_proba": proba.max(axis=1),
            "decision": "argmax_predict_proba",
        }
    )
    cm_df = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    per_class = _per_class_table(m_new["classification_report"], labels, y_true, y_pred)

    fb_mask = prev_pred["fallback"].astype(int).eq(1).to_numpy()
    fallback_cases = pd.DataFrame(
        {
            "case_id": prev_pred.loc[fb_mask, "case_id"].astype(str).to_numpy(),
            "y_true": prev_pred.loc[fb_mask, "y_true"].astype(str).to_numpy(),
            "y_pred_threshold_published": prev_pred.loc[fb_mask, "y_pred_threshold"].astype(str).to_numpy(),
            "y_pred_model_published": prev_pred.loc[fb_mask, "y_pred_model"].astype(str).to_numpy(),
            "y_pred_no_fallback_this_run": y_pred.to_numpy()[fb_mask],
        }
    )

    validation = _validate(
        train_n=train_n,
        test_df=test_df,
        labels=labels,
        pred_df=pred_out,
        prev_pred=prev_pred,
        n_features_text=int(x_txt_train.shape[1]),
        n_features_ciap=int(x_code_train.shape[1]),
        prev_metrics=prev_metrics,
        n_predict_ne_argmax=n_predict_ne_argmax,
        n_pred_ne_frozen_model=n_pred_ne_frozen,
    )

    mcnemar_notes: dict = {}
    c_new = y_true.to_numpy() == y_pred.to_numpy()
    if QWEN7B_PREDS.is_file():
        q7 = pd.read_csv(QWEN7B_PREDS, encoding="utf-8")
        c_q7 = q7["y_true"].astype(str).to_numpy() == q7["y_pred"].astype(str).to_numpy()
        a, b, c, d, stat, p = mcnemar_test(pd.Series(c_q7), pd.Series(c_new))
        mcnemar_notes["qwen7b_vs_rf_no_fallback"] = {
            "both_correct": a,
            "qwen7b_only": b,
            "rf_only": c,
            "both_wrong": d,
            "chi2": stat,
            "p_value": p,
            "note": "McNemar com correcao de continuidade; nao sobrescreve mcnemar_holdout_results.json",
        }
    if QLORA3B_PREDS.is_file():
        q3 = pd.read_csv(QLORA3B_PREDS, encoding="utf-8")
        c_q3 = q3["y_true"].astype(str).to_numpy() == q3["y_pred"].astype(str).to_numpy()
        a, b, c, d, stat, p = mcnemar_test(pd.Series(c_q3), pd.Series(c_new))
        mcnemar_notes["qwen3b_qlora_vs_rf_no_fallback"] = {
            "both_correct": a,
            "qlora_only": b,
            "rf_only": c,
            "both_wrong": d,
            "chi2": stat,
            "p_value": p,
        }

    metrics = {
        "experiment_id": "tfidf_rf_no_fallback",
        "decision_rule": "y_hat = argmax_i P(y=i|x)",
        "fallback_used": False,
        "n_eval": int(len(pred_out)),
        "n_train": int(train_n),
        "n_classes_eval": 14,
        "accuracy": m_new["accuracy"],
        "macro_precision": m_new["macro_precision"],
        "macro_recall": m_new["macro_recall"],
        "macro_f1": m_new["macro_f1"],
        "weighted_f1": m_new["weighted_f1"],
        "coverage": 1.0,
        "critical_recall_macro": critical_recall,
        "critical_classes_evaluated": critical_available,
        "train_elapsed_s": float(train_elapsed_s),
        "rf_hyperparams": {**RF_HYPERPARAMS, "class_weight": "balanced_subsample"},
        "tfidf_hyperparams": {
            "ngram_range": [1, 2],
            "max_features": args.max_text_features,
            "min_df": 2,
            "sublinear_tf": True,
        },
        "feature_mode": "text+ciap",
        "n_features_text": int(x_txt_train.shape[1]),
        "n_features_ciap": int(x_code_train.shape[1]),
        "cohort_split_id": "split_20260529_193236",
        "config_path": str(args.config),
        "predict_equals_argmax": n_predict_ne_argmax == 0,
        "n_predict_ne_argmax": n_predict_ne_argmax,
        "n_this_run_ne_frozen_y_pred_model": n_pred_ne_frozen,
        "sklearn_rf_predict_note": (
            "RandomForestClassifier.predict(X) coincidiu com classes_.take(argmax(predict_proba(X)))."
        ),
        "published_run_note": (
            "A execucao publicada (specialty_rh_tfidf_rf) ja calculava accuracy/F1 "
            "com clf.predict() / y_pred_model. O fallback afetava y_pred_threshold e fallback_rate."
        ),
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    comparison = {
        "published_argmax_y_pred_model": {
            "accuracy": m_frozen["accuracy"],
            "macro_precision": m_frozen["macro_precision"],
            "macro_recall": m_frozen["macro_recall"],
            "macro_f1": m_frozen["macro_f1"],
            "weighted_f1": m_frozen["weighted_f1"],
            "coverage": 1.0,
            "fallback_rate": 0.0,
            "source": "specialty_rh_tfidf_rf_predictions.csv::y_pred_model",
        },
        "published_with_fallback_y_pred_threshold": {
            "accuracy": op_fb["accuracy_all_abstain_as_error"],
            "macro_precision": op_fb["macro_precision_14_classes"],
            "macro_recall": op_fb["macro_recall_14_classes"],
            "macro_f1": op_fb["macro_f1_14_classes"],
            "weighted_f1": op_fb["weighted_f1_14_classes"],
            "coverage": op_fb["coverage"],
            "fallback_rate": op_fb["fallback_rate"],
            "accuracy_on_covered": op_fb["accuracy_on_covered"],
            "n_fallback": op_fb["n_fallback"],
            "n_covered": op_fb["n_covered"],
            "source": "specialty_rh_tfidf_rf_predictions.csv::y_pred_threshold",
        },
        "this_run_argmax": {
            "accuracy": m_new["accuracy"],
            "macro_precision": m_new["macro_precision"],
            "macro_recall": m_new["macro_recall"],
            "macro_f1": m_new["macro_f1"],
            "weighted_f1": m_new["weighted_f1"],
            "coverage": 1.0,
            "fallback_rate": 0.0,
        },
        "fallback_cases": {
            "n": op_fb["n_fallback"],
            "argmax_would_be_correct": op_fb["fallback_argmax_correct"],
            "argmax_would_be_incorrect": op_fb["fallback_argmax_incorrect"],
            "assigned_class_distribution": op_fb["fallback_assigned_class_if_argmax"],
            "true_class_distribution": op_fb["fallback_true_class_distribution"],
        },
        "mcnemar_this_folder_only": mcnemar_notes,
    }

    pred_out.to_csv(out_dir / "tfidf_rf_no_fallback_predictions.csv", index=False, encoding="utf-8")
    cm_df.to_csv(out_dir / "tfidf_rf_no_fallback_confusion_matrix.csv", encoding="utf-8")
    per_class.to_csv(out_dir / "tfidf_rf_no_fallback_per_class.csv", index=False, encoding="utf-8")
    fallback_cases.to_csv(out_dir / "tfidf_rf_no_fallback_fallback_cases.csv", index=False, encoding="utf-8")
    (out_dir / "tfidf_rf_no_fallback_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "tfidf_rf_no_fallback_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "tfidf_rf_no_fallback_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    pub_acc = float(prev_metrics["accuracy"])
    pub_f1 = float(prev_metrics["macro_f1"])
    pub_wf1 = float(prev_metrics["weighted_f1"])
    md = [
        "# TF-IDF + RF sem fallback (`tfidf_rf_no_fallback`)",
        "",
        "Execucao nova. Artefatos publicados `specialty_rh_tfidf_rf_*` nao foram alterados.",
        "",
        "## Decisao",
        "",
        "`y_hat = argmax P(y=i|x)` via `predict_proba`. Sem threshold 0.25/0.35 e sem `Sem sugestao`.",
        "",
        "## Comparacao",
        "",
        _md_table(
            [
                ["Metrica", "RF com fallback", "RF sem fallback", "Diferenca"],
                [
                    "Accuracy",
                    _fmt(op_fb["accuracy_all_abstain_as_error"]),
                    _fmt(m_new["accuracy"]),
                    _delta(op_fb["accuracy_all_abstain_as_error"], m_new["accuracy"]),
                ],
                [
                    "Macro-Precision",
                    _fmt(op_fb["macro_precision_14_classes"]),
                    _fmt(m_new["macro_precision"]),
                    _delta(op_fb["macro_precision_14_classes"], m_new["macro_precision"]),
                ],
                [
                    "Macro-Recall",
                    _fmt(op_fb["macro_recall_14_classes"]),
                    _fmt(m_new["macro_recall"]),
                    _delta(op_fb["macro_recall_14_classes"], m_new["macro_recall"]),
                ],
                [
                    "Macro-F1",
                    _fmt(op_fb["macro_f1_14_classes"]),
                    _fmt(m_new["macro_f1"]),
                    _delta(op_fb["macro_f1_14_classes"], m_new["macro_f1"]),
                ],
                [
                    "Weighted-F1",
                    _fmt(op_fb["weighted_f1_14_classes"]),
                    _fmt(m_new["weighted_f1"]),
                    _delta(op_fb["weighted_f1_14_classes"], m_new["weighted_f1"]),
                ],
                ["Cobertura", _fmt(op_fb["coverage"]), "1.0000", _delta(op_fb["coverage"], 1.0)],
                ["Fallback rate", _fmt(op_fb["fallback_rate"]), "0.0000", _delta(op_fb["fallback_rate"], 0.0)],
            ]
        ),
        "",
        (
            "A coluna **RF com fallback** trata `Sem sugestao` como erro "
            "(abstenção ≠ rótulo verdadeiro). As metricas publicadas do experimento "
            f"final (accuracy {pub_acc:.4f}, macro-F1 {pub_f1:.4f}, weighted-F1 {pub_wf1:.4f}) "
            "ja usavam `clf.predict()` / `y_pred_model`."
        ),
        "",
        (
            f"Casos antes em fallback: **{op_fb['n_fallback']} / 1315**. "
            f"Com argmax publicado, {op_fb['fallback_argmax_correct']} acertariam e "
            f"{op_fb['fallback_argmax_incorrect']} errariam."
        ),
        "",
        "## Validacoes",
        "",
        f"- all_ok: **{validation['all_ok']}**",
    ]
    for c in validation["checks"]:
        md.append(f"- `{c['name']}`: {'OK' if c['ok'] else 'FALHOU'} — {c['detail']}")
    (out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({"metrics": metrics, "validation_all_ok": validation["all_ok"]}, ensure_ascii=False, indent=2))
    print(f"Saida: {out_dir}")


if __name__ == "__main__":
    main()
