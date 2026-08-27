"""
TF-IDF + Random Forest — random holdout fixo (mesma coorte dos experimentos SLM).

Treina no cohort_train.csv e avalia no cohort_test.csv (1315 casos, 14 classes).
O baseline retido usa somente TF-IDF de `primary_text`
(`configs/lora/specialty_random_holdout/tfidf_rf_text_only.json` /
`scripts/consolidate_tfidf_rf_final_baseline.py`).

Este runner ainda aceita flags de features do JSON de holdout para reproduzir
execucoes historicas; nao redefine o baseline retido.

Uso:
  python scripts/run_specialty_tfidf_rf_holdout.py --config configs/lora/specialty_random_holdout/tfidf_rf_text_only.json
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
from sklearn.metrics import classification_report, cohen_kappa_score, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import _extract_code_dict  # noqa: E402
from teleconsultations.inference import suggest_labels_with_threshold  # noqa: E402
from scripts.evaluation_utils import (  # noqa: E402
    compute_critical_recall,
    measure_inference_latency_ms,
    multiclass_brier_score,
)

DEFAULT_CONFIG = REPO / "configs/lora/specialty_random_holdout/qwen2.5_3b.json"
DEFAULT_OUT = REPO / "teleconsultations/processed/experiments/specialty_rf_random_holdout"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else REPO / p


def _demographics_enabled(cfg: dict) -> bool:
    return bool(cfg.get("dataset", {}).get("demographics_enabled", False))


def _demog_matrix(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[csr_matrix, csr_matrix, int]:
    sex_cols = ["sex_desconhecido", "sex_feminino", "sex_masculino", "sex_outro"]

    def _block(df: pd.DataFrame) -> pd.DataFrame:
        age = pd.to_numeric(df.get("patient_age"), errors="coerce").fillna(-1.0)
        sex = df.get("patient_sex", pd.Series(["desconhecido"] * len(df))).fillna("desconhecido").astype(str)
        sex_dum = pd.get_dummies(sex, prefix="sex")
        for col in sex_cols:
            if col not in sex_dum.columns:
                sex_dum[col] = 0
        sex_dum = sex_dum.reindex(columns=sex_cols, fill_value=0)
        return pd.concat([age.rename("patient_age"), sex_dum], axis=1)

    train_x = _block(train_df).astype(float)
    test_x = _block(test_df).astype(float)
    return csr_matrix(train_x.values), csr_matrix(test_x.values), int(train_x.shape[1])


def _feature_flags(cfg: dict, *, cli_use_text: bool | None) -> tuple[bool, bool, bool]:
    ds = cfg.get("dataset", {})
    feats = cfg.get("features", {})
    use_text = bool(feats.get("use_text", ds.get("use_text", True)))
    use_ciap = bool(feats.get("use_ciap", ds.get("use_ciap", True)))
    use_demog = _demographics_enabled(cfg)
    if cli_use_text is False:
        use_text = False
    return use_text, use_ciap, use_demog


def _load_split(cfg: dict, *, use_ciap: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = cfg["dataset"]
    train_df = pd.read_csv(_resolve(ds["train_csv"]), encoding="utf-8")
    test_df = pd.read_csv(_resolve(ds["test_csv"]), encoding="utf-8")
    if use_ciap:
        for df in (train_df, test_df):
            df["code_dict"] = df["primary_text"].astype(str).map(
                lambda t: _extract_code_dict(t, include_cid10=False)
            )
    return train_df, test_df


def _code_matrix(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_code = pd.DataFrame.from_records(train_df["code_dict"].tolist()).fillna(0)
    test_code = pd.DataFrame.from_records(test_df["code_dict"].tolist()).fillna(0)
    cols = sorted(set(train_code.columns.astype(str)) | set(test_code.columns.astype(str)))
    train_code = train_code.reindex(columns=cols, fill_value=0).astype("int8")
    test_code = test_code.reindex(columns=cols, fill_value=0).astype("int8")
    if train_code.shape[1] == 0:
        raise RuntimeError("Nenhuma feature CIAP extraida; verifique primary_text.")
    return train_code.values, test_code.values, cols


def run_tfidf_rf_holdout(
    *,
    cfg: dict,
    threshold: float,
    low_confidence_threshold: float,
    top_k: int,
    max_text_features: int,
    use_text: bool,
    use_ciap: bool,
) -> tuple[dict, pd.DataFrame]:
    use_text, use_ciap, use_demog = use_text, use_ciap, _demographics_enabled(cfg)
    train_df, test_df = _load_split(cfg, use_ciap=use_ciap)
    ev_cfg = cfg.get("evaluation", {})
    critical_classes = list(ev_cfg.get("critical_classes", []))

    le = LabelEncoder()
    y_train = le.fit_transform(train_df["specialty_label"].astype(str))
    y_test = le.transform(test_df["specialty_label"].astype(str))

    x_code_train, x_code_test, ciap_names = (
        _code_matrix(train_df, test_df) if use_ciap else (np.zeros((len(train_df), 0)), np.zeros((len(test_df), 0)), [])
    )
    n_text_features = 0
    n_demog_features = 0
    use_demog = use_demog and "patient_age" in train_df.columns

    x_parts_train = []
    x_parts_test = []

    if use_text:
        vec = sk_text.TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_text_features,
            min_df=2,
            sublinear_tf=True,
        )
        x_txt_train = vec.fit_transform(train_df["primary_text"].astype(str))
        x_txt_test = vec.transform(test_df["primary_text"].astype(str))
        x_parts_train.append(x_txt_train)
        x_parts_test.append(x_txt_test)
        n_text_features = int(x_txt_train.shape[1])

    if use_ciap and x_code_train.shape[1] > 0:
        x_parts_train.append(csr_matrix(x_code_train))
        x_parts_test.append(csr_matrix(x_code_test))

    if use_demog:
        x_dem_train, x_dem_test, n_demog_features = _demog_matrix(train_df, test_df)
        x_parts_train.append(x_dem_train)
        x_parts_test.append(x_dem_test)

    if not x_parts_train:
        raise RuntimeError("Nenhuma feature habilitada (texto, CIAP ou demografia).")

    if len(x_parts_train) == 1:
        x_train = x_parts_train[0]
        x_test = x_parts_test[0]
    else:
        x_train = hstack(x_parts_train, format="csr")
        x_test = hstack(x_parts_test, format="csr")

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    t0 = time.perf_counter()
    clf.fit(x_train, y_train)
    train_elapsed_s = time.perf_counter() - t0

    pred = clf.predict(x_test)
    proba = clf.predict_proba(x_test)
    model_label_names = le.inverse_transform(clf.classes_).tolist()
    proba_full = np.zeros((proba.shape[0], len(le.classes_)), dtype=float)
    proba_full[:, clf.classes_] = proba

    suggestions = [
        suggest_labels_with_threshold(
            probs=row,
            labels=model_label_names,
            threshold=threshold,
            low_confidence_threshold=low_confidence_threshold,
            fallback_label="Sem sugestao",
            top_k=top_k,
        )
        for row in proba
    ]
    fallback_count = sum(1 for s in suggestions if s == ["Sem sugestao"])

    report = classification_report(
        y_test,
        pred,
        labels=np.arange(len(le.classes_)),
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )
    critical_recall, critical_available = compute_critical_recall(
        y_test,
        pred,
        le.classes_.tolist(),
        critical_classes,
    )
    latency_p50_ms, latency_p95_ms = measure_inference_latency_ms(clf, x_test)

    top1_from_threshold = []
    for s in suggestions:
        top1_from_threshold.append("Sem sugestao" if s == ["Sem sugestao"] else s[0])

    predictions_df = pd.DataFrame(
        {
            "case_id": test_df.get("case_id", test_df.get("teleconsultation_id", range(len(test_df)))),
            "y_true": le.inverse_transform(y_test),
            "y_pred_model": le.inverse_transform(pred),
            "y_pred_threshold": top1_from_threshold,
            "fallback": [int(s == ["Sem sugestao"]) for s in suggestions],
            "suggestions_json": [json.dumps(s, ensure_ascii=False) for s in suggestions],
        }
    )

    parts = []
    if use_text:
        parts.append("text")
    if use_ciap:
        parts.append("ciap")
    if use_demog:
        parts.append("demog")
    feature_mode = "+".join(parts) if parts else "none"

    exp_id = str(cfg.get("experiment_id", "specialty_rh_tfidf_rf"))

    metrics = {
        "n_eval": int(len(test_df)),
        "n_train": int(len(train_df)),
        "n_classes_eval": int(len(le.classes_)),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "top3_accuracy": float(
            top_k_accuracy_score(y_test, proba_full, k=3, labels=np.arange(len(le.classes_)))
        ),
        "cohen_kappa": float(cohen_kappa_score(y_test, pred)),
        "brier_score": float(multiclass_brier_score(y_test, proba_full, len(le.classes_))),
        "critical_recall_macro": critical_recall,
        "critical_classes_evaluated": critical_available,
        "fallback_rate": float(fallback_count / len(suggestions)),
        "fallback_count": int(fallback_count),
        "avg_suggestions_count": float(
            np.mean([0 if s == ["Sem sugestao"] else len(s) for s in suggestions])
        ),
        "latency_p50_ms": float(latency_p50_ms),
        "latency_p95_ms": float(latency_p95_ms),
        "train_elapsed_s": float(train_elapsed_s),
        "feature_mode": feature_mode,
        "n_features_ciap": int(x_code_train.shape[1]) if use_ciap else 0,
        "n_features_text": n_text_features,
        "n_features_demog": n_demog_features,
        "demographics_enabled": use_demog,
        "use_text": use_text,
        "use_ciap": use_ciap,
        "threshold": threshold,
        "low_confidence_threshold": low_confidence_threshold,
        "top_k": top_k,
        "experiment_id": exp_id,
        "pipeline": "tfidf_rf_holdout",
        "validation_mode": ev_cfg.get("validation_mode", "random_holdout"),
        "cohort_split_id": cfg.get("dataset", {}).get("cohort_split_id"),
        "prompt_version": None,
        "lora_enabled": False,
    }
    return metrics, predictions_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-text-features", type=int, default=20000)
    parser.add_argument("--ciap-only", action="store_true", help="Usa apenas CIAP (sem TF-IDF).")
    args = parser.parse_args()

    cfg = _load_json(args.config)
    use_text, use_ciap, _ = _feature_flags(cfg, cli_use_text=None if not args.ciap_only else False)
    if args.ciap_only:
        use_text = False
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc).isoformat()
    metrics, predictions_df = run_tfidf_rf_holdout(
        cfg=cfg,
        threshold=args.threshold,
        low_confidence_threshold=args.low_confidence_threshold,
        top_k=args.top_k,
        max_text_features=args.max_text_features,
        use_text=use_text,
        use_ciap=use_ciap,
    )
    metrics["config_path"] = str(args.config)
    metrics["started_at"] = started
    metrics["finished_at"] = datetime.now(timezone.utc).isoformat()

    exp_id = metrics["experiment_id"]
    metrics_path = out_dir / f"{exp_id}_metrics.json"
    pred_path = out_dir / f"{exp_id}_predictions.csv"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions_df.to_csv(pred_path, index=False, encoding="utf-8")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Metricas: {metrics_path}")
    print(f"Predicoes: {pred_path}")


if __name__ == "__main__":
    main()
