"""
Executa experimento baseline (server-side) com fallback "Sem sugestao".

Permite:
- baseline com CIAP only
- baseline com texto (TF-IDF) + CIAP
- sweep de thresholds para calibrar trade-off de cobertura x fallback
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse import issparse
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer, text as sk_text
from sklearn.metrics import classification_report, cohen_kappa_score, recall_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.inference import suggest_labels_with_threshold
from teleconsultations.leakage_guard import inspect_leakage, save_report
from teleconsultations.operational_explain import build_operational_explanation_probs


def _multiclass_brier_score(y_true_enc: np.ndarray, proba_full: np.ndarray, n_classes: int) -> float:
    y_true_oh = np.eye(n_classes, dtype=float)[y_true_enc]
    return float(np.mean(np.sum((proba_full - y_true_oh) ** 2, axis=1)))


def _compute_critical_recall(
    y_true: np.ndarray,
    pred: np.ndarray,
    class_names: list[str],
    critical_classes: list[str],
) -> tuple[float | None, list[str]]:
    if not critical_classes:
        return None, []
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    available = [c for c in critical_classes if c in class_to_idx]
    if not available:
        return None, []
    labels_idx = [class_to_idx[c] for c in available]
    rec = recall_score(y_true, pred, labels=labels_idx, average="macro", zero_division=0)
    return float(rec), available


def _measure_inference_latency_ms(
    model: RandomForestClassifier,
    x_test: np.ndarray | object,
    *,
    max_samples: int = 200,
) -> tuple[float, float]:
    n = x_test.shape[0]
    if n == 0:
        return 0.0, 0.0
    sample_n = min(n, max_samples)
    idxs = np.linspace(0, n - 1, sample_n, dtype=int)
    latencies: list[float] = []
    for i in idxs:
        x_row = x_test[i]
        if issparse(x_test):
            x_row = x_row.tocsr()
        else:
            x_row = np.asarray(x_row).reshape(1, -1)
        t0 = time.perf_counter()
        model.predict_proba(x_row)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)
    arr = np.asarray(latencies, dtype=float)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def _active_ciap_codes(code_dict: dict | object, *, max_items: int) -> list[str]:
    if not isinstance(code_dict, dict):
        return []
    active = [str(k) for k, v in code_dict.items() if float(v) > 0]
    active.sort()
    return active[:max_items]


def _compute_split_indices(
    df: pd.DataFrame,
    y_enc: np.ndarray,
    *,
    validation_mode: str,
    test_size: float,
    time_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    if validation_mode == "random_holdout":
        idx_train, idx_test, _, _ = train_test_split(
            np.arange(len(df)),
            y_enc,
            test_size=test_size,
            random_state=42,
            stratify=y_enc,
        )
        return idx_train, idx_test
    if validation_mode != "temporal_holdout":
        raise ValueError(f"validation_mode invalido: {validation_mode}")

    if time_col not in df.columns:
        raise ValueError(f"Coluna temporal nao encontrada: {time_col}")

    ts = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    valid_mask = ts.notna().values
    if valid_mask.sum() < 2:
        raise ValueError(f"Poucos registros validos em {time_col} para split temporal.")

    valid_idx = np.where(valid_mask)[0]
    ordered = valid_idx[np.argsort(ts.iloc[valid_idx].values)]
    n_test = max(1, int(round(len(ordered) * test_size)))
    n_test = min(n_test, len(ordered) - 1)
    idx_train = ordered[:-n_test]
    idx_test = ordered[-n_test:]
    if len(idx_train) == 0 or len(idx_test) == 0:
        raise ValueError("Split temporal invalido; ajuste test_size.")
    return idx_train, idx_test


def run_experiment(
    *,
    input_path: str | Path | None = None,
    min_label_count: int,
    threshold: float,
    low_confidence_threshold: float,
    top_k: int,
    use_text: bool,
    max_text_features: int,
    explain: bool,
    top_features: int,
    max_explain_rows: int | None,
    validation_mode: str,
    test_size: float,
    time_col: str,
    critical_classes: list[str] | None = None,
    operational_explain: bool = False,
    operational_max_codes: int = 8,
    critical_ambiguity_margin: float = 0.12,
    critical_strong_confidence: float = 0.55,
    leakage_report_output: Path | None = None,
    strict_leakage_check: bool = False,
) -> tuple[dict, pd.DataFrame, pd.DataFrame | None]:
    df = build_classification_table(
        load_internal(path=input_path),
        target_mode="single",
        status="completed",
        min_label_count=min_label_count,
        with_code_dict=True,
        include_cid10=False,
    )
    y = df["specialty_label"]

    x_code_df = pd.DataFrame.from_records(df["code_dict"].tolist()).fillna(0).astype("int8")
    if x_code_df.shape[1] == 0:
        raise RuntimeError("Nenhuma feature CIAP foi extraida; verifique o preprocessing.")
    x_code = x_code_df.values
    ciap_feature_names = x_code_df.columns.astype(str).tolist()
    feature_cols_for_guard = ["primary_text"] + ciap_feature_names
    leakage_report = inspect_leakage(
        df,
        used_feature_columns=feature_cols_for_guard,
        time_col=time_col,
    )
    if leakage_report_output:
        save_report(leakage_report, leakage_report_output)
    if strict_leakage_check and not leakage_report.ok:
        raise RuntimeError("Leakage guard bloqueou o experimento (strict mode).")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    idx_train, idx_test = _compute_split_indices(
        df,
        y_enc,
        validation_mode=validation_mode,
        test_size=test_size,
        time_col=time_col,
    )
    y_train = y_enc[idx_train]
    y_test = y_enc[idx_test]

    x_code_train = x_code[idx_train]
    x_code_test = x_code[idx_test]

    if use_text:
        vec = sk_text.TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_text_features,
            min_df=2,
            sublinear_tf=True,
        )
        x_txt_train = vec.fit_transform(df.iloc[idx_train]["primary_text"])
        x_txt_test = vec.transform(df.iloc[idx_test]["primary_text"])
        x_train = hstack([x_txt_train, x_code_train], format="csr")
        x_test = hstack([x_txt_test, x_code_test], format="csr")
        n_text_features = int(x_txt_train.shape[1])
        feature_names = vec.get_feature_names_out().tolist() + ciap_feature_names
    else:
        x_train = x_code_train
        x_test = x_code_test
        n_text_features = 0
        feature_names = ciap_feature_names

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(x_train, y_train)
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
    avg_suggestions_count = float(
        np.mean([len(s) if s != ["Sem sugestao"] else 0 for s in suggestions])
    )
    operational_explanations: list[dict] = []
    operational_elapsed_ms = 0.0
    if operational_explain:
        t0_ops = time.perf_counter()
        critical_set = set(critical_classes or [])
        test_code_dicts = df.iloc[idx_test]["code_dict"].tolist()
        for row_proba, row_suggestions, row_code_dict in zip(proba, suggestions, test_code_dicts):
            operational_explanations.append(
                build_operational_explanation_probs(
                    probs=np.asarray(row_proba, dtype=float),
                    labels=model_label_names,
                    suggestions=row_suggestions,
                    threshold=threshold,
                    low_confidence_threshold=low_confidence_threshold,
                    ciap_codes=_active_ciap_codes(row_code_dict, max_items=operational_max_codes),
                    critical_classes=list(critical_set),
                    critical_ambiguity_margin=critical_ambiguity_margin,
                    critical_strong_confidence=critical_strong_confidence,
                )
            )
        operational_elapsed_ms = (time.perf_counter() - t0_ops) * 1000.0
    blocked_for_review_count = (
        sum(1 for x in operational_explanations if bool(x.get("block_for_human_review")))
        if operational_explain
        else 0
    )

    report = classification_report(
        y_test,
        pred,
        labels=np.arange(len(le.classes_)),
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )
    kappa = cohen_kappa_score(y_test, pred)
    top3_acc = top_k_accuracy_score(y_test, proba_full, k=3, labels=np.arange(len(le.classes_)))
    brier = _multiclass_brier_score(y_test, proba_full, len(le.classes_))
    critical_recall, critical_available = _compute_critical_recall(
        y_test,
        pred,
        le.classes_.tolist(),
        critical_classes or [],
    )
    latency_p50_ms, latency_p95_ms = _measure_inference_latency_ms(clf, x_test)
    metrics = {
        "n_samples": int(len(df)),
        "n_classes": int(y.nunique()),
        "n_features_ciap": int(x_code_df.shape[1]),
        "n_features_text": n_text_features,
        "feature_mode": "text+ciap" if use_text else "ciap-only",
        "threshold": threshold,
        "low_confidence_threshold": low_confidence_threshold,
        "top_k": top_k,
        "accuracy": float(report["accuracy"]),
        "top3_accuracy": float(top3_acc),
        "cohen_kappa": float(kappa),
        "brier_score": float(brier),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "critical_recall_macro": critical_recall,
        "critical_classes_evaluated": critical_available,
        "fallback_count": int(fallback_count),
        "fallback_rate": float(fallback_count / len(suggestions)),
        "avg_suggestions_count": avg_suggestions_count,
        "latency_p50_ms": float(latency_p50_ms),
        "latency_p95_ms": float(latency_p95_ms),
        "validation_mode": validation_mode,
        "test_size": float(test_size),
        "time_col": time_col if validation_mode == "temporal_holdout" else None,
        "operational_explainability_enabled": bool(operational_explain),
        "operational_explainability_method": "operational_light_v2" if operational_explain else None,
        "critical_policy_ambiguity_margin": float(critical_ambiguity_margin) if operational_explain else None,
        "critical_policy_strong_confidence": float(critical_strong_confidence) if operational_explain else None,
        "operational_explainability_total_ms": float(operational_elapsed_ms) if operational_explain else 0.0,
        "operational_explainability_per_case_ms": (
            float(operational_elapsed_ms / len(suggestions)) if operational_explain and len(suggestions) > 0 else 0.0
        ),
        "operational_explainability_overhead_vs_p50_inference_pct": (
            float((operational_elapsed_ms / len(suggestions)) / latency_p50_ms * 100.0)
            if operational_explain and len(suggestions) > 0 and latency_p50_ms > 0
            else 0.0
        ),
        "critical_blocked_for_human_review_count": int(blocked_for_review_count),
        "critical_blocked_for_human_review_rate": (
            float(blocked_for_review_count / len(suggestions))
            if operational_explain and len(suggestions) > 0
            else 0.0
        ),
    }

    top1_from_threshold = []
    for s, row_proba in zip(suggestions, proba):
        if s == ["Sem sugestao"]:
            top1_from_threshold.append("Sem sugestao")
        else:
            top1_from_threshold.append(s[0])

    eval_df = pd.DataFrame(
        {
            "y_true": le.inverse_transform(y_test),
            "y_pred_top1_model": le.inverse_transform(pred),
            "y_pred_top1_threshold": top1_from_threshold,
            "suggestions": [json.dumps(s, ensure_ascii=False) for s in suggestions],
            "n_suggestions": [0 if s == ["Sem sugestao"] else len(s) for s in suggestions],
            "fallback": [int(s == ["Sem sugestao"]) for s in suggestions],
            "operational_explanation_json": (
                [json.dumps(x, ensure_ascii=False) for x in operational_explanations]
                if operational_explain
                else [None] * len(suggestions)
            ),
            "block_for_human_review": (
                [int(bool(x.get("block_for_human_review"))) for x in operational_explanations]
                if operational_explain
                else [0] * len(suggestions)
            ),
            "block_reasons_json": (
                [json.dumps(x.get("block_reasons", []), ensure_ascii=False) for x in operational_explanations]
                if operational_explain
                else [None] * len(suggestions)
            ),
        }
    )
    explain_df = None
    if explain:
        explain_df = _build_explanations_df(
            model=clf,
            x_test=x_test,
            y_pred_enc=pred,
            y_true_enc=y_test,
            proba=proba,
            labels=le.classes_.tolist(),
            suggestions=suggestions,
            feature_names=feature_names,
            top_features=top_features,
            max_rows=max_explain_rows,
        )
    return metrics, eval_df, explain_df


def _extract_shap_for_predicted_class(
    shap_values: list[np.ndarray] | np.ndarray,
    pred_class_idx: int,
) -> np.ndarray:
    # SHAP pode retornar diferentes formatos para classificacao multiclasses.
    if isinstance(shap_values, list):
        return np.asarray(shap_values[pred_class_idx][0], dtype=float)
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        # Formato comum: (n_samples, n_features, n_classes)
        return arr[0, :, pred_class_idx]
    if arr.ndim == 2:
        return arr[0]
    raise ValueError(f"Formato de SHAP nao suportado: shape={arr.shape}")


def _build_explanations_df(
    *,
    model: RandomForestClassifier,
    x_test: np.ndarray | object,
    y_pred_enc: np.ndarray,
    y_true_enc: np.ndarray,
    proba: np.ndarray,
    labels: list[str],
    suggestions: list[list[str]],
    feature_names: list[str],
    top_features: int,
    max_rows: int | None,
) -> pd.DataFrame:
    tree_explainer = shap.TreeExplainer(model)
    rows: list[dict] = []
    n_rows = len(y_pred_enc) if max_rows is None else min(len(y_pred_enc), max_rows)
    for i in range(n_rows):
        x_row = x_test[i]
        if issparse(x_test):
            x_dense = x_row.toarray()
        else:
            x_dense = np.asarray(x_row).reshape(1, -1)

        pred_idx = int(y_pred_enc[i])
        pred_label = labels[pred_idx]
        true_label = labels[int(y_true_enc[i])]
        shap_values = tree_explainer.shap_values(x_dense, check_additivity=False)
        x_vals = x_dense[0]
        active_mask = np.abs(x_vals) > 0

        selected = suggestions[i]
        if selected == ["Sem sugestao"]:
            rows.append(
                {
                    "row_idx": i,
                    "y_true": true_label,
                    "y_pred_top1_model": pred_label,
                    "suggestion_rank": 0,
                    "suggested_label": "Sem sugestao",
                    "suggested_prob": 0.0,
                    "top_positive_features_json": "[]",
                    "top_negative_features_json": "[]",
                    "explanation_text_template": (
                        "Sem sugestao: nenhuma classe ultrapassou os limiares de confianca."
                    ),
                }
            )
            continue

        for rank, label_name in enumerate(selected, start=1):
            class_idx = labels.index(label_name)
            label_prob = float(proba[i, class_idx])
            shap_for_label = _extract_shap_for_predicted_class(shap_values, class_idx)
            denom = float(np.sum(np.abs(shap_for_label[active_mask]))) or 1.0

            pos_idx = np.argsort(shap_for_label)[::-1]
            pos_idx = [
                j
                for j in pos_idx
                if float(shap_for_label[j]) > 0 and abs(float(x_vals[j])) > 0
            ][:top_features]
            neg_idx = np.argsort(shap_for_label)
            neg_idx = [
                j
                for j in neg_idx
                if float(shap_for_label[j]) < 0 and abs(float(x_vals[j])) > 0
            ][:top_features]

            def _mk_items(indices: list[int]) -> list[dict]:
                out = []
                for j in indices:
                    sv = float(shap_for_label[j])
                    out.append(
                        {
                            "feature": feature_names[j],
                            "value": float(x_vals[j]),
                            "shap": sv,
                            "impact_pct": float(abs(sv) / denom),
                        }
                    )
                return out

            pos_items = _mk_items(pos_idx)
            neg_items = _mk_items(neg_idx)

            if not pos_items:
                pos_items = [{"feature": "none_active_positive_feature", "value": 0.0, "shap": 0.0, "impact_pct": 0.0}]
            if not neg_items:
                neg_items = [{"feature": "none_active_negative_feature", "value": 0.0, "shap": 0.0, "impact_pct": 0.0}]

            pos_txt = "; ".join(
                f"{it['feature']} (valor={it['value']:.4f}, relevancia={it['impact_pct']*100:.1f}%)"
                for it in pos_items
            )
            neg_txt = "; ".join(
                f"{it['feature']} (valor={it['value']:.4f}, relevancia={it['impact_pct']*100:.1f}%)"
                for it in neg_items
            )
            explanation_text = (
                f"Opcao {rank}: '{label_name}' (prob={label_prob:.3f}). "
                f"Impactos positivos: {pos_txt}. "
                f"Impactos negativos: {neg_txt}."
            )

            rows.append(
                {
                    "row_idx": i,
                    "y_true": true_label,
                    "y_pred_top1_model": pred_label,
                    "suggestion_rank": rank,
                    "suggested_label": label_name,
                    "suggested_prob": label_prob,
                    "top_positive_features_json": json.dumps(pos_items, ensure_ascii=False),
                    "top_negative_features_json": json.dumps(neg_items, ensure_ascii=False),
                    "explanation_text_template": explanation_text,
                }
            )
    return pd.DataFrame(rows)


def run_cross_validation(
    *,
    input_path: str | Path | None = None,
    min_label_count: int,
    threshold: float,
    low_confidence_threshold: float,
    top_k: int,
    use_text: bool,
    max_text_features: int,
    cv_folds: int,
    validation_mode: str = "stratified_kfold",
    time_col: str = "registration_datetime",
    critical_classes: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    df = build_classification_table(
        load_internal(path=input_path),
        target_mode="single",
        status="completed",
        min_label_count=min_label_count,
        with_code_dict=True,
        include_cid10=False,
    )
    y = df["specialty_label"]
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    x_code_df = pd.DataFrame.from_records(df["code_dict"].tolist()).fillna(0).astype("int8")
    if x_code_df.shape[1] == 0:
        raise RuntimeError("Nenhuma feature CIAP foi extraida; verifique o preprocessing.")
    x_code = x_code_df.values

    if validation_mode == "stratified_kfold":
        split_iter = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42,
        ).split(np.arange(len(df)), y_enc)
    elif validation_mode == "walk_forward":
        if time_col not in df.columns:
            raise ValueError(f"Coluna temporal nao encontrada: {time_col}")
        ts = pd.to_datetime(df[time_col], errors="coerce", utc=True)
        valid_mask = ts.notna().values
        valid_idx = np.where(valid_mask)[0]
        ordered = valid_idx[np.argsort(ts.iloc[valid_idx].values)]
        folds = np.array_split(ordered, cv_folds + 1)
        split_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(1, len(folds)):
            train_idx = np.concatenate(folds[:i]) if i > 0 else np.array([], dtype=int)
            test_idx = folds[i]
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            split_pairs.append((train_idx, test_idx))
        if not split_pairs:
            raise ValueError("Nao foi possivel criar folds walk_forward validos.")
        split_iter = split_pairs
    else:
        raise ValueError(f"validation_mode invalido para CV: {validation_mode}")

    fold_rows: list[dict] = []
    for fold_id, (idx_train, idx_test) in enumerate(split_iter, start=1):
        if use_text:
            x_parts_train = []
            x_parts_test = []
            vec = sk_text.TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=max_text_features,
                min_df=2,
                sublinear_tf=True,
            )
            x_txt_train = vec.fit_transform(df.iloc[idx_train]["primary_text"])
            x_txt_test = vec.transform(df.iloc[idx_test]["primary_text"])
            x_parts_train.append(x_txt_train)
            x_parts_test.append(x_txt_test)
            x_parts_train.append(csr_matrix(x_code[idx_train]))
            x_parts_test.append(csr_matrix(x_code[idx_test]))
            x_train = hstack(x_parts_train, format="csr")
            x_test = hstack(x_parts_test, format="csr")
        else:
            x_train = x_code[idx_train]
            x_test = x_code[idx_test]
        y_train = y_enc[idx_train]
        y_test = y_enc[idx_test]

        clf = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        clf.fit(x_train, y_train)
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
        avg_suggestions_count = float(
            np.mean([len(s) if s != ["Sem sugestao"] else 0 for s in suggestions])
        )

        report = classification_report(
            y_test,
            pred,
            labels=np.arange(len(le.classes_)),
            target_names=le.classes_,
            output_dict=True,
            zero_division=0,
        )
        critical_recall, critical_available = _compute_critical_recall(
            y_test,
            pred,
            le.classes_.tolist(),
            critical_classes or [],
        )
        fold_rows.append(
            {
                "fold": fold_id,
                "n_test": int(len(y_test)),
                "accuracy": float(report["accuracy"]),
                "top3_accuracy": float(
                    top_k_accuracy_score(y_test, proba_full, k=3, labels=np.arange(len(le.classes_)))
                ),
                "cohen_kappa": float(cohen_kappa_score(y_test, pred)),
                "macro_f1": float(report["macro avg"]["f1-score"]),
                "weighted_f1": float(report["weighted avg"]["f1-score"]),
                "critical_recall_macro": critical_recall,
                "critical_classes_evaluated": json.dumps(critical_available, ensure_ascii=False),
                "fallback_count": int(fallback_count),
                "fallback_rate": float(fallback_count / len(y_test)),
                "avg_suggestions_count": avg_suggestions_count,
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    summary = {
        "cv_folds": int(cv_folds),
        "validation_mode": validation_mode,
        "time_col": time_col if validation_mode == "walk_forward" else None,
        "accuracy_mean": float(fold_df["accuracy"].mean()),
        "accuracy_std": float(fold_df["accuracy"].std(ddof=0)),
        "top3_accuracy_mean": float(fold_df["top3_accuracy"].mean()),
        "top3_accuracy_std": float(fold_df["top3_accuracy"].std(ddof=0)),
        "cohen_kappa_mean": float(fold_df["cohen_kappa"].mean()),
        "cohen_kappa_std": float(fold_df["cohen_kappa"].std(ddof=0)),
        "macro_f1_mean": float(fold_df["macro_f1"].mean()),
        "macro_f1_std": float(fold_df["macro_f1"].std(ddof=0)),
        "weighted_f1_mean": float(fold_df["weighted_f1"].mean()),
        "weighted_f1_std": float(fold_df["weighted_f1"].std(ddof=0)),
        "critical_recall_macro_mean": (
            float(fold_df["critical_recall_macro"].dropna().mean())
            if "critical_recall_macro" in fold_df.columns and fold_df["critical_recall_macro"].notna().any()
            else None
        ),
        "fallback_rate_mean": float(fold_df["fallback_rate"].mean()),
        "fallback_rate_std": float(fold_df["fallback_rate"].std(ddof=0)),
        "avg_suggestions_count_mean": float(fold_df["avg_suggestions_count"].mean()),
        "avg_suggestions_count_std": float(fold_df["avg_suggestions_count"].std(ddof=0)),
    }
    return fold_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="CSV/Parquet de entrada (se omitido usa teleconsultations/internal padrão).",
    )
    parser.add_argument("--min-label-count", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.25)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--use-text",
        action="store_true",
        help="Inclui TF-IDF de primary_text nas features.",
    )
    parser.add_argument("--max-text-features", type=int, default=20000)
    parser.add_argument(
        "--validation-mode",
        type=str,
        default="temporal_holdout",
        choices=["temporal_holdout", "random_holdout", "stratified_kfold", "walk_forward"],
        help=(
            "Modo de validacao: holdout temporal (padrao), holdout aleatorio, "
            "k-fold estratificado ou walk-forward temporal."
        ),
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fracao usada no conjunto de teste para holdout.",
    )
    parser.add_argument(
        "--time-col",
        type=str,
        default="registration_datetime",
        help="Coluna temporal para validacao temporal.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="Se >1, executa validacao cruzada estratificada com esse numero de folds.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Gera explicacoes locais por amostra usando SHAP + template deterministico.",
    )
    parser.add_argument(
        "--operational-explain",
        action="store_true",
        help="Gera explicacao operacional leve (JSON curto) sem SHAP para baixo overhead.",
    )
    parser.add_argument(
        "--operational-max-codes",
        type=int,
        default=8,
        help="Limite de codigos CIAP ativos listados na explicacao operacional leve.",
    )
    parser.add_argument(
        "--critical-ambiguity-margin",
        type=float,
        default=0.12,
        help=(
            "Margem maxima top1-top2 (e top2-top3 para 3o lugar critico) para bloquear revisao humana "
            "quando uma classe critica aparece em perto do topo."
        ),
    )
    parser.add_argument(
        "--critical-strong-confidence",
        type=float,
        default=0.55,
        help="Para top1 critico: probabilidade minima para nao exigir revisao por falta de confianca forte.",
    )
    parser.add_argument(
        "--top-features",
        type=int,
        default=5,
        help="Numero de features principais por explicacao local.",
    )
    parser.add_argument(
        "--max-explain-rows",
        type=int,
        default=40,
        help="Limite de amostras explicadas por SHAP (controle de custo computacional).",
    )
    parser.add_argument(
        "--threshold-grid",
        type=str,
        default="",
        help='Lista CSV de thresholds (ex: "0.15,0.2,0.25,0.3,0.35").',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("teleconsultations/processed/experiments"),
    )
    parser.add_argument(
        "--critical-classes",
        type=str,
        default="",
        help='Lista CSV de classes criticas para recall macro (ex: "Cardiologia,Neurologia").',
    )
    parser.add_argument(
        "--leakage-report-output",
        type=Path,
        default=Path("teleconsultations/processed/experiments/leakage_report_shadow_mode.json"),
        help="Arquivo JSON de relatório de leakage para o experimento.",
    )
    parser.add_argument(
        "--strict-leakage-check",
        action="store_true",
        help="Falha execução ao detectar risco de leakage.",
    )
    args = parser.parse_args()
    critical_classes = [x.strip() for x in args.critical_classes.split(",") if x.strip()]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.threshold_grid.strip():
        rows: list[dict] = []
        thresholds = [float(x.strip()) for x in args.threshold_grid.split(",") if x.strip()]
        for t in thresholds:
            metrics, _, _ = run_experiment(
                input_path=args.input,
                min_label_count=args.min_label_count,
                threshold=t,
                low_confidence_threshold=args.low_confidence_threshold,
                top_k=args.top_k,
                use_text=args.use_text,
                max_text_features=args.max_text_features,
                explain=False,
                top_features=args.top_features,
                max_explain_rows=None,
                validation_mode=(
                    args.validation_mode
                    if args.validation_mode in {"temporal_holdout", "random_holdout"}
                    else "temporal_holdout"
                ),
                test_size=args.test_size,
                time_col=args.time_col,
                critical_classes=critical_classes,
                operational_explain=False,
                operational_max_codes=args.operational_max_codes,
                critical_ambiguity_margin=args.critical_ambiguity_margin,
                critical_strong_confidence=args.critical_strong_confidence,
                leakage_report_output=args.leakage_report_output,
                strict_leakage_check=args.strict_leakage_check,
            )
            rows.append(metrics)
            print(f"[grid] t={t:.3f} macro_f1={metrics['macro_f1']:.4f} fallback={metrics['fallback_rate']:.3f}")
        grid_df = pd.DataFrame(rows).sort_values(
            by=["macro_f1", "fallback_rate"],
            ascending=[False, True],
        )
        grid_path = args.output_dir / "shadow_mode_threshold_grid.csv"
        grid_df.to_csv(grid_path, index=False, encoding="utf-8")
        print(f"Grid: {grid_path}")
        if not grid_df.empty:
            best = grid_df.iloc[0].to_dict()
            print("Melhor configuracao:")
            print(json.dumps(best, ensure_ascii=False, indent=2))
        return

    metrics, eval_df, explain_df = run_experiment(
        input_path=args.input,
        min_label_count=args.min_label_count,
        threshold=args.threshold,
        low_confidence_threshold=args.low_confidence_threshold,
        top_k=args.top_k,
        use_text=args.use_text,
        max_text_features=args.max_text_features,
        explain=args.explain,
        top_features=args.top_features,
        max_explain_rows=args.max_explain_rows if args.explain else None,
        validation_mode=(
            args.validation_mode
            if args.validation_mode in {"temporal_holdout", "random_holdout"}
            else "temporal_holdout"
        ),
        test_size=args.test_size,
        time_col=args.time_col,
        critical_classes=critical_classes,
        operational_explain=args.operational_explain,
        operational_max_codes=args.operational_max_codes,
        critical_ambiguity_margin=args.critical_ambiguity_margin,
        critical_strong_confidence=args.critical_strong_confidence,
        leakage_report_output=args.leakage_report_output,
        strict_leakage_check=args.strict_leakage_check,
    )
    metrics["explainability_enabled"] = bool(args.explain)
    metrics["explainability_method"] = "shap_template_v1" if args.explain else None
    metrics["explainability_top_features"] = int(args.top_features) if args.explain else None
    metrics["explainability_rows"] = int(args.max_explain_rows) if args.explain else None
    metrics["validation_mode"] = (
        args.validation_mode
        if args.validation_mode in {"temporal_holdout", "random_holdout"}
        else "temporal_holdout"
    )
    metrics_path = args.output_dir / "shadow_mode_metrics.json"
    eval_path = args.output_dir / "shadow_mode_predictions.csv"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    eval_df.to_csv(eval_path, index=False, encoding="utf-8")
    if explain_df is not None:
        explain_path = args.output_dir / "shadow_mode_explanations.csv"
        explain_df.to_csv(explain_path, index=False, encoding="utf-8")
        print(f"Explicacoes: {explain_path}")

    if args.cv_folds and args.cv_folds > 1:
        cv_mode = (
            args.validation_mode
            if args.validation_mode in {"stratified_kfold", "walk_forward"}
            else "walk_forward"
        )
        fold_df, cv_summary = run_cross_validation(
            input_path=args.input,
            min_label_count=args.min_label_count,
            threshold=args.threshold,
            low_confidence_threshold=args.low_confidence_threshold,
            top_k=args.top_k,
            use_text=args.use_text,
            max_text_features=args.max_text_features,
            cv_folds=args.cv_folds,
            validation_mode=cv_mode,
            time_col=args.time_col,
            critical_classes=critical_classes,
        )
        cv_folds_path = args.output_dir / "shadow_mode_cv_folds.csv"
        cv_summary_path = args.output_dir / "shadow_mode_cv_summary.json"
        fold_df.to_csv(cv_folds_path, index=False, encoding="utf-8")
        with open(cv_summary_path, "w", encoding="utf-8") as f:
            json.dump(cv_summary, f, ensure_ascii=False, indent=2)
        print(f"CV folds: {cv_folds_path}")
        print(f"CV resumo: {cv_summary_path}")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Predicoes: {eval_path}")


if __name__ == "__main__":
    main()

