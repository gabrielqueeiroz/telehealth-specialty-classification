"""
Runner de cenarios modulares para qualificacao (A1/A3/A5/A6/A9).

Executa os cenarios em lote e gera um CSV comparativo em
`teleconsultations/processed/experiments/modular_scenarios_summary.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer, text as sk_text
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.inference import suggest_labels_with_threshold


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


@dataclass
class Scenario:
    id: str
    description: str
    use_text: bool
    use_ontology: bool
    use_context: bool
    use_fallback: bool


SCENARIOS = [
    Scenario("A1", "Texto puro monolitico", True, False, False, False),
    Scenario("A3", "Texto + ontologia (CIAP)", True, True, False, False),
    Scenario("A5", "Completo desacoplado (texto+ontologia+contexto)", True, True, True, False),
    Scenario("A6", "Completo + fallback confianca", True, True, True, True),
    Scenario("A9", "Completo sem ontologia (texto+contexto)", True, False, True, False),
]

CONTEXT_NUMERIC = [
    "request_year",
    "request_month",
    "request_day",
]
CONTEXT_BOOL: list[str] = []
CONTEXT_CATEG = ["typeteleconsultation", "unit_code", "telehealthunit_cnes"]


def _build_context_matrix(df: pd.DataFrame) -> csr_matrix:
    parts = []
    existing_num = [c for c in CONTEXT_NUMERIC if c in df.columns]
    existing_bool = [c for c in CONTEXT_BOOL if c in df.columns]
    existing_cat = [c for c in CONTEXT_CATEG if c in df.columns]

    if existing_num:
        num = df[existing_num].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        parts.append(csr_matrix(num.values))
    if existing_bool:
        b = df[existing_bool].fillna(False).astype(int)
        parts.append(csr_matrix(b.values))
    if existing_cat:
        cat = pd.get_dummies(df[existing_cat].fillna("NA").astype(str), dummy_na=False)
        parts.append(csr_matrix(cat.values))

    if not parts:
        return csr_matrix((len(df), 0))
    return hstack(parts, format="csr")


def run_scenario(
    scenario: Scenario,
    *,
    threshold: float = 0.2,
    low_confidence_threshold: float = 0.25,
    top_k: int = 3,
    min_label_count: int = 5,
    max_text_features: int = 8000,
    validation_mode: str = "temporal_holdout",
    test_size: float = 0.2,
    time_col: str = "registration_datetime",
) -> dict:
    df = build_classification_table(
        load_internal(),
        target_mode="single",
        status="completed",
        min_label_count=min_label_count,
        with_code_dict=True,
        include_cid10=False,
        normalize_specialties=True,
        split_unspecified_neurology=True,
    )
    y = df["specialty_label"]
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

    x_parts_train = []
    x_parts_test = []
    n_text = 0
    n_code = 0
    n_ctx = 0

    if scenario.use_text:
        tvec = sk_text.TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_text_features,
            min_df=2,
            sublinear_tf=True,
        )
        x_txt_train = tvec.fit_transform(df.iloc[idx_train]["primary_text"])
        x_txt_test = tvec.transform(df.iloc[idx_test]["primary_text"])
        x_parts_train.append(x_txt_train)
        x_parts_test.append(x_txt_test)
        n_text = int(x_txt_train.shape[1])

    if scenario.use_ontology:
        dvec = DictVectorizer(sparse=True)
        x_cod_train = dvec.fit_transform(df.iloc[idx_train]["code_dict"])
        x_cod_test = dvec.transform(df.iloc[idx_test]["code_dict"])
        x_parts_train.append(x_cod_train)
        x_parts_test.append(x_cod_test)
        n_code = int(x_cod_train.shape[1])

    if scenario.use_context:
        x_ctx_all = _build_context_matrix(df)
        x_ctx_train = x_ctx_all[idx_train]
        x_ctx_test = x_ctx_all[idx_test]
        x_parts_train.append(x_ctx_train)
        x_parts_test.append(x_ctx_test)
        n_ctx = int(x_ctx_train.shape[1])

    if not x_parts_train:
        raise RuntimeError(f"Cenario {scenario.id} sem features ativas.")

    x_train = hstack(x_parts_train, format="csr")
    x_test = hstack(x_parts_test, format="csr")

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    proba = clf.predict_proba(x_test)
    report = classification_report(
        y_test,
        pred,
        labels=np.arange(len(le.classes_)),
        target_names=le.classes_,
        output_dict=True,
        zero_division=0,
    )

    if scenario.use_fallback:
        model_label_names = le.inverse_transform(clf.classes_).tolist()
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
        fallback_rate = fallback_count / len(suggestions)
    else:
        fallback_count = 0
        fallback_rate = 0.0

    return {
        "scenario_id": scenario.id,
        "description": scenario.description,
        "n_samples": int(len(df)),
        "n_classes": int(y.nunique()),
        "n_features_text": n_text,
        "n_features_ontology": n_code,
        "n_features_context": n_ctx,
        "threshold": threshold if scenario.use_fallback else None,
        "low_confidence_threshold": low_confidence_threshold if scenario.use_fallback else None,
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "fallback_count": int(fallback_count),
        "fallback_rate": float(fallback_rate),
        "validation_mode": validation_mode,
        "test_size": float(test_size),
        "time_col": time_col if validation_mode == "temporal_holdout" else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-mode",
        type=str,
        default="temporal_holdout",
        choices=["temporal_holdout", "random_holdout"],
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--time-col", type=str, default="registration_datetime")
    parser.add_argument("--min-label-count", type=int, default=5)
    parser.add_argument("--max-text-features", type=int, default=8000)
    args = parser.parse_args()

    out_dir = Path("teleconsultations/processed/experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SCENARIOS:
        row = run_scenario(
            s,
            min_label_count=args.min_label_count,
            max_text_features=args.max_text_features,
            validation_mode=args.validation_mode,
            test_size=args.test_size,
            time_col=args.time_col,
        )
        rows.append(row)
        print(
            f"[{s.id}] macro_f1={row['macro_f1']:.4f} "
            f"weighted_f1={row['weighted_f1']:.4f} fallback={row['fallback_rate']:.3f}"
        )
    df = pd.DataFrame(rows).sort_values(by=["macro_f1"], ascending=False)
    suffix = "temporal" if args.validation_mode == "temporal_holdout" else "random"
    out_csv = out_dir / f"modular_scenarios_summary_{suffix}.csv"
    out_json = out_dir / f"modular_scenarios_summary_{suffix}.json"
    df.to_csv(out_csv, index=False, encoding="utf-8")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"Resumo CSV: {out_csv}")
    print(f"Resumo JSON: {out_json}")


if __name__ == "__main__":
    main()

