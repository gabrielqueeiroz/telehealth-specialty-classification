"""Tabela unica F1 por classe + matrizes de confusao + metricas globais por modelo."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "teleconsultations/processed/experiments"
OUT = BASE / "specialty_demog_comparison"
OUT.mkdir(parents=True, exist_ok=True)

FALLBACK_LABELS = frozenset({"", "Sem sugestao", "sem sugestao"})

# key, label, predictions_csv, pred_col, metrics_json (opcional)
VARIANTS = [
    (
        "Qwen3B_sem_demog",
        "Qwen 3B QLoRA sem demog",
        "specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_predictions.csv",
        None,
        "specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_metrics.json",
    ),
    (
        "Qwen3B_com_demog",
        "Qwen 3B QLoRA com demog",
        "specialty_lora_random_holdout_demog/specialty_rh_demog_qwen25_3b_lora_full_predictions.csv",
        None,
        "specialty_lora_random_holdout_demog/specialty_rh_demog_qwen25_3b_lora_full_metrics.json",
    ),
    (
        "Qwen7B_sem_demog",
        "Qwen 7B base sem demog",
        "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv",
        None,
        "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json",
    ),
    (
        "Qwen7B_com_demog",
        "Qwen 7B base com demog",
        "specialty_base_random_holdout_demog/specialty_rh_demog_qwen25_7b_base_predictions.csv",
        None,
        "specialty_base_random_holdout_demog/specialty_rh_demog_qwen25_7b_base_metrics.json",
    ),
    (
        "RF_sem_demog",
        "TF-IDF+RF sem demog",
        "specialty_rf_random_holdout/specialty_rh_tfidf_rf_predictions.csv",
        "y_pred_model",
        "specialty_rf_random_holdout/specialty_rh_tfidf_rf_metrics.json",
    ),
    (
        "RF_com_demog",
        "TF-IDF+RF com demog",
        "specialty_rf_random_holdout_demog/specialty_rh_demog_text_rf_predictions.csv",
        "y_pred_model",
        "specialty_rf_random_holdout_demog/specialty_rh_demog_text_rf_metrics.json",
    ),
]

LABELS_14 = [
    "Cardiologia",
    "Cirurgia Geral",
    "Dermatologia",
    "Endocrinologia",
    "Gastroenterologia",
    "Mastologia",
    "Nefrologia",
    "Neurologia Adulto",
    "Neurologia Pediátrica",
    "Oftalmologia",
    "Ortopedia e Traumatologia",
    "Pediatria",
    "Pneumologia",
    "Psiquiatria",
]


def load_preds_df(rel: str, pred_col: str | None) -> pd.DataFrame:
    return pd.read_csv(BASE / rel, encoding="utf-8")


def load_preds(rel: str, pred_col: str | None) -> tuple[pd.Series, pd.Series]:
    df = load_preds_df(rel, pred_col)
    y_true = df["y_true"].astype(str)
    y_pred = df[pred_col].astype(str) if pred_col and pred_col in df.columns else df["y_pred"].astype(str)
    return y_true, y_pred


def _load_metrics(rel: str | None) -> dict | None:
    if not rel:
        return None
    path = BASE / rel
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fallback_rate_from_df(df: pd.DataFrame, pred_col: str | None) -> float:
    """SLM: Sem sugestao / vazio; RF: coluna fallback ou y_pred_threshold."""
    if "fallback" in df.columns:
        return float(pd.to_numeric(df["fallback"], errors="coerce").fillna(0).mean())
    if "y_pred_threshold" in df.columns:
        thr = df["y_pred_threshold"].astype(str).str.strip()
        return float(thr.isin(FALLBACK_LABELS).mean())
    col = pred_col if pred_col and pred_col in df.columns else "y_pred"
    preds = df[col].astype(str).str.strip()
    return float(preds.isin(FALLBACK_LABELS).mean())


def main() -> None:
    f1_cols: dict[str, pd.Series] = {}
    global_rows: list[dict] = []

    for key, label, rel, pred_col, metrics_rel in VARIANTS:
        df = load_preds_df(rel, pred_col)
        y_true, y_pred = load_preds(rel, pred_col)
        rep = classification_report(
            y_true, y_pred, labels=LABELS_14, zero_division=0, output_dict=True
        )
        f1_cols[label] = pd.Series({c: rep[c]["f1-score"] for c in LABELS_14})

        m = _load_metrics(metrics_rel)
        fb_preds = fallback_rate_from_df(df, pred_col)
        fb_json = float(m["fallback_rate"]) if m and "fallback_rate" in m else None
        fb = fb_json if fb_json is not None else fb_preds

        acc = float((y_true == y_pred).mean())
        row: dict = {
            "variante": label,
            "model_key": key,
            "n_eval": int(len(df)),
            "accuracy": acc,
            "precision_macro": rep["macro avg"]["precision"],
            "recall_macro": rep["macro avg"]["recall"],
            "f1_macro": rep["macro avg"]["f1-score"],
            "precision_weighted": rep["weighted avg"]["precision"],
            "recall_weighted": rep["weighted avg"]["recall"],
            "f1_weighted": rep["weighted avg"]["f1-score"],
            "fallback_rate": fb,
            "fallback_rate_from_preds": fb_preds,
            "fallback_count": int(round(fb * len(df))),
        }
        if m:
            for fld in (
                "macro_f1",
                "weighted_f1",
                "critical_recall_macro",
                "top3_accuracy",
                "latency_p50_ms",
                "latency_p95_ms",
                "feature_mode",
                "experiment_id",
            ):
                if fld in m:
                    row[fld] = m[fld]
        global_rows.append(row)

        cm = confusion_matrix(y_true, y_pred, labels=LABELS_14)
        cm_df = pd.DataFrame(cm, index=LABELS_14, columns=LABELS_14)
        cm_df.index.name = "true \\ pred"
        cm_df.to_csv(OUT / f"confusion_matrix_{key}.csv", encoding="utf-8")

    unified = pd.DataFrame(f1_cols)
    unified.index.name = "Especialidade"
    unified = unified.round(3)
    unified.to_csv(OUT / "tabela_unificada_f1_por_classe.csv", encoding="utf-8")

    for metric in ("precision", "recall"):
        cols = {}
        for key, label, rel, pred_col, _ in VARIANTS:
            y_true, y_pred = load_preds(rel, pred_col)
            rep = classification_report(y_true, y_pred, labels=LABELS_14, zero_division=0, output_dict=True)
            cols[label] = pd.Series({c: rep[c][metric] for c in LABELS_14})
        pd.DataFrame(cols).round(3).to_csv(
            OUT / f"tabela_unificada_{metric}_por_classe.csv", encoding="utf-8"
        )

    global_df = pd.DataFrame(global_rows)
    global_df.to_csv(OUT / "global_metrics_all_models.csv", index=False, encoding="utf-8")
    slim_cols = [
        "variante",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "fallback_rate",
        "fallback_count",
    ]
    global_df[slim_cols].to_csv(OUT / "global_metrics_all_models_slim.csv", index=False, encoding="utf-8")
    keys_4 = {"Qwen3B_sem_demog", "Qwen3B_com_demog", "RF_sem_demog", "RF_com_demog"}
    global_df[global_df["model_key"].isin(keys_4)][slim_cols].to_csv(
        OUT / "global_metrics_4variants.csv", index=False, encoding="utf-8"
    )
    slim_6 = global_df[
        [
            "variante",
            "accuracy",
            "f1_macro",
            "f1_weighted",
            "fallback_rate",
            "critical_recall_macro",
            "top3_accuracy",
            "latency_p50_ms",
        ]
    ].round(4)
    print(slim_6.to_string(index=False))
    print(f"\nArtefatos em {OUT}")


if __name__ == "__main__":
    main()
