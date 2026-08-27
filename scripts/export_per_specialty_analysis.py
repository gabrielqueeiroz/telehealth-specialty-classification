"""Per-specialty analysis for final dissertation pipelines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "teleconsultations/processed/experiments"
OUT = BASE / "specialty_pipelines"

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

PIPELINES = [
    {
        "pipeline_name": "Qwen2.5-7B baseline",
        "key": "qwen25_7b",
        "predictions": BASE / "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv",
        "pred_col": "y_pred",
        "base_predictions": None,
    },
    {
        "pipeline_name": "Qwen2.5-3B + QLoRA",
        "key": "qwen25_3b_qlora",
        "predictions": BASE / "specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_predictions.csv",
        "pred_col": "y_pred",
        "base_predictions": BASE / "specialty_base_random_holdout/specialty_rh_qwen25_3b_base_predictions.csv",
    },
    {
        "pipeline_name": "Gemma-2-2B + QLoRA",
        "key": "gemma2_2b_qlora",
        "predictions": BASE / "specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_predictions.csv",
        "pred_col": "y_pred",
        "base_predictions": BASE / "specialty_base_random_holdout/specialty_rh_gemma2_2b_base_predictions.csv",
    },
    {
        "pipeline_name": "Phi-3.5-mini + QLoRA",
        "key": "phi35_mini_qlora",
        "predictions": BASE / "specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_predictions.csv",
        "pred_col": "y_pred",
        "base_predictions": BASE / "specialty_base_random_holdout/specialty_rh_phi35_mini_base_predictions.csv",
    },
    {
        "pipeline_name": "TF-IDF + Random Forest",
        "key": "tfidf_rf",
        "predictions": BASE / "specialty_rf_random_holdout/specialty_rh_tfidf_rf_predictions.csv",
        "pred_col": "y_pred_model",
        "base_predictions": None,
    },
]


def per_class_table(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    rep = classification_report(
        y_true, y_pred, labels=LABELS_14, output_dict=True, zero_division=0
    )
    rows = []
    for lab in LABELS_14:
        b = rep[lab]
        rows.append(
            {
                "specialty": lab,
                "precision": b["precision"],
                "recall": b["recall"],
                "f1_score": b["f1-score"],
                "support": int(b["support"]),
            }
        )
    return pd.DataFrame(rows)


def top_confusions(cm: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    pairs = []
    for true_lab in cm.index:
        for pred_lab in cm.columns:
            if true_lab == pred_lab:
                continue
            c = int(cm.loc[true_lab, pred_lab])
            if c > 0:
                pairs.append(
                    {
                        "true_label": true_lab,
                        "predicted_label": pred_lab,
                        "count": c,
                        "pct_of_true": c / max(cm.loc[true_lab].sum(), 1),
                    }
                )
    df = pd.DataFrame(pairs).sort_values("count", ascending=False)
    return df.head(n)


def load_preds(path: Path, pred_col: str) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(path, encoding="utf-8")
    return df["y_true"].astype(str), df[pred_col].astype(str)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    all_long: list[pd.DataFrame] = []
    f1_wide: dict[str, pd.Series] = {}
    cms: dict[str, pd.DataFrame] = {}
    confusions: dict[str, pd.DataFrame] = {}

    for p in PIPELINES:
        y_true, y_pred = load_preds(p["predictions"], p["pred_col"])
        pc = per_class_table(y_true, y_pred)
        pc["pipeline_name"] = p["pipeline_name"]
        pc["pipeline_key"] = p["key"]
        all_long.append(pc)
        f1_wide[p["pipeline_name"]] = pc.set_index("specialty")["f1_score"]

        cm = pd.DataFrame(
            confusion_matrix(y_true, y_pred, labels=LABELS_14),
            index=LABELS_14,
            columns=LABELS_14,
        )
        cms[p["key"]] = cm
        cm.to_csv(OUT / f"confusion_matrix_{p['key']}.csv", encoding="utf-8-sig")
        confusions[p["key"]] = top_confusions(cm)
        pc.to_csv(OUT / f"per_class_{p['key']}.csv", index=False, encoding="utf-8-sig")

    long_df = pd.concat(all_long, ignore_index=True)
    long_df.to_csv(OUT / "per_class_all_pipelines.csv", index=False, encoding="utf-8-sig")

    f1_df = pd.DataFrame(f1_wide)
    f1_df.index.name = "specialty"
    f1_df["f1_mean_across_pipelines"] = f1_df.mean(axis=1)
    f1_df = f1_df.sort_values("f1_mean_across_pipelines", ascending=False)
    f1_df.to_csv(OUT / "f1_by_specialty_wide.csv", encoding="utf-8-sig")

    # Rankings per specialty
    rank_rows = []
    for spec in LABELS_14:
        sub = long_df[long_df["specialty"] == spec].sort_values("f1_score", ascending=False)
        best = sub.iloc[0]
        worst = sub.iloc[-1]
        rank_rows.append(
            {
                "specialty": spec,
                "support": int(best["support"]),
                "best_pipeline": best["pipeline_name"],
                "best_f1": best["f1_score"],
                "worst_pipeline": worst["pipeline_name"],
                "worst_f1": worst["f1_score"],
                "f1_mean": float(sub["f1_score"].mean()),
                "f1_std": float(sub["f1_score"].std()),
            }
        )
    rank_df = pd.DataFrame(rank_rows).sort_values("f1_mean", ascending=False)
    rank_df.to_csv(OUT / "specialty_rankings.csv", index=False, encoding="utf-8-sig")

    # QLoRA delta per class
    qlora_rows = []
    for p in PIPELINES:
        if not p["base_predictions"]:
            continue
        _, y_base = load_preds(p["base_predictions"], "y_pred")
        y_true, y_qlora = load_preds(p["predictions"], p["pred_col"])
        base_pc = per_class_table(y_true, y_base).set_index("specialty")["f1_score"]
        qlora_pc = per_class_table(y_true, y_qlora).set_index("specialty")["f1_score"]
        delta = qlora_pc - base_pc
        for spec in LABELS_14:
            qlora_rows.append(
                {
                    "pipeline_name": p["pipeline_name"],
                    "specialty": spec,
                    "f1_base": base_pc[spec],
                    "f1_qlora": qlora_pc[spec],
                    "delta_f1": delta[spec],
                }
            )
    qlora_df = pd.DataFrame(qlora_rows)
    qlora_df.to_csv(OUT / "qlora_delta_f1_by_specialty.csv", index=False, encoding="utf-8-sig")

    # Aggregate confusions across pipelines (sum counts)
    agg_conf = []
    for key, df in confusions.items():
        d = df.copy()
        d["pipeline_key"] = key
        agg_conf.append(d)
    pd.concat(agg_conf, ignore_index=True).to_csv(
        OUT / "top_confusions_by_pipeline.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "easiest_specialties": rank_df.head(5)[
            ["specialty", "f1_mean", "support"]
        ].to_dict(orient="records"),
        "hardest_specialties": rank_df.tail(5).sort_values("f1_mean")[
            ["specialty", "f1_mean", "support"]
        ].to_dict(orient="records"),
        "largest_qlora_gains": qlora_df.nlargest(5, "delta_f1")[
            ["pipeline_name", "specialty", "f1_base", "f1_qlora", "delta_f1"]
        ].to_dict(orient="records"),
    }
    (OUT / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote per-specialty artifacts to {OUT}")


if __name__ == "__main__":
    main()
