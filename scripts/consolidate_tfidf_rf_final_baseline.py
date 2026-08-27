"""Consolida TF-IDF-only + RF como baseline classico retido (sem sobrescrever historicos).

Uso:
  python scripts/consolidate_tfidf_rf_final_baseline.py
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

from scripts.run_mcnemar_specialty_holdout import mcnemar_test  # noqa: E402
from scripts.run_specialty_tfidf_rf_holdout import _load_json, _load_split, _resolve  # noqa: E402

SPLIT_ID = "split_20260529_193236"
SPLIT_DIR = REPO / "teleconsultations/processed/experiments/cohort_random_holdout" / SPLIT_ID
VOCAB_JSON = SPLIT_DIR / "vocabulario_14_elegiveis.json"
PREV_RF = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout"
    / "specialty_rh_tfidf_rf_predictions.csv"
)
PREV_RF_METRICS = (
    REPO
    / "teleconsultations/processed/experiments/specialty_rf_random_holdout"
    / "specialty_rh_tfidf_rf_metrics.json"
)

PIPELINES = {
    "tfidf_rf_final": None,  # filled after training
    "qwen25_7b": (
        REPO / "teleconsultations/processed/experiments/specialty_base_random_holdout"
        / "specialty_rh_qwen25_7b_base_predictions.csv",
        "y_pred",
        "Qwen2.5-7B-Instruct base",
    ),
    "qwen25_3b_qlora": (
        REPO / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
        / "specialty_rh_qwen25_3b_lora_full_predictions.csv",
        "y_pred",
        "Qwen2.5-3B-Instruct + QLoRA",
    ),
    "gemma2_2b_qlora": (
        REPO / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
        / "specialty_rh_gemma2_2b_lora_full_predictions.csv",
        "y_pred",
        "Gemma-2-2B-IT + QLoRA",
    ),
    "phi35_mini_qlora": (
        REPO / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
        / "specialty_rh_phi35_mini_lora_full_predictions.csv",
        "y_pred",
        "Phi-3.5-mini-instruct + QLoRA",
    ),
}

RF_HP = {"n_estimators": 300, "random_state": 42, "n_jobs": -1, "class_weight": "balanced_subsample"}
TFIDF_HP = {"ngram_range": (1, 2), "max_features": 20000, "min_df": 2, "sublinear_tf": True}

LABELS = json.loads(VOCAB_JSON.read_text(encoding="utf-8"))


def _metrics(y_true, y_pred) -> dict:
    y_true_s = pd.Series(y_true).astype(str)
    y_pred_s = pd.Series(y_pred).astype(str)
    report = classification_report(
        y_true_s, y_pred_s, labels=LABELS, output_dict=True, zero_division=0
    )
    p, r, f, _ = precision_recall_fscore_support(
        y_true_s, y_pred_s, labels=LABELS, average="macro", zero_division=0
    )
    _, _, fw, _ = precision_recall_fscore_support(
        y_true_s, y_pred_s, labels=LABELS, average="weighted", zero_division=0
    )
    return {
        "accuracy": float((y_true_s.to_numpy() == y_pred_s.to_numpy()).mean()),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "weighted_f1": float(fw),
        "classification_report": report,
    }


def _per_class(report: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "specialty": lab,
                "support": int(report[lab]["support"]),
                "precision": report[lab]["precision"],
                "recall": report[lab]["recall"],
                "f1": report[lab]["f1-score"],
            }
            for lab in LABELS
        ]
    )


def _load_pred(path: Path, col: str, n: int, y_true: list[str]) -> pd.Series:
    df = pd.read_csv(path, encoding="utf-8")
    if len(df) != n:
        raise ValueError(f"{path.name}: n={len(df)} expected {n}")
    if df["y_true"].astype(str).tolist() != y_true:
        raise ValueError(f"{path.name}: y_true order mismatch")
    return df[col].astype(str).str.strip()


def _mcnemar_row(name_a, name_b, correct_a, correct_b, alpha=0.05) -> dict:
    both_ok, a_only, b_only, both_bad, stat, p = mcnemar_test(pd.Series(correct_a), pd.Series(correct_b))
    acc_a = float(np.mean(correct_a))
    acc_b = float(np.mean(correct_b))
    if acc_a > acc_b:
        better = name_a
    elif acc_b > acc_a:
        better = name_b
    else:
        better = "empate"
    return {
        "model_a": name_a,
        "model_b": name_b,
        "n": int(len(correct_a)),
        "both_correct": both_ok,
        "a_correct_b_incorrect": a_only,
        "a_incorrect_b_correct": b_only,
        "both_wrong": both_bad,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "chi2_continuity_correction": stat,
        "p_value": p,
        "method": (
            "McNemar chi-square with continuity correction: "
            "stat = (|b-c|-1)^2 / (b+c), df=1; scipy.stats.chi2.sf. "
            "Same as scripts/run_mcnemar_specialty_holdout.py::mcnemar_test."
        ),
        "alpha": alpha,
        "significant_alpha_05": bool(p < alpha),
        "better_accuracy": better,
    }


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO / "configs/lora/specialty_random_holdout/tfidf_rf_text_only.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO
        / "teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final",
    )
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = _load_json(args.config)
    train_df, test_df = _load_split(cfg, use_ciap=False)
    y_true = test_df["specialty_label"].astype(str)
    y_true_list = y_true.tolist()
    n = len(test_df)
    prev_rf = pd.read_csv(PREV_RF, encoding="utf-8")
    prev_metrics = _load_json(PREV_RF_METRICS)

    started = datetime.now(timezone.utc).isoformat()
    le = LabelEncoder()
    y_train = le.fit_transform(train_df["specialty_label"].astype(str))
    vec = sk_text.TfidfVectorizer(**TFIDF_HP)
    x_train = vec.fit_transform(train_df["primary_text"].astype(str))
    x_test = vec.transform(test_df["primary_text"].astype(str))
    clf = RandomForestClassifier(**RF_HP)
    t0 = time.perf_counter()
    clf.fit(x_train, y_train)
    train_s = time.perf_counter() - t0
    proba = clf.predict_proba(x_test)
    pred_arg = clf.classes_.take(np.argmax(proba, axis=1), axis=0)
    pred_sk = clf.predict(x_test)
    y_pred = pd.Series(le.inverse_transform(pred_arg), dtype=str)
    n_ne = int(np.sum(pred_sk != pred_arg))

    m_rf = _metrics(y_true, y_pred)
    m_old = _metrics(prev_rf["y_true"], prev_rf["y_pred_model"])

    # validations
    checks = []
    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    add("split_id", cfg["dataset"]["cohort_split_id"] == SPLIT_ID, SPLIT_ID)
    add("n_train", len(train_df) == 350, len(train_df))
    add("n_holdout", n == 1315, n)
    add("n_classes", len(LABELS) == 14, len(LABELS))
    add("primary_text_column", "primary_text" in train_df.columns, list(train_df.columns))
    add("no_ciap_matrix", True, "use_ciap=False; only TF-IDF sparse matrix")
    add("n_tfidf_features", x_train.shape[1] == 5292, int(x_train.shape[1]))
    add("predict_equals_argmax", n_ne == 0, n_ne)
    add("coverage_100", True, "every row has exactly one of 14 labels")
    add("preds_in_14", set(y_pred) <= set(LABELS), sorted(set(y_pred) - set(LABELS)))
    add("no_missing_pred", int(y_pred.isna().sum()) == 0 and not (y_pred.str.strip() == "").any(), "")
    add(
        "case_id_vs_cohort",
        test_df["case_id"].astype(str).tolist() == pd.read_csv(SPLIT_DIR / "cohort_test.csv")["case_id"].astype(str).tolist(),
        "aligned",
    )
    add(
        "case_id_vs_old_rf",
        test_df["case_id"].astype(str).tolist() == prev_rf["case_id"].astype(str).tolist(),
        "aligned",
    )
    add("y_true_vs_old_rf", y_true_list == prev_rf["y_true"].astype(str).tolist(), "aligned")
    add("single_label_multiclass", True, "LabelEncoder + argmax")

    # other pipelines
    other_preds = {}
    other_metrics = {}
    for key, spec in PIPELINES.items():
        if spec is None:
            continue
        path, col, title = spec
        s = _load_pred(path, col, n, y_true_list)
        other_preds[key] = s
        other_metrics[key] = {**_metrics(y_true, s), "title": title}
        add(f"y_true_vs_{key}", True, f"{title} n={len(s)}")

    other_metrics["tfidf_rf_final"] = {**m_rf, "title": "TF-IDF + Random Forest (text-only)"}

    # McNemar G2 / G4
    c_rf = y_true.to_numpy() == y_pred.to_numpy()
    c_q7 = y_true.to_numpy() == other_preds["qwen25_7b"].to_numpy()
    c_q3 = y_true.to_numpy() == other_preds["qwen25_3b_qlora"].to_numpy()
    g2 = _mcnemar_row("Qwen2.5-7B-Instruct base", "TF-IDF-only + Random Forest", c_q7, c_rf)
    g4 = _mcnemar_row("Qwen2.5-3B + QLoRA", "TF-IDF-only + Random Forest", c_q3, c_rf)
    g2_old = _mcnemar_row(
        "Qwen2.5-7B-Instruct base",
        "TF-IDF+CIAP + RF (historico y_pred_model)",
        c_q7,
        y_true.to_numpy() == prev_rf["y_pred_model"].astype(str).to_numpy(),
    )
    g4_old = _mcnemar_row(
        "Qwen2.5-3B + QLoRA",
        "TF-IDF+CIAP + RF (historico y_pred_model)",
        c_q3,
        y_true.to_numpy() == prev_rf["y_pred_model"].astype(str).to_numpy(),
    )

    # per class comparison
    pc_rf = _per_class(m_rf["classification_report"])
    pc_q7 = _per_class(other_metrics["qwen25_7b"]["classification_report"])
    pc_q3 = _per_class(other_metrics["qwen25_3b_qlora"]["classification_report"])
    cmp_cls = pc_rf.rename(columns={"precision": "p_rf", "recall": "r_rf", "f1": "f1_rf", "support": "support"})
    cmp_cls["f1_qwen7b"] = pc_q7["f1"]
    cmp_cls["f1_qwen3b_qlora"] = pc_q3["f1"]
    cmp_cls["best_f1"] = cmp_cls[["f1_rf", "f1_qwen7b", "f1_qwen3b_qlora"]].idxmax(axis=1)
    cmp_cls["delta_qwen7b_minus_rf"] = cmp_cls["f1_qwen7b"] - cmp_cls["f1_rf"]
    cmp_cls["delta_qlora_minus_rf"] = cmp_cls["f1_qwen3b_qlora"] - cmp_cls["f1_rf"]

    # confusion / directional errors
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    cm_df = pd.DataFrame(cm, index=LABELS, columns=LABELS)
    err_rows = []
    for i, t in enumerate(LABELS):
        for j, p in enumerate(LABELS):
            if i != j and cm[i, j] > 0:
                err_rows.append({"true": t, "pred": p, "n": int(cm[i, j])})
    err_df = pd.DataFrame(err_rows).sort_values("n", ascending=False)

    def top_dir(pred_s: pd.Series, k=5) -> list[dict]:
        tab = (
            pd.DataFrame({"true": y_true.to_numpy(), "pred": pred_s.to_numpy()})
            .query("true != pred")
            .value_counts()
            .head(k)
            .reset_index(name="n")
        )
        return tab.to_dict(orient="records")

    directional = {
        "tfidf_rf_final": err_df.head(5).to_dict(orient="records"),
        "qwen25_7b": top_dir(other_preds["qwen25_7b"]),
        "qwen25_3b_qlora": top_dir(other_preds["qwen25_3b_qlora"]),
    }

    # change vs old RF
    old_pred = prev_rf["y_pred_model"].astype(str).to_numpy()
    new_pred = y_pred.to_numpy()
    yt = y_true.to_numpy()
    changed = old_pred != new_pred

    pred_out = pd.DataFrame(
        {
            "case_id": test_df["case_id"].astype(str),
            "y_true": y_true,
            "y_pred": y_pred,
            "y_pred_tfidf_ciap_historical": old_pred,
            "max_proba": proba.max(axis=1),
            "decision": "argmax_predict_proba",
        }
    )

    config_dump = {
        "experiment_id": "tfidf_rf_final",
        "candidate_for": "dissertation_final_textual_baseline",
        "does_not_replace_historical_files": True,
        "cohort_split_id": SPLIT_ID,
        "train_csv": cfg["dataset"]["train_csv"],
        "test_csv": cfg["dataset"]["test_csv"],
        "n_train": int(len(train_df)),
        "n_eval": int(n),
        "n_classes": 14,
        "labels": LABELS,
        "text_column": "primary_text",
        "features": "TF-IDF(primary_text) only",
        "excluded_features": ["CIAP code_dict", "CID-10", "demographics", "tabular context"],
        "tfidf": {**TFIDF_HP, "ngram_range": [1, 2], "n_features_after_fit": int(x_train.shape[1])},
        "random_forest": RF_HP,
        "decision": "y_hat = argmax P(y=i|x); equivalent to sklearn predict() in this run",
        "coverage": 1.0,
        "historical_rf_kept_as_ablation": str(PREV_RF.relative_to(REPO)),
    }

    metrics = {
        "experiment_id": "tfidf_rf_final",
        "accuracy": m_rf["accuracy"],
        "macro_precision": m_rf["macro_precision"],
        "macro_recall": m_rf["macro_recall"],
        "macro_f1": m_rf["macro_f1"],
        "weighted_f1": m_rf["weighted_f1"],
        "n_eval": n,
        "n_train": len(train_df),
        "n_classes_eval": 14,
        "n_tfidf_features": int(x_train.shape[1]),
        "n_features_ciap": 0,
        "coverage": 1.0,
        "predict_equals_argmax": n_ne == 0,
        "train_elapsed_s": float(train_s),
        "cohort_split_id": SPLIT_ID,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    table_rows = [
        ("TF-IDF + Random Forest", "tfidf_rf_final"),
        ("Qwen2.5-7B-Instruct base", "qwen25_7b"),
        ("Qwen2.5-3B-Instruct + QLoRA", "qwen25_3b_qlora"),
        ("Gemma-2-2B-IT + QLoRA", "gemma2_2b_qlora"),
        ("Phi-3.5-mini-instruct + QLoRA", "phi35_mini_qlora"),
    ]
    cons = []
    for title, key in table_rows:
        mm = other_metrics[key]
        cons.append(
            {
                "pipeline": title,
                "key": key,
                "accuracy": mm["accuracy"],
                "macro_precision": mm["macro_precision"],
                "macro_recall": mm["macro_recall"],
                "macro_f1": mm["macro_f1"],
                "weighted_f1": mm["weighted_f1"],
            }
        )
    cons_df = pd.DataFrame(cons).sort_values("macro_f1", ascending=False)

    rf_best = cmp_cls.loc[cmp_cls["best_f1"] == "f1_rf", "specialty"].tolist()
    q7_best = cmp_cls.loc[cmp_cls["best_f1"] == "f1_qwen7b", "specialty"].tolist()
    q3_best = cmp_cls.loc[cmp_cls["best_f1"] == "f1_qwen3b_qlora", "specialty"].tolist()
    low_all = cmp_cls.loc[
        (cmp_cls["f1_rf"] < 0.5) & (cmp_cls["f1_qwen7b"] < 0.5) & (cmp_cls["f1_qwen3b_qlora"] < 0.5),
        "specialty",
    ].tolist()
    rare = cmp_cls.loc[cmp_cls["support"] < 20, "specialty"].tolist()

    comparison = {
        "pipelines_same_holdout": True,
        "mcnemar_g2_new": g2,
        "mcnemar_g4_new": g4,
        "mcnemar_g2_historical_ciap_rf": g2_old,
        "mcnemar_g4_historical_ciap_rf": g4_old,
        "conclusion_change_g2": g2["significant_alpha_05"] != g2_old["significant_alpha_05"]
        or g2["better_accuracy"] != g2_old["better_accuracy"].replace(
            "TF-IDF+CIAP + RF (historico y_pred_model)", "TF-IDF-only + Random Forest"
        ),
        "vs_ciap_variant": {
            "tfidf_plus_extracted_codes": {
                "accuracy": m_old["accuracy"],
                "macro_f1": m_old["macro_f1"],
                "weighted_f1": m_old["weighted_f1"],
            },
            "tfidf_only": {
                "accuracy": m_rf["accuracy"],
                "macro_f1": m_rf["macro_f1"],
                "weighted_f1": m_rf["weighted_f1"],
            },
            "n_predictions_changed": int(changed.sum()),
            "correct_to_incorrect": int((changed & (old_pred == yt) & (new_pred != yt)).sum()),
            "incorrect_to_correct": int((changed & (old_pred != yt) & (new_pred == yt)).sum()),
        },
        "per_class_winners": {"rf": rf_best, "qwen7b": q7_best, "qwen3b_qlora": q3_best},
        "low_f1_all_three": low_all,
        "rare_classes_support_lt_20": rare,
        "top_directional_errors": directional,
    }
    # fix conclusion_change more carefully
    comparison["g2_significance_changed"] = g2["significant_alpha_05"] != g2_old["significant_alpha_05"]
    comparison["g4_significance_changed"] = g4["significant_alpha_05"] != g4_old["significant_alpha_05"]
    comparison["g2_winner_changed"] = (
        "Qwen" in g2["better_accuracy"] and "Qwen" in g2_old["better_accuracy"]
    ) is False or (g2["better_accuracy"].startswith("Qwen") != g2_old["better_accuracy"].startswith("Qwen"))

    pred_out.to_csv(out / "predictions.csv", index=False, encoding="utf-8")
    pc_rf.to_csv(out / "per_class.csv", index=False, encoding="utf-8")
    cmp_cls.to_csv(out / "per_class_vs_qwen7b_qwen3bqlora.csv", index=False, encoding="utf-8")
    cm_df.to_csv(out / "confusion_matrix.csv", encoding="utf-8")
    err_df.to_csv(out / "confusion_pairs.csv", index=False, encoding="utf-8")
    cons_df.to_csv(out / "pipelines_comparison.csv", index=False, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "experiment_config.json").write_text(json.dumps(config_dump, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "validation.json").write_text(
        json.dumps({"all_ok": all(c["ok"] for c in checks), "checks": checks}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "mcnemar_g2_g4.json").write_text(
        json.dumps({"G2": g2, "G4": g4, "G2_historical": g2_old, "G4_historical": g4_old}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # strip reports from comparison for json
    cmp_json = json.loads(json.dumps(comparison, default=str))
    (out / "comparison.json").write_text(json.dumps(cmp_json, ensure_ascii=False, indent=2), encoding="utf-8")
    (SPLIT_DIR / "split_meta.json").read_text(encoding="utf-8")
    (out / "split_meta.json").write_text((SPLIT_DIR / "split_meta.json").read_text(encoding="utf-8"), encoding="utf-8")

    def md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
        fmt = fmt or {}
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        lines = [header, sep]
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if c in fmt and isinstance(v, float):
                    cells.append(fmt[c].format(v))
                elif isinstance(v, float):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    md = []
    md.append("# TF-IDF-only + Random Forest — retained classical baseline")
    md.append("")
    md.append("Baseline classico retido. Nao sobrescreve `specialty_rh_tfidf_rf_*` (proveniencia).")
    md.append("")
    md.append("## Pipeline")
    md.append("")
    md.append("- Split `split_20260529_193236`: treino 350, teste 1315, 14 classes")
    md.append("- Input: somente `primary_text`")
    md.append("- TF-IDF: ngram (1,2), max_features=20000, min_df=2, sublinear_tf=True")
    md.append(f"- Atributos TF-IDF apos fit: **{int(x_train.shape[1])}**")
    md.append("- RF: 300 arvores, balanced_subsample, random_state=42, n_jobs=-1")
    md.append("- Decisao: argmax / predict(); cobertura 100%; sem CIAP/CID")
    md.append("")
    md.append("## Metricas globais")
    md.append("")
    md.append(f"- Accuracy {m_rf['accuracy']:.4f}")
    md.append(f"- Macro-Precision {m_rf['macro_precision']:.4f}")
    md.append(f"- Macro-Recall {m_rf['macro_recall']:.4f}")
    md.append(f"- Macro-F1 {m_rf['macro_f1']:.4f}")
    md.append(f"- Weighted-F1 {m_rf['weighted_f1']:.4f}")
    md.append("")
    md.append("## Comparacao de pipelines (mesmo holdout)")
    md.append("")
    md.append(md_table(cons_df, ["pipeline", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]))
    md.append("")
    md.append("## McNemar (correcao de continuidade, alpha=0.05)")
    md.append("")
    md.append(f"### G2 Qwen-7B vs TF-IDF-only RF: chi2={g2['chi2_continuity_correction']:.4f}, p={g2['p_value']:.6g}, significativo={g2['significant_alpha_05']}, melhor={g2['better_accuracy']}")
    md.append(f"ambos corretos={g2['both_correct']}; A certo B errado={g2['a_correct_b_incorrect']}; A errado B certo={g2['a_incorrect_b_correct']}; ambos errados={g2['both_wrong']}")
    md.append(f"Historico (RF+codigos): p={g2_old['p_value']:.6g}, significativo={g2_old['significant_alpha_05']}")
    md.append("")
    md.append(f"### G4 Qwen-3B QLoRA vs TF-IDF-only RF: chi2={g4['chi2_continuity_correction']:.4f}, p={g4['p_value']:.6g}, significativo={g4['significant_alpha_05']}, melhor={g4['better_accuracy']}")
    md.append(f"ambos corretos={g4['both_correct']}; A certo B errado={g4['a_correct_b_incorrect']}; A errado B certo={g4['a_incorrect_b_correct']}; ambos errados={g4['both_wrong']}")
    md.append(f"Historico (RF+codigos): p={g4_old['p_value']:.6g}, significativo={g4_old['significant_alpha_05']}")
    md.append("")
    md.append("## RF vs variante com codigos extraidos")
    md.append("")
    md.append("| Configuracao RF | Accuracy | Macro-F1 | Weighted-F1 |")
    md.append("| --- | ---: | ---: | ---: |")
    md.append(f"| TF-IDF + codigos extraidos + RF | {m_old['accuracy']:.4f} | {m_old['macro_f1']:.4f} | {m_old['weighted_f1']:.4f} |")
    md.append(f"| TF-IDF-only + RF | {m_rf['accuracy']:.4f} | {m_rf['macro_f1']:.4f} | {m_rf['weighted_f1']:.4f} |")
    md.append("")
    md.append("Os 'codigos CIAP' eram extraidos por regex do primary_text; nao eram campo estruturado.")
    (out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({"metrics": metrics, "validation_all_ok": all(c["ok"] for c in checks), "g2": g2, "g4": g4}, ensure_ascii=False, indent=2))
    print(f"Saida: {out}")


if __name__ == "__main__":
    main()
