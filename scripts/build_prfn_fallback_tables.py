"""Tabelas A/P/R/F1/n + fallback por classe (holdout 14 classes)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "teleconsultations/processed/experiments"
OUT = EXP / "specialty_demog_comparison"

FALLBACK_LABELS = frozenset({"", "Sem sugestao", "sem sugestao"})

LABELS = [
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

# file_key, titulo, predictions_csv, pred_col, nota_fallback
MODELS = [
    (
        "RF_sem_demog",
        "TF-IDF + RF — sem demografia (texto + CIAP)",
        "specialty_rf_random_holdout/specialty_rh_tfidf_rf_predictions.csv",
        "y_pred_model",
        "Fallback: confiança < 0,35 (τ=0,35). P/R/F1: top-1 RF (`y_pred_model`).",
    ),
    (
        "RF_com_demog",
        "TF-IDF + RF — com demografia (texto + idade/sexo, sem CIAP)",
        "specialty_rf_random_holdout_demog/specialty_rh_demog_text_rf_predictions.csv",
        "y_pred_model",
        "Fallback: confiança < 0,35. P/R/F1: top-1 RF (`y_pred_model`).",
    ),
    (
        "Qwen3B_QLoRA_sem_demog",
        "Qwen 2.5-3B QLoRA — sem demografia",
        "specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_predictions.csv",
        "y_pred",
        "Fallback: `y_pred` = Sem sugestao (JSON vazio / abstencao). Prompt: specialty_chat_json_v3.",
    ),
    (
        "Qwen3B_QLoRA_com_demog",
        "Qwen 2.5-3B QLoRA — com demografia",
        "specialty_lora_random_holdout_demog/specialty_rh_demog_qwen25_3b_lora_full_predictions.csv",
        "y_pred",
        "Fallback: `y_pred` = Sem sugestao. Texto: `primary_text_slm` (idade/sexo + clinico).",
    ),
    (
        "Qwen7B_base_sem_demog",
        "Qwen 2.5-7B base GGUF — sem demografia",
        "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv",
        "y_pred",
        "Fallback: `y_pred` = Sem sugestao. Inferencia GGUF Q4_K_M, prompt specialty_chat_json_v3.",
    ),
    (
        "Qwen7B_base_com_demog",
        "Qwen 2.5-7B base GGUF — com demografia",
        "specialty_base_random_holdout_demog/specialty_rh_demog_qwen25_7b_base_predictions.csv",
        "y_pred",
        "Fallback: `y_pred` = Sem sugestao. Texto: `primary_text_slm`.",
    ),
]


def _fallback_series(df: pd.DataFrame, pred_col: str) -> pd.Series:
    if "fallback" in df.columns:
        return pd.to_numeric(df["fallback"], errors="coerce").fillna(0).astype(int)
    preds = df[pred_col].astype(str).str.strip()
    return preds.isin(FALLBACK_LABELS).astype(int)


def _ovr_accuracy(y_true: pd.Series, y_pred: pd.Series, cls: str) -> float:
    """Acurácia one-vs-rest: acerto no problema binário 'é classe c vs. não é'."""
    yt = y_true == cls
    yp = y_pred == cls
    return float((yt == yp).mean())


def build_table(
    df: pd.DataFrame,
    *,
    pred_col: str,
) -> tuple[pd.DataFrame, dict, float, int]:
    y_true = df["y_true"].astype(str)
    y_pred = df[pred_col].astype(str)
    fb = _fallback_series(df, pred_col)

    rep = classification_report(
        y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True
    )

    rows: list[dict] = []
    class_a: list[float] = []
    for cls in LABELS:
        mask = y_true == cls
        n = int(mask.sum())
        fb_n = int(fb[mask].sum())
        a = _ovr_accuracy(y_true, y_pred, cls)
        class_a.append(a)
        rows.append(
            {
                "especialidade": cls,
                "a": round(a, 4),
                "precision": round(rep[cls]["precision"], 4),
                "recall": round(rep[cls]["recall"], 4),
                "f1": round(rep[cls]["f1-score"], 4),
                "n": n,
                "fallback_n": fb_n,
                "fallback_pct": round(100.0 * fb_n / n, 2) if n else 0.0,
            }
        )

    acc = float((y_true == y_pred).mean())
    total_fb = int(fb.sum())
    rows.extend(
        [
            {
                "especialidade": "TOTAL / macro",
                "a": round(sum(class_a) / len(class_a), 4),
                "precision": round(rep["macro avg"]["precision"], 4),
                "recall": round(rep["macro avg"]["recall"], 4),
                "f1": round(rep["macro avg"]["f1-score"], 4),
                "n": int(len(df)),
                "fallback_n": total_fb,
                "fallback_pct": round(100.0 * total_fb / len(df), 2),
            },
            {
                "especialidade": "TOTAL / weighted",
                "a": "",
                "precision": round(rep["weighted avg"]["precision"], 4),
                "recall": round(rep["weighted avg"]["recall"], 4),
                "f1": round(rep["weighted avg"]["f1-score"], 4),
                "n": int(len(df)),
                "fallback_n": total_fb,
                "fallback_pct": round(100.0 * total_fb / len(df), 2),
            },
            {
                "especialidade": "accuracy (global)",
                "a": round(acc, 4),
                "precision": "",
                "recall": "",
                "f1": "",
                "n": int(len(df)),
                "fallback_n": total_fb,
                "fallback_pct": round(100.0 * total_fb / len(df), 2),
            },
        ]
    )
    col_order = [
        "especialidade",
        "a",
        "precision",
        "recall",
        "f1",
        "n",
        "fallback_n",
        "fallback_pct",
    ]
    return pd.DataFrame(rows)[col_order], rep, acc, total_fb


def write_outputs(
    file_key: str,
    title: str,
    note: str,
    table: pd.DataFrame,
    rep: dict,
    acc: float,
    total_fb: int,
    n: int,
) -> tuple[Path, Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / f"tabela_{file_key}_prfn_fallback.csv"
    md_path = OUT / f"tabela_{file_key}_prfn_fallback.md"
    table.to_csv(csv_path, index=False, encoding="utf-8")

    class_rows = table[table["especialidade"].isin(LABELS)].to_dict("records")
    lines = [
        f"# {title}",
        "",
        note,
        "",
        "**A** = acurácia one-vs-rest (binário: classe vs. demais). "
        "**P/R/F1** = métricas padrão para a classe positiva.",
        "",
        f"Holdout teste n={n} | acurácia global={acc:.1%} | "
        f"fallback global={total_fb}/{n} ({total_fb / n:.1%})",
        "",
        "| Especialidade | A | P | R | F1 | n | fallback (n) | fallback (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in class_rows:
        lines.append(
            f"| {r['especialidade']} | {r['a']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['f1']:.3f} | {r['n']} | {r['fallback_n']} | {r['fallback_pct']:.1f}% |"
        )
    lines.extend(
        [
            "",
            f"**Macro-F1:** {rep['macro avg']['f1-score']:.3f} | "
            f"**Weighted-F1:** {rep['weighted avg']['f1-score']:.3f}",
            "",
            f"_CSV: `{csv_path.relative_to(REPO)}`_",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def _combined_markdown(sections: list[tuple[str, Path]]) -> Path:
    """Um MD com todas as tabelas (sem + com demog)."""
    parts = ["# Metricas por classe — A / P / R / F1 / n / fallback\n"]
    for title, md_path in sections:
        body = md_path.read_text(encoding="utf-8").strip()
        # pula titulo duplicado do fragmento
        lines = body.splitlines()
        if lines and lines[0].startswith("# "):
            lines = lines[1:]
        parts.append(f"## {title}\n")
        parts.extend(lines)
        parts.append("\n---\n")
    out = OUT / "tabelas_prfn_fallback_todos_modelos.md"
    out.write_text("\n".join(parts).strip() + "\n", encoding="utf-8")
    return out


def main() -> None:
    import sys

    keys = {m[0] for m in MODELS}
    if len(sys.argv) > 1:
        want = set(sys.argv[1:])
        models = [m for m in MODELS if m[0] in want]
        if not models:
            raise SystemExit(f"Chaves validas: {sorted(keys)}")
    else:
        models = MODELS

    md_sections: list[tuple[str, Path]] = []
    for file_key, title, pred_rel, pred_col, note in models:
        df = pd.read_csv(EXP / pred_rel, encoding="utf-8")
        if pred_col not in df.columns:
            pred_col = "y_pred"
        table, rep, acc, total_fb = build_table(df, pred_col=pred_col)
        csv_p, md_p = write_outputs(
            file_key, title, note, table, rep, acc, total_fb, len(df)
        )
        md_sections.append((title, md_p))
        print(f"\n=== {file_key} ===")
        print(table[table["especialidade"].isin(LABELS)].to_string(index=False))
        print(f"CSV: {csv_p}")
        print(f"MD:  {md_p}")

    if len(md_sections) > 1:
        combined = _combined_markdown(md_sections)
        print(f"\nCombinado: {combined}")


if __name__ == "__main__":
    main()
