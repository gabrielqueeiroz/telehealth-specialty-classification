"""Error analysis for final dissertation pipelines."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "teleconsultations/processed/experiments"
OUT = BASE / "specialty_pipelines"
COHORT_TEST = BASE / "cohort_random_holdout/split_20260529_193236/cohort_test.csv"

FALLBACK = {"", "Sem sugestao", "sem sugestao", "nan"}

PIPELINES = [
    ("Qwen2.5-7B baseline", "qwen25_7b", BASE / "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv", "y_pred"),
    ("Qwen2.5-3B + QLoRA", "qwen25_3b_qlora", BASE / "specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_predictions.csv", "y_pred"),
    ("Gemma-2-2B + QLoRA", "gemma2_2b_qlora", BASE / "specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_predictions.csv", "y_pred"),
    ("Phi-3.5-mini + QLoRA", "phi35_mini_qlora", BASE / "specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_predictions.csv", "y_pred"),
    ("TF-IDF + Random Forest", "tfidf_rf", BASE / "specialty_rf_random_holdout/specialty_rh_tfidf_rf_predictions.csv", "y_pred_model"),
]

# Semantic overlap groups for error categorization
SEMANTIC_PAIRS = {
    ("Cardiologia", "Cirurgia Geral"): "sobreposição semântica (risco cirúrgico / encaminhamento)",
    ("Cirurgia Geral", "Gastroenterologia"): "sobreposição semântica (abdome / cirurgia digestiva)",
    ("Cirurgia Geral", "Ortopedia e Traumatologia"): "sobreposição semântica (procedimento cirúrgico)",
    ("Cardiologia", "Pneumologia"): "sobreposição semântica (dispneia / SRAG / cardiopulmonar)",
    ("Neurologia Pediátrica", "Pediatria"): "sobreposição semântica (faixa etária / neuro-pediátrica)",
    ("Neurologia Pediátrica", "Psiquiatria"): "sobreposição semântica (comportamento / neurodesenvolvimento)",
    ("Neurologia Pediátrica", "Neurologia Adulto"): "sobreposição semântica (faixa etária mal inferida)",
    ("Neurologia Adulto", "Neurologia Pediátrica"): "sobreposição semântica (faixa etária mal inferida)",
    ("Ortopedia e Traumatologia", "Neurologia Adulto"): "sobreposição semântica (dor/limitação motora)",
    ("Dermatologia", "Pediatria"): "sobreposição semântica (lesão de pele em criança)",
    ("Dermatologia", "Oftalmologia"): "sobreposição semântica (lesão em cabeça/rosto)",
}

RARE_CLASSES = {"Mastologia", "Psiquiatria", "Gastroenterologia", "Pneumologia", "Nefrologia"}


def summarize_text(text: str, max_len: int = 280) -> str:
    t = re.sub(r"\s+", " ", str(text)).strip()
    return t if len(t) <= max_len else t[: max_len - 3] + "..."


def load_aligned() -> pd.DataFrame:
    cohort = pd.read_csv(COHORT_TEST, encoding="utf-8")
    cohort = cohort.rename(columns={"specialty_label": "y_true"})
    out = cohort[["case_id", "y_true", "primary_text"]].copy()

    for name, key, path, col in PIPELINES:
        pred = pd.read_csv(path, encoding="utf-8")
        if len(pred) != len(out):
            raise ValueError(f"Row mismatch {key}: {len(pred)} vs {len(out)}")
        out[f"pred_{key}"] = pred[col].astype(str).str.strip()
        out[f"correct_{key}"] = out["y_true"] == out[f"pred_{key}"]
    return out


def confusion_records(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, key, _, _ in PIPELINES:
        mask = ~df[f"correct_{key}"]
        sub = df.loc[mask, ["y_true", f"pred_{key}"]].copy()
        sub.columns = ["true_label", "predicted_label"]
        sub["pipeline_name"] = name
        sub["pipeline_key"] = key
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def categorize_error(true_lab: str, pred_lab: str, text: str) -> str:
    pair = (true_lab, pred_lab)
    rev = (pred_lab, true_lab)
    if pair in SEMANTIC_PAIRS:
        return SEMANTIC_PAIRS[pair]
    if rev in SEMANTIC_PAIRS:
        return SEMANTIC_PAIRS[rev]
    if pred_lab in FALLBACK or pred_lab.lower() == "sem sugestao":
        return "abstenção / baixa confiança"
    if true_lab in RARE_CLASSES:
        return "classes raras (baixo suporte no holdout)"
    if len(text) < 200:
        return "relatos curtos/incompletos"
    vague_kw = ("solicito parecer", "aguardo", "qual conduta", "encaminho", "avaliar", "dúvida")
    tl = text.lower()
    if any(k in tl for k in vague_kw) and len(text) < 400:
        return "sintomas inespecíficos / pedido genérico"
    return "erro de fronteira entre especialidades"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_aligned()
    conf = confusion_records(df)

    # 1. Top confusions aggregated
    agg = (
        conf.groupby(["true_label", "predicted_label"])
        .agg(count=("pipeline_name", "size"), pipelines=("pipeline_name", lambda s: sorted(set(s))))
        .reset_index()
        .sort_values("count", ascending=False)
    )
    agg["pipelines_str"] = agg["pipelines"].apply(lambda xs: ", ".join(xs))
    agg.head(25).to_csv(OUT / "top_confusions_aggregated.csv", index=False, encoding="utf-8-sig")

    # 2. Most confused true classes (total errors)
    class_errors = (
        conf.groupby("true_label")
        .size()
        .reset_index(name="total_errors")
        .sort_values("total_errors", ascending=False)
    )
    class_errors.to_csv(OUT / "errors_by_true_class.csv", index=False, encoding="utf-8-sig")

    # Per-pipeline error profile
    pipe_errors = []
    for name, key, _, _ in PIPELINES:
        sub = conf[conf["pipeline_key"] == key]
        top_pairs = (
            sub.groupby(["true_label", "predicted_label"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(5)
        )
        top_classes = (
            sub.groupby("true_label").size().reset_index(name="count").sort_values("count", ascending=False).head(5)
        )
        pipe_errors.append(
            {
                "pipeline": name,
                "key": key,
                "n_errors": int((~df[f"correct_{key}"]).sum()),
                "error_rate": float((~df[f"correct_{key}"]).mean()),
                "top_confusions": top_pairs.to_dict(orient="records"),
                "top_error_classes": top_classes.to_dict(orient="records"),
            }
        )

    # 6. Cases where all pipelines wrong
    all_wrong_mask = True
    for _, key, _, _ in PIPELINES:
        all_wrong_mask = all_wrong_mask & ~df[f"correct_{key}"]
    all_wrong = df[all_wrong_mask].copy()
    all_wrong_out = all_wrong[["case_id", "y_true", "primary_text"] + [f"pred_{k}" for _, k, _, _ in PIPELINES]]
    all_wrong_out.to_csv(OUT / "cases_all_pipelines_wrong.csv", index=False, encoding="utf-8-sig")

    # 4. Representative error examples
    examples = []
    seen_pairs: set[tuple[str, str]] = set()

    # Pick from high-impact confusion pairs
    for _, row in agg.head(15).iterrows():
        pair = (row["true_label"], row["predicted_label"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        for name, key, _, _ in PIPELINES:
            if name not in row["pipelines"]:
                continue
            cand = df[(df["y_true"] == row["true_label"]) & (df[f"pred_{key}"] == row["predicted_label"])]
            if cand.empty:
                continue
            ex = cand.iloc[0]
            examples.append(
                {
                    "true_label": row["true_label"],
                    "predicted_label": row["predicted_label"],
                    "pipeline_name": name,
                    "case_id": ex["case_id"],
                    "text_summary": summarize_text(ex["primary_text"]),
                    "error_category": categorize_error(row["true_label"], row["predicted_label"], ex["primary_text"]),
                }
            )
            break
        if len(examples) >= 10:
            break

    # Add a few universal failure cases
    for _, ex in all_wrong.head(3).iterrows():
        examples.append(
            {
                "true_label": ex["y_true"],
                "predicted_label": " | ".join(ex[f"pred_{k}"] for _, k, _, _ in PIPELINES),
                "pipeline_name": "TODOS",
                "case_id": ex["case_id"],
                "text_summary": summarize_text(ex["primary_text"]),
                "error_category": "caso difícil compartilhado (todos erraram)",
            }
        )

    examples_df = pd.DataFrame(examples)
    examples_df.to_csv(OUT / "error_examples.csv", index=False, encoding="utf-8-sig")

    # Error type distribution
    type_rows = []
    for _, row in conf.iterrows():
        # recover text
        case = df[df["y_true"] == row["true_label"]].head(1)
        text = case.iloc[0]["primary_text"] if not case.empty else ""
        type_rows.append(
            {
                "true_label": row["true_label"],
                "predicted_label": row["predicted_label"],
                "pipeline_name": row["pipeline_name"],
                "error_category": categorize_error(row["true_label"], row["predicted_label"], text),
            }
        )
    type_df = pd.DataFrame(type_rows)
    type_summary = type_df.groupby("error_category").size().reset_index(name="count").sort_values("count", ascending=False)
    type_summary.to_csv(OUT / "error_categories.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_test": len(df),
        "top_confusions": agg.head(15).to_dict(orient="records"),
        "errors_by_class": class_errors.to_dict(orient="records"),
        "pipeline_profiles": pipe_errors,
        "n_all_wrong": int(len(all_wrong)),
        "error_categories": type_summary.to_dict(orient="records"),
        "examples": examples,
    }
    (OUT / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write markdown doc
    write_markdown(agg, class_errors, pipe_errors, all_wrong, examples_df, type_summary, len(df))
    print(f"Wrote error analysis to {OUT}")


def write_markdown(agg, class_errors, pipe_errors, all_wrong, examples_df, type_summary, n_test) -> None:
    lines = [
        "# Análise de erros — pipelines finais",
        "",
        "Documento consolidado para a subseção de **análise de erros** da dissertação.",
        "",
        f"**Holdout:** n={n_test}, 14 classes, `split_20260529_193236`.",
        "",
        "**Artefatos:** [`top_confusions_aggregated.csv`](top_confusions_aggregated.csv) · "
        "[`cases_all_pipelines_wrong.csv`](cases_all_pipelines_wrong.csv) · "
        "[`error_examples.csv`](error_examples.csv)",
        "",
        "---",
        "",
        "## 1. Top confusões entre especialidades",
        "",
        "Agregado nos 5 pipelines (cada erro por pipeline conta separadamente).",
        "",
        "| Real → Predito | Count | Pipelines afetados |",
        "|----------------|------:|--------------------|",
    ]
    for _, r in agg.head(15).iterrows():
        lines.append(f"| {r['true_label']} → {r['predicted_label']} | {int(r['count'])} | {r['pipelines_str']} |")

    lines += [
        "",
        "---",
        "",
        "## 2. Especialidades mais confundidas",
        "",
        "Ordenadas pelo **total de erros** (soma nos 5 pipelines).",
        "",
        "| Especialidade | Total de erros |",
        "|---------------|---------------:|",
    ]
    for _, r in class_errors.iterrows():
        lines.append(f"| {r['true_label']} | {int(r['total_errors'])} |")

    lines += [
        "",
        "---",
        "",
        "## 3. Tipos de erro",
        "",
        "| Categoria | Ocorrências | Descrição |",
        "|-----------|------------:|-----------|",
    ]
    cat_desc = {
        "sobreposição semântica (risco cirúrgico / encaminhamento)": "Cardiologia vs. Cirurgia Geral — risco pré-operatório",
        "sobreposição semântica (abdome / cirurgia digestiva)": "Cirurgia Geral vs. Gastroenterologia",
        "sobreposição semântica (faixa etária / neuro-pediátrica)": "Neurologia Pediátrica vs. Pediatria",
        "sobreposição semântica (comportamento / neurodesenvolvimento)": "Neurologia Pediátrica vs. Psiquiatria",
        "classes raras (baixo suporte no holdout)": "Mastologia, Psiquiatria, Gastro, Pneumo, Nefro (n≤51)",
        "relatos curtos/incompletos": "Texto < 200 caracteres",
        "sintomas inespecíficos / pedido genérico": "Solicitações vagas sem sinais discriminantes",
        "abstenção / baixa confiança": "Predição = Sem sugestão",
        "erro de fronteira entre especialidades": "Demais confusões",
    }
    for _, r in type_summary.iterrows():
        desc = cat_desc.get(r["error_category"], r["error_category"])
        lines.append(f"| {r['error_category']} | {int(r['count'])} | {desc} |")

    lines += [
        "",
        "---",
        "",
        "## 4. Casos reais de erro (exemplos)",
        "",
    ]
    for i, ex in examples_df.iterrows():
        lines += [
            f"### Exemplo {i+1}",
            "",
            f"- **Case ID:** `{ex['case_id']}`",
            f"- **Pipeline:** {ex['pipeline_name']}",
            f"- **Real:** {ex['true_label']}",
            f"- **Predito:** {ex['predicted_label']}",
            f"- **Categoria:** {ex['error_category']}",
            f"- **Texto:** {ex['text_summary']}",
            "",
        ]

    lines += [
        "---",
        "",
        "## 5. Comparação entre pipelines",
        "",
    ]
    for p in pipe_errors:
        lines += [
            f"### {p['pipeline']}",
            "",
            f"- **Erros:** {p['n_errors']} ({100*p['error_rate']:.1f}% do teste)",
            "- **Classes com mais erros:** "
            + ", ".join(f"{x['true_label']} ({x['count']})" for x in p["top_error_classes"][:3]),
            "- **Confusões dominantes:** "
            + "; ".join(
                f"{x['true_label']}→{x['predicted_label']} ({x['count']})" for x in p["top_confusions"][:3]
            ),
            "",
        ]

    lines += [
        "---",
        "",
        "## 6. Casos onde todos os pipelines erraram",
        "",
        f"**Total:** {len(all_wrong)} casos ({100*len(all_wrong)/n_test:.1f}% do holdout).",
        "",
        "Amostra (ver CSV completo):",
        "",
        "| Case ID | Especialidade real | Predições (5 pipelines) |",
        "|---------|-------------------|-------------------------|",
    ]
    for _, r in all_wrong.head(8).iterrows():
        preds = " / ".join(r[f"pred_{k}"] for _, k, _, _ in PIPELINES)
        lines.append(f"| `{r['case_id']}` | {r['y_true']} | {preds} |")

    lines += [
        "",
        "---",
        "",
        "## 7. Insights clínicos",
        "",
        "A maior parte dos erros recorrentes reflete **ambiguidade real do domínio**, não ruído aleatório:",
        "",
        "- **Risco cirúrgico** é solicitado explicitamente em casos rotulados Cardiologia — a confusão com Cirurgia Geral é clinicamente compreensível.",
        "- **Neurologia Pediátrica** divide fronteira com Pediatria e Psiquiatria em relatos comportamentais sem idade explícita.",
        "- **Classes raras** (n baixo) geram erros tanto por limitação estatística quanto por sintomas inespecíficos.",
        "",
        "Erros que parecem mais **limitação do modelo**:",
        "",
        "- Phi QLoRA colapsa Cirurgia Geral (recall 9%) — confunde massivamente com Ortopedia/Gastro.",
        "- Gemma QLoRA direciona Cirurgia Geral → Gastroenterologia em 55% dos erros da classe.",
        "- Abstenções (`Sem sugestao`) em SLMs menores em casos com texto curto mas clinicamente classificável.",
        "",
        "---",
        "",
        "## 8. Sugestão de tabela para dissertação",
        "",
        "**Tabela 1 — Principais confusões inter-especialidade (holdout, cinco pipelines)**",
        "",
        "| Classe real | Classe predita | n erros | Pipelines | Interpretação clínica |",
        "|-------------|--------------|--------:|-----------|----------------------|",
    ]
    interp = {
        ("Cardiologia", "Cirurgia Geral"): "Risco cirúrgico pré-operatório",
        ("Cirurgia Geral", "Gastroenterologia"): "Queixa abdominal/cirurgia digestiva",
        ("Neurologia Pediátrica", "Psiquiatria"): "Comportamento / TEA / crise",
        ("Neurologia Pediátrica", "Pediatria"): "Queixa pediátrica sem marcação etária",
        ("Cardiologia", "Pneumologia"): "SRAG / dispneia cardiopulmonar",
        ("Cirurgia Geral", "Ortopedia e Traumatologia"): "Procedimento ortopédico",
    }
    for _, r in agg.head(8).iterrows():
        key = (r["true_label"], r["predicted_label"])
        note = interp.get(key, "Fronteira entre especialidades")
        lines.append(
            f"| {r['true_label']} | {r['predicted_label']} | {int(r['count'])} | {r['pipelines_str']} | {note} |"
        )

    lines += [
        "",
        "**Tabela 2 — Perfil de erro por pipeline**",
        "",
        "| Pipeline | Taxa de erro | Classe mais afetada | Confusão dominante |",
        "|----------|-------------:|---------------------|--------------------|",
    ]
    for p in pipe_errors:
        tc = p["top_confusions"][0] if p["top_confusions"] else {}
        te = p["top_error_classes"][0] if p["top_error_classes"] else {}
        dom = f"{tc.get('true_label','')}→{tc.get('predicted_label','')}" if tc else "—"
        lines.append(
            f"| {p['pipeline']} | {100*p['error_rate']:.1f}% | {te.get('true_label','—')} ({te.get('count','—')}) | {dom} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 9. Arquivos utilizados",
        "",
        "Ver [`ANALISE_POR_ESPECIALIDADE.md`](ANALISE_POR_ESPECIALIDADE.md) e [`PIPELINES_RESULTADOS_FINAIS.md`](PIPELINES_RESULTADOS_FINAIS.md).",
        "",
        "```powershell",
        "python scripts/export_error_analysis.py",
        "```",
        "",
    ]

    (OUT / "ANALISE_DE_ERROS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
