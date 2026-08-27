"""
Analise por especialidade: LoRA vs base (mesmo holdout).

Gera CSV + Markdown com accuracy/F1 por classe e contagem de casos
em que LoRA acertou e base errou (e vice-versa).

Uso:
  python scripts/analyze_specialty_lora_vs_base.py --model gemma2_2b
  python scripts/analyze_specialty_lora_vs_base.py --model qwen25_3b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score

REPO = Path(__file__).resolve().parent.parent
LORA_DIR = REPO / "teleconsultations/processed/experiments/specialty_lora_random_holdout"
BASE_DIR = REPO / "teleconsultations/processed/experiments/specialty_base_random_holdout"
OUT_DIR = REPO / "docs"

MODELS = {
    "gemma2_2b": {
        "display": "Gemma 2-2B",
        "stem": "specialty_rh_gemma2_2b",
        "lora_suffix": "lora_full",
    },
    "qwen25_3b": {
        "display": "Qwen 2.5-3B",
        "stem": "specialty_rh_qwen25_3b",
        "lora_suffix": "lora_full",
    },
    "phi35_mini": {
        "display": "Phi 3.5-mini",
        "stem": "specialty_rh_phi35_mini",
        "lora_suffix": "lora_full",
    },
}


def _load_predictions(stem: str, *, lora: bool, lora_suffix: str, lora_tag: str | None) -> pd.DataFrame:
    if lora:
        if lora_tag:
            path = LORA_DIR / f"{stem}_{lora_tag}_predictions.csv"
        else:
            path = LORA_DIR / f"{stem}_{lora_suffix}_predictions.csv"
    else:
        path = BASE_DIR / f"{stem}_base_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8")


def _pair(base: pd.DataFrame, lora: pd.DataFrame) -> pd.DataFrame:
    if len(base) != len(lora):
        raise ValueError(f"Tamanhos diferentes: base={len(base)} lora={len(lora)}")
    out = pd.DataFrame(
        {
            "y_true": base["y_true"].astype(str),
            "y_pred_base": base["y_pred"].astype(str),
            "y_pred_lora": lora["y_pred"].astype(str),
        }
    )
    if "primary_text" in base.columns:
        out["primary_text"] = base["primary_text"].astype(str)
    return out


def _per_class_table(df: pd.DataFrame) -> pd.DataFrame:
    labels = sorted(df["y_true"].unique())
    rows: list[dict] = []
    for label in labels:
        sub = df[df["y_true"] == label]
        n = len(sub)
        acc_b = float((sub["y_pred_base"] == label).mean()) if n else 0.0
        acc_l = float((sub["y_pred_lora"] == label).mean()) if n else 0.0
        f1_b = float(
            f1_score(
                sub["y_true"] == label,
                sub["y_pred_base"] == label,
                zero_division=0,
            )
        )
        f1_l = float(
            f1_score(
                sub["y_true"] == label,
                sub["y_pred_lora"] == label,
                zero_division=0,
            )
        )
        lora_wins = int(((sub["y_pred_lora"] == label) & (sub["y_pred_base"] != label)).sum())
        base_wins = int(((sub["y_pred_base"] == label) & (sub["y_pred_lora"] != label)).sum())
        rows.append(
            {
                "specialty": label,
                "n_test": n,
                "accuracy_base": acc_b,
                "accuracy_lora": acc_l,
                "delta_accuracy_pp": 100.0 * (acc_l - acc_b),
                "f1_base": f1_b,
                "f1_lora": f1_l,
                "delta_f1": f1_l - f1_b,
                "lora_correct_base_wrong": lora_wins,
                "base_correct_lora_wrong": base_wins,
                "net_cases": lora_wins - base_wins,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("delta_accuracy_pp", ascending=False)


def _markdown(display: str, summary: dict, table: pd.DataFrame, lora_label: str) -> str:
    lines = [
        f"# {display} — LoRA vs base por especialidade",
        "",
        f"Holdout: 1315 casos, 14 classes. LoRA: `{lora_label}`.",
        "",
        "## Resumo global",
        "",
        f"| Métrica | Base | LoRA | Δ |",
        f"|---|---:|---:|---:|",
        f"| Accuracy | {summary['accuracy_base']:.1%} | {summary['accuracy_lora']:.1%} | "
        f"{summary['delta_accuracy_pp']:+.1f} pp |",
        f"| Macro-F1 | {summary['macro_f1_base']:.3f} | {summary['macro_f1_lora']:.3f} | "
        f"{summary['delta_macro_f1']:+.3f} |",
        f"| Fallback | {summary['fallback_base']:.1%} | {summary['fallback_lora']:.1%} | "
        f"{summary['delta_fallback_pp']:+.1f} pp |",
        f"| Latência p50 (ms) | {summary.get('latency_p50_base', '—')} | "
        f"{summary.get('latency_p50_lora', '—')} | — |",
        "",
        f"- Casos em que **LoRA acertou e base errou**: {summary['lora_wins_cases']}",
        f"- Casos em que **base acertou e LoRA errou**: {summary['base_wins_cases']}",
        "",
        "## Por especialidade (ordenado por Δ accuracy LoRA − base)",
        "",
        "| Especialidade | n | Acc. base | Acc. LoRA | Δ pp | F1 base | F1 LoRA | LoRA+ / Base+ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['specialty']} | {int(r['n_test'])} "
            f"| {r['accuracy_base']:.1%} | {r['accuracy_lora']:.1%} "
            f"| {r['delta_accuracy_pp']:+.1f} "
            f"| {r['f1_base']:.3f} | {r['f1_lora']:.3f} "
            f"| {int(r['lora_correct_base_wrong'])} / {int(r['base_correct_lora_wrong'])} |"
        )
    lines.extend(
        [
            "",
            "**LoRA+ / Base+**: contagem de casos da classe em que só LoRA ou só base acertou o rótulo.",
            "",
        ]
    )
    return "\n".join(lines)


def _load_metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS.keys()), default="gemma2_2b")
    parser.add_argument(
        "--lora-tag",
        type=str,
        default=None,
        help="Sufixo extra do artefato LoRA (ex: eval_only_reeval).",
    )
    args = parser.parse_args()

    spec = MODELS[args.model]
    stem = spec["stem"]
    lora_suffix = spec["lora_suffix"]
    lora_tag = args.lora_tag

    base_df = _load_predictions(stem, lora=False, lora_suffix=lora_suffix, lora_tag=None)
    lora_df = _load_predictions(stem, lora=True, lora_suffix=lora_suffix, lora_tag=lora_tag)
    paired = _pair(base_df, lora_df)
    table = _per_class_table(paired)

    rep_b = classification_report(
        paired["y_true"],
        paired["y_pred_base"],
        output_dict=True,
        zero_division=0,
    )
    rep_l = classification_report(
        paired["y_true"],
        paired["y_pred_lora"],
        output_dict=True,
        zero_division=0,
    )
    lora_wins = int(
        ((paired["y_pred_lora"] == paired["y_true"]) & (paired["y_pred_base"] != paired["y_true"])).sum()
    )
    base_wins = int(
        ((paired["y_pred_base"] == paired["y_true"]) & (paired["y_pred_lora"] != paired["y_true"])).sum()
    )
    fb_b = float((paired["y_pred_base"] == "Sem sugestao").mean())
    fb_l = float((paired["y_pred_lora"] == "Sem sugestao").mean())

    m_base = _load_metrics(BASE_DIR / f"{stem}_base_metrics.json")
    m_lora_path = (
        LORA_DIR / f"{stem}_{lora_tag}_metrics.json"
        if lora_tag
        else LORA_DIR / f"{stem}_{lora_suffix}_metrics.json"
    )
    m_lora = _load_metrics(m_lora_path)

    summary = {
        "accuracy_base": float(rep_b["accuracy"]),
        "accuracy_lora": float(rep_l["accuracy"]),
        "delta_accuracy_pp": 100.0 * (float(rep_l["accuracy"]) - float(rep_b["accuracy"])),
        "macro_f1_base": float(rep_b["macro avg"]["f1-score"]),
        "macro_f1_lora": float(rep_l["macro avg"]["f1-score"]),
        "delta_macro_f1": float(rep_l["macro avg"]["f1-score"]) - float(rep_b["macro avg"]["f1-score"]),
        "fallback_base": fb_b,
        "fallback_lora": fb_l,
        "delta_fallback_pp": 100.0 * (fb_l - fb_b),
        "lora_wins_cases": lora_wins,
        "base_wins_cases": base_wins,
        "latency_p50_base": m_base.get("latency_p50_ms") if m_base else None,
        "latency_p50_lora": m_lora.get("latency_p50_ms") if m_lora else None,
    }

    tag = args.model if not lora_tag else f"{args.model}_{lora_tag}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"analise_por_especialidade_{tag}.csv"
    md_path = OUT_DIR / f"analise_por_especialidade_{tag}.md"
    table.to_csv(csv_path, index=False, encoding="utf-8")
    lora_label = f"{stem}_{lora_tag}" if lora_tag else f"{stem}_{lora_suffix}"
    md_path.write_text(
        _markdown(spec["display"], summary, table, lora_label),
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(csv_path), "md": str(md_path), "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
