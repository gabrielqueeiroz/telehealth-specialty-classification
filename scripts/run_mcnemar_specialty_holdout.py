"""McNemar pareado no holdout de especialidade (n=1.315, 14 classes).

Quatro grupos de comparação (dissertação):
  G1 — base vs QLoRA (mesmo modelo)
  G2 — Qwen2.5-7B baseline vs TF-IDF+RF
  G3 — melhor QLoRA vs Qwen2.5-7B baseline
  G4 — melhor QLoRA vs TF-IDF+RF

Saídas em teleconsultations/processed/experiments/specialty_pipelines/
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "teleconsultations/processed/experiments"
OUT = EXP / "specialty_pipelines"
COHORT_TEST = EXP / "cohort_random_holdout/split_20260529_193236/cohort_test.csv"
AGGREGATE = OUT / "pipelines_final_aggregate.csv"

FALLBACK = {"", "Sem sugestao", "sem sugestao", "nan"}

PREDICTIONS: dict[str, tuple[Path, str]] = {
    "tfidf_rf": (EXP / "specialty_rf_random_holdout/specialty_rh_tfidf_rf_predictions.csv", "y_pred_model"),
    "qwen25_7b": (
        EXP / "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv",
        "y_pred",
    ),
    "qwen25_3b_base": (
        EXP / "specialty_base_random_holdout/specialty_rh_qwen25_3b_base_predictions.csv",
        "y_pred",
    ),
    "qwen25_3b_qlora": (
        EXP / "specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_predictions.csv",
        "y_pred",
    ),
    "gemma2_2b_base": (
        EXP / "specialty_base_random_holdout/specialty_rh_gemma2_2b_base_predictions.csv",
        "y_pred",
    ),
    "gemma2_2b_qlora": (
        EXP / "specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_predictions.csv",
        "y_pred",
    ),
    "phi35_mini_base": (
        EXP / "specialty_base_random_holdout/specialty_rh_phi35_mini_base_predictions.csv",
        "y_pred",
    ),
    "phi35_mini_qlora": (
        EXP / "specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_predictions.csv",
        "y_pred",
    ),
}

QLORA_PAIRS = [
    ("qwen25_3b_base", "qwen25_3b_qlora", "Qwen2.5-3B"),
    ("gemma2_2b_base", "gemma2_2b_qlora", "Gemma-2-2B"),
    ("phi35_mini_base", "phi35_mini_qlora", "Phi-3.5-mini"),
]

QLORA_KEYS = ("qwen25_3b_qlora", "gemma2_2b_qlora", "phi35_mini_qlora")

DISPLAY = {
    "tfidf_rf": "TF-IDF + Random Forest",
    "qwen25_7b": "Qwen2.5-7B-Instruct (baseline GGUF)",
    "qwen25_3b_base": "Qwen2.5-3B-Instruct (base)",
    "qwen25_3b_qlora": "Qwen2.5-3B + QLoRA",
    "gemma2_2b_base": "Gemma-2-2B-Instruct (base)",
    "gemma2_2b_qlora": "Gemma-2-2B + QLoRA",
    "phi35_mini_base": "Phi-3.5-mini-instruct (base)",
    "phi35_mini_qlora": "Phi-3.5-mini + QLoRA",
}


@dataclass(frozen=True)
class McNemarResult:
    group_id: str
    group_label: str
    model_a_key: str
    model_b_key: str
    model_a_label: str
    model_b_label: str
    n: int
    both_correct: int
    a_only: int
    b_only: int
    both_wrong: int
    accuracy_a: float
    accuracy_b: float
    chi2: float
    p_value: float
    p_bonferroni: float
    significant_nominal: bool
    significant_bonferroni: bool
    better_model: str
    note: str = ""


def load_correctness() -> pd.DataFrame:
    cohort = pd.read_csv(COHORT_TEST, encoding="utf-8")
    y_true = cohort["specialty_label"]
    out = pd.DataFrame({"case_id": cohort["case_id"], "y_true": y_true})

    for key, (path, col) in PREDICTIONS.items():
        pred = pd.read_csv(path, encoding="utf-8")
        if len(pred) != len(out):
            raise ValueError(f"Row mismatch for {key}: {len(pred)} vs {len(out)}")
        if not (pred["y_true"].tolist() == y_true.tolist()):
            raise ValueError(f"y_true order mismatch for {key}")
        y_pred = pred[col].astype(str).str.strip()
        y_pred = y_pred.where(~y_pred.isin(FALLBACK), "Sem sugestao")
        out[f"correct_{key}"] = y_true.values == y_pred.values

    return out


def mcnemar_test(correct_a: pd.Series, correct_b: pd.Series) -> tuple[int, int, int, int, float, float]:
    """2x2 McNemar with continuity correction. Returns (a, b, c, d, chi2, p)."""
    a = int((correct_a & correct_b).sum())
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    d = int((~correct_a & ~correct_b).sum())

    if b + c == 0:
        return a, b, c, d, 0.0, 1.0

    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = float(chi2.sf(stat, df=1))
    return a, b, c, d, float(stat), p


def pick_best_qlora() -> tuple[str, float]:
    agg = pd.read_csv(AGGREGATE)
    qlora = agg[agg["pipeline_key"].isin(QLORA_KEYS)].copy()
    if qlora.empty:
        raise ValueError("No QLoRA rows in pipelines_final_aggregate.csv")
    best = qlora.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
    return str(best["pipeline_key"]), float(best["macro_f1"])


def run_pair(
    df: pd.DataFrame,
    group_id: str,
    group_label: str,
    key_a: str,
    key_b: str,
    alpha: float,
    n_tests_in_group: int,
    note: str = "",
) -> McNemarResult:
    ca = df[f"correct_{key_a}"]
    cb = df[f"correct_{key_b}"]
    a, b, c, d, chi2_val, p = mcnemar_test(ca, cb)
    p_adj = min(p * n_tests_in_group, 1.0)

    acc_a = float(ca.mean())
    acc_b = float(cb.mean())
    if acc_a > acc_b:
        better = DISPLAY[key_a]
    elif acc_b > acc_a:
        better = DISPLAY[key_b]
    else:
        better = "empate"

    return McNemarResult(
        group_id=group_id,
        group_label=group_label,
        model_a_key=key_a,
        model_b_key=key_b,
        model_a_label=DISPLAY[key_a],
        model_b_label=DISPLAY[key_b],
        n=len(df),
        both_correct=a,
        a_only=b,
        b_only=c,
        both_wrong=d,
        accuracy_a=acc_a,
        accuracy_b=acc_b,
        chi2=chi2_val,
        p_value=p,
        p_bonferroni=p_adj,
        significant_nominal=p < alpha,
        significant_bonferroni=p_adj < alpha,
        better_model=better,
        note=note,
    )


def build_groups(best_qlora_key: str) -> list[tuple[str, str, str, str, str, int, str]]:
    """group_id, label, key_a, key_b, note, n_tests, extra_note"""
    g1_n = len(QLORA_PAIRS)
    return [
        *[
            (
                "G1",
                "Impacto do QLoRA (base vs fine-tuned)",
                base,
                qlora,
                family,
                g1_n,
                "",
            )
            for base, qlora, family in QLORA_PAIRS
        ],
        (
            "G2",
            "SLM de referência vs baseline clássico",
            "qwen25_7b",
            "tfidf_rf",
            "Qwen2.5-7B vs TF-IDF+RF",
            1,
            "",
        ),
        (
            "G3",
            "Melhor QLoRA vs Qwen2.5-7B baseline",
            best_qlora_key,
            "qwen25_7b",
            f"Melhor QLoRA = {DISPLAY[best_qlora_key]} (maior macro-F1 no holdout)",
            1,
            "Seleção do melhor QLoRA por macro-F1 pré-especificada no holdout.",
        ),
        (
            "G4",
            "Melhor QLoRA vs baseline clássico",
            best_qlora_key,
            "tfidf_rf",
            f"Melhor QLoRA = {DISPLAY[best_qlora_key]}",
            1,
            "",
        ),
    ]


def results_to_frame(results: list[McNemarResult]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in results])


def write_markdown(results: list[McNemarResult], best_qlora_key: str, best_macro_f1: float, path: Path) -> None:
  lines = [
    "# Testes de McNemar — holdout de especialidade",
    "",
    "**Coorte:** `split_20260529_193236` · **n = 1.315** · **14 classes**",
    "",
    "Comparação pareada por acerto/erro (predição vs. rótulo humano). "
    "McNemar com correção de continuidade. "
    "Bonferroni aplicado **dentro de cada grupo** (α = 0,05).",
    "",
    f"**Melhor QLoRA (G3/G4):** {DISPLAY[best_qlora_key]} (macro-F1 = {best_macro_f1:.3f} no holdout).",
    "",
    "---",
    "",
  ]

  current_group = None
  for r in results:
    if r.group_id != current_group:
      current_group = r.group_id
      lines.extend([f"## {r.group_id} — {r.group_label}", ""])

    lines.extend(
      [
        f"### {r.model_a_label} vs. {r.model_b_label}",
        "",
        f"| Métrica | {r.model_a_label} | {r.model_b_label} |",
        "|---------|------------------:|------------------:|",
        f"| Accuracy | {r.accuracy_a:.1%} | {r.accuracy_b:.1%} |",
        "",
        "| Célula | n | Interpretação |",
        "|--------|--:|---------------|",
        f"| Ambos corretos | {r.both_correct} | — |",
        f"| Só A correto | {r.a_only} | discordante |",
        f"| Só B correto | {r.b_only} | discordante |",
        f"| Ambos errados | {r.both_wrong} | — |",
        "",
        f"- χ² = {r.chi2:.3f}",
        f"- p = {r.p_value:.4g}",
        f"- p (Bonferroni no grupo) = {r.p_bonferroni:.4g}",
        f"- Significativo (α=0,05): {'sim' if r.significant_nominal else 'não'}",
        f"- Significativo (Bonferroni): {'sim' if r.significant_bonferroni else 'não'}",
        f"- Melhor accuracy: **{r.better_model}**",
      ]
    )
    if r.note:
      lines.append(f"- Nota: {r.note}")
    lines.append("")

  path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="McNemar pareado — holdout especialidade")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()

    df = load_correctness()
    best_qlora_key, best_macro_f1 = pick_best_qlora()

    results: list[McNemarResult] = []
    for group_id, label, key_a, key_b, _family_or_note, n_tests, extra in build_groups(best_qlora_key):
        note = extra
        if group_id == "G1":
            note = f"Par {key_a} → {key_b}. Bonferroni: {n_tests} testes."
        results.append(
            run_pair(df, group_id, label, key_a, key_b, args.alpha, n_tests, note=note)
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = results_to_frame(results)
    csv_path = args.out_dir / "mcnemar_holdout_results.csv"
    json_path = args.out_dir / "mcnemar_holdout_results.json"
    md_path = args.out_dir / "MCNEMAR_HOLDOUT.md"

    frame.to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "cohort_split_id": "split_20260529_193236",
                "n_eval": len(df),
                "alpha": args.alpha,
                "best_qlora_key": best_qlora_key,
                "best_qlora_macro_f1": best_macro_f1,
                "results": frame.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_markdown(results, best_qlora_key, best_macro_f1, md_path)

    print(f"Melhor QLoRA: {DISPLAY[best_qlora_key]} (macro-F1={best_macro_f1:.3f})")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    for r in results:
        sig = "*" if r.significant_bonferroni else ""
        print(
            f"  [{r.group_id}] {r.model_a_label} vs {r.model_b_label}: "
            f"p={r.p_value:.4g} p_adj={r.p_bonferroni:.4g}{sig}"
        )


if __name__ == "__main__":
    main()
