"""Gera tabelas: (1) metricas por especialidade Qwen+LoRA; (2) CPU vs GPU."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from teleconsultations.dataset import build_classification_table, load_internal
from teleconsultations.train_lora_hf import _temporal_split

EXP_DIR = _ROOT / "teleconsultations/processed/experiments/v2_latest_slm_lora"
PRED_FULL = EXP_DIR / "v2_lite_qwen25_3b_lora_full_predictions.csv"
CPU_GPU_METRICS = EXP_DIR / "v2_lite_qwen25_3b_lora_cpu_vs_gpu_metrics.json"


def _ovr_metrics(y_true: pd.Series, y_pred: pd.Series, positive: str) -> tuple[float, float, float]:
    yt = (y_true == positive).astype(int)
    yp = (y_pred == positive).astype(int)
    acc = float(accuracy_score(yt, yp))
    macro = float(f1_score(yt, yp, average="macro", zero_division=0))
    weighted = float(f1_score(yt, yp, average="weighted", zero_division=0))
    return acc, macro, weighted


def _train_test_counts(
    internal_csv: Path,
    min_label_count: int,
    test_size: float,
) -> tuple[pd.Series, pd.Series, int, int]:
    df = build_classification_table(
        load_internal(path=internal_csv),
        min_label_count=min_label_count,
    )
    train_df, test_df = _temporal_split(df, test_size=test_size)
    n_train = len(train_df)
    n_test = len(test_df)
    train_counts = train_df["specialty_label"].astype(str).value_counts()
    test_counts = test_df["specialty_label"].astype(str).value_counts()
    return train_counts, test_counts, n_train, n_test


def per_specialty_table(
    pred_csv: Path,
    internal_csv: Path,
    min_label_count: int,
    test_size: float,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    train_counts, test_counts, n_train_total, n_test_total = _train_test_counts(
        internal_csv, min_label_count, test_size
    )

    pred_df = pd.read_csv(pred_csv)
    yt = pred_df["y_true"].astype(str)
    yp = pred_df["y_pred"].astype(str)
    eval_labels = sorted(set(yt) | set(yp))
    rep = classification_report(
        yt, yp, labels=eval_labels, output_dict=True, zero_division=0
    )

    rows: list[dict[str, object]] = []
    for lab in eval_labels:
        block = rep.get(lab)
        if not isinstance(block, dict) or int(block["support"]) == 0:
            continue
        n_te = int(test_counts.get(lab, int(block["support"])))
        n_tr = int(train_counts.get(lab, 0))
        acc, macro, weighted = _ovr_metrics(yt, yp, lab)
        rows.append(
            {
                "especialidade": lab,
                "n_treino": n_tr,
                "n_teste": n_te,
                "pct_treino": 100.0 * n_tr / max(1, n_train_total),
                "pct_teste": 100.0 * n_te / max(1, n_test_total),
                "accuracy": acc,
                "macro_f1": macro,
                "weighted_f1": weighted,
                "f1_multiclasse": float(block["f1-score"]),
                "precisao": float(block["precision"]),
                "revocacao": float(block["recall"]),
            }
        )

    df = pd.DataFrame(rows)
    median_train = float(df["n_treino"].median()) if not df.empty else 0.0
    df["segmento_treino"] = df["n_treino"].apply(
        lambda x: "Alto volume no treino" if x >= median_train else "Baixo volume no treino"
    )
    # Dentro de cada segmento: n_teste decrescente; segmento alto antes do baixo.
    seg_order = {"Alto volume no treino": 0, "Baixo volume no treino": 1}
    df["_seg_ord"] = df["segmento_treino"].map(seg_order)
    df = df.sort_values(["_seg_ord", "n_teste", "n_treino"], ascending=[True, False, False]).drop(
        columns=["_seg_ord"]
    )

    global_metrics: dict[str, float | int] = {
        "accuracy": float(rep["accuracy"]),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "n_test": int(len(pred_df)),
        "n_train": int(n_train_total),
        "n_test_split": int(n_test_total),
        "median_n_treino": median_train,
    }
    return df, global_metrics


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def _confiabilidade(n_teste: int) -> str:
    if n_teste >= 20:
        return "Confiavel"
    if n_teste >= 5:
        return "Cautela"
    return "Insuficiente"


def build_leitura_table(df_spec: pd.DataFrame, pred_csv: Path) -> pd.DataFrame:
    """Tabela para banca: 17 especialidades no teste, metricas multiclasse."""
    pred_df = pd.read_csv(pred_csv)
    yt = pred_df["y_true"].astype(str)
    yp = pred_df["y_pred"].astype(str)

    rows: list[dict[str, object]] = []
    for _, r in df_spec.iterrows():
        lab = str(r["especialidade"])
        n_te = int((yt == lab).sum())
        rows.append(
            {
                "especialidade": lab,
                "n_treino": int(r["n_treino"]),
                "n_teste": n_te,
                "revocacao": float(r["revocacao"]),
                "precisao": float(r["precisao"]),
                "f1_multiclasse": float(r["f1_multiclasse"]),
                "confiabilidade": _confiabilidade(n_te),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("f1_multiclasse", ascending=False)
        .reset_index(drop=True)
    )


def _classes_sem_teste(
    internal_csv: Path, min_label_count: int, test_size: float
) -> list[tuple[str, int]]:
    train_counts, test_counts, _, _ = _train_test_counts(
        internal_csv, min_label_count, test_size
    )
    missing = []
    for lab, n_tr in train_counts.items():
        if int(test_counts.get(lab, 0)) == 0:
            missing.append((str(lab), int(n_tr)))
    return sorted(missing, key=lambda x: -x[1])


def _df_leitura_md(df: pd.DataFrame, g: dict[str, float | int], sem_teste: list[tuple[str, int]]) -> str:
    lines = [
        "# Qwen2.5-3B + LoRA — leitura por especialidade (multiclasse)",
        "",
        f"Split temporal: **{g['n_train']} treino** / **{g['n_test_split']} teste**. "
        f"Global: Macro-F1 **{g['macro_f1']:.3f}** (media dos F1 multiclasse das 17 classes no teste).",
        "",
        "**17 especialidades** com caso no teste (todas presentes no treino). "
        "Revocacao e precisao = matriz multiclasse. Confiabilidade: "
        "Insuficiente (n_teste&lt;5), Cautela (5-19), Confiavel (n≥20).",
        "",
        "Ordenacao: F1 multiclasse **decrescente**.",
        "",
        "| Especialidade | n treino | n teste | Revocacao | Precisao | F1 | Confiabilidade |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['especialidade']} | {int(r['n_treino'])} | {int(r['n_teste'])} | "
            f"{_fmt(r['revocacao'])} | {_fmt(r['precisao'])} | "
            f"{_fmt(r['f1_multiclasse'])} | {r['confiabilidade']} |"
        )
    if sem_teste:
        lines.extend(["", "**Sem casos no teste temporal (19 classes no protocolo):**", ""])
        for lab, n_tr in sem_teste:
            lines.append(f"- {lab} (n_treino={n_tr})")
    return "\n".join(lines) + "\n"


def _df_leitura_tex(df: pd.DataFrame, g: dict[str, float | int], sem_teste: list[tuple[str, int]]) -> str:
    body = "\n".join(
        f"{r['especialidade']} & {int(r['n_treino'])} & {int(r['n_teste'])} & "
        f"{_fmt(r['revocacao'])} & {_fmt(r['precisao'])} & "
        f"{_fmt(r['f1_multiclasse'])} & {r['confiabilidade']} \\\\"
        for _, r in df.iterrows()
    )
    nota = ""
    if sem_teste:
        labs = ", ".join(f"{a} ({n} tr)" for a, n in sem_teste)
        nota = f" Sem teste: {labs}."
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Qwen2.5-3B + LoRA: leitura por especialidade (metricas multiclasse, holdout temporal).}}
\\label{{tab:qwen-lora-leitura-especialidade}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{lrrrrrl}}
\\toprule
Especialidade & $n_{{tr}}$ & $n_{{te}}$ & Rev. & Prec. & F1 & Confiab. \\\\
\\midrule
{body}
\\midrule
\\multicolumn{{7}}{{l}}{{\\footnotesize 17 classes; F1 decrescente; global Macro-F1={_fmt(float(g['macro_f1']))}.{nota}}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def _select_stratified(df: pd.DataFrame, per_segment: int = 5) -> pd.DataFrame:
    """Top-N por n_teste em cada segmento de volume no treino (total 2*N linhas)."""
    parts: list[pd.DataFrame] = []
    for seg in ["Alto volume no treino", "Baixo volume no treino"]:
        block = df[df["segmento_treino"] == seg].sort_values("n_teste", ascending=False)
        parts.append(block.head(per_segment))
    return pd.concat(parts, ignore_index=True)


def _df_to_md(df: pd.DataFrame, g: dict[str, float | int], title: str, *, stratified: bool = False) -> str:
    med = g["median_n_treino"]
    alto = df[df["segmento_treino"].str.startswith("Alto")]
    baixo = df[df["segmento_treino"].str.startswith("Baixo")]
    lines = [
        f"# {title}",
        "",
        f"Split temporal (`test_size=0,2`): **{g['n_train']} treino** + **{g['n_test_split']} teste** "
        f"(predições avaliadas: n={g['n_test']}).",
        "",
        f"Global (teste): Acc. **{g['accuracy']:.3f}** | Macro-F1 **{g['macro_f1']:.3f}** | "
        f"W-F1 **{g['weighted_f1']:.3f}**",
        "",
    ]
    if stratified:
        lines.append(
            f"**Amostra estratificada ({len(df)} especialidades):** 5 com maior `n_teste` no bloco "
            f"de alto volume no treino (n_treino ≥ {med:.0f}) + 5 no bloco de baixo volume. "
            "Tabela completa (17 especialidades): `tabela_qwen_lora_por_especialidade.md`."
        )
    else:
        lines.append(
            f"**Segmentação:** mediana de `n_treino` = **{med:.0f}** casos. "
            f"Alto volume: {len(alto)} especialidades; baixo volume: {len(baixo)}. "
            "Ordenação por **n teste** (decrescente) em cada bloco."
        )
    lines.extend(
        [
            "Métricas por linha: one-vs-rest (Accuracy, Macro-F1, Weighted-F1).",
            "",
        ]
    )
    current_seg: str | None = None
    for _, r in df.iterrows():
        seg = str(r["segmento_treino"])
        if seg != current_seg:
            current_seg = seg
            lines.append("")
            if "Alto" in seg:
                lines.append(f"## {seg} (n_treino ≥ {med:.0f})")
            else:
                lines.append(f"## {seg} (n_treino < {med:.0f})")
            lines.append(
                "| Especialidade | n treino | n teste | Accuracy | Macro-F1 | Weighted-F1 |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
        lines.append(
            f"| {r['especialidade']} | {int(r['n_treino'])} | {int(r['n_teste'])} | "
            f"{_fmt(r['accuracy'])} | {_fmt(r['macro_f1'])} | {_fmt(r['weighted_f1'])} |"
        )

    if len(df) > 10:
        lines.extend(
            [
                "",
                "## Desproporção na plataforma (síntese)",
                "",
                f"- Maior volume no **treino** (bloco alto): "
                f"{alto.loc[alto['n_treino'].idxmax(), 'especialidade']} "
                f"({int(alto['n_treino'].max())} casos).",
                f"- Menor volume no **treino** (com teste): "
                f"{baixo.loc[baixo['n_treino'].idxmin(), 'especialidade']} "
                f"({int(baixo['n_treino'].min())} treino).",
                f"- Razão max/min no treino (especialidades no teste): "
                f"{df['n_treino'].max() / max(1, df['n_treino'].min()):.1f}×.",
            ]
        )
    return "\n".join(lines) + "\n"


def _df_to_md_ranked_macro(
    df: pd.DataFrame, g: dict[str, float | int], *, ascending: bool = True
) -> str:
    """Tabela única, todas as especialidades, ordenada por Macro-F1 (OVR)."""
    ranked = df.sort_values("macro_f1", ascending=ascending).reset_index(drop=True)
    direction = "crescente (piores primeiro)" if ascending else "decrescente"
    lines = [
        "# Qwen2.5-3B + LoRA — todas as especialidades por Macro-F1",
        "",
        f"Split: **{g['n_train']} treino** + **{g['n_test_split']} teste**. "
        f"Global: Acc. **{g['accuracy']:.3f}** | Macro-F1 **{g['macro_f1']:.3f}** | "
        f"W-F1 **{g['weighted_f1']:.3f}**",
        "",
        f"Ordenação: Macro-F1 one-vs-rest **{direction}**. "
        "Coluna **F1 (multiclasse)** = métrica na matriz global (costuma ser mais severa; "
        "ex.: Pediatria e Estomaterapia).",
        "",
        "| # | Especialidade | n treino | n teste | Accuracy | Macro-F1 | Weighted-F1 | F1 (multiclasse) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in ranked.iterrows():
        lines.append(
            f"| {i + 1} | {r['especialidade']} | {int(r['n_treino'])} | {int(r['n_teste'])} | "
            f"{_fmt(r['accuracy'])} | {_fmt(r['macro_f1'])} | {_fmt(r['weighted_f1'])} | "
            f"{_fmt(r['f1_multiclasse'])} |"
        )
    if ascending:
        lines.extend(
            [
                "",
                "**Leitura:** a amostra estratificada (top 5 por `n_teste` em cada bloco) "
                "puxa especialidades com OVR alto; o ranking completo mostra classes com "
                "Macro-F1 OVR baixo (ex. Pediatria) ou F1 multiclasse nulo (Estomaterapia).",
            ]
        )
    return "\n".join(lines) + "\n"


def _df_to_tex_ranked_macro(
    df: pd.DataFrame, g: dict[str, float | int], *, ascending: bool = True
) -> str:
    ranked = df.sort_values("macro_f1", ascending=ascending).reset_index(drop=True)
    rows = [
        f"{i + 1} & {r['especialidade']} & {int(r['n_treino'])} & {int(r['n_teste'])} & "
        f"{_fmt(r['accuracy'])} & {_fmt(r['macro_f1'])} & {_fmt(r['weighted_f1'])} & "
        f"{_fmt(r['f1_multiclasse'])} \\\\"
        for i, (_, r) in enumerate(ranked.iterrows())
    ]
    body = "\n".join(rows)
    cap = (
        "Qwen2.5-3B + LoRA: especialidades ordenadas por Macro-F1 (OVR, piores primeiro)."
        if ascending
        else "Qwen2.5-3B + LoRA: especialidades por Macro-F1 (OVR, decrescente)."
    )
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{{cap}}}
\\label{{tab:qwen-lora-por-macro-f1}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{3pt}}
\\begin{{tabular}}{{rlrrrrrr}}
\\toprule
 & Especialidade & $n_{{tr}}$ & $n_{{te}}$ & Acc. & Macro-F1 & W-F1 & F1 \\\\
\\midrule
{body}
\\midrule
\\multicolumn{{8}}{{l}}{{\\footnotesize Global Acc.={_fmt(float(g['accuracy']))}, Macro-F1={_fmt(float(g['macro_f1']))}, W-F1={_fmt(float(g['weighted_f1']))}. F1=multiclasse.}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def _df_to_tex(df: pd.DataFrame, g: dict[str, float | int], caption: str, label: str) -> str:
    med = g["median_n_treino"]
    parts: list[str] = []
    current_seg: str | None = None
    for _, r in df.iterrows():
        seg = str(r["segmento_treino"])
        if seg != current_seg:
            if parts:
                parts.append("\\midrule")
            current_seg = seg
            title = "Alto volume (treino)" if "Alto" in seg else "Baixo volume (treino)"
            parts.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
        parts.append(
            f"{r['especialidade']} & {int(r['n_treino'])} & {int(r['n_teste'])} & "
            f"{_fmt(r['accuracy'])} & {_fmt(r['macro_f1'])} & {_fmt(r['weighted_f1'])} \\\\"
        )
    body = "\n".join(parts)
    n_rows = len(df)
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\footnotesize
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lrrrrr}}
\\toprule
Especialidade & $n_{{tr}}$ & $n_{{te}}$ & Acc. & Macro-F1 & W-F1 \\\\
\\midrule
{body}
\\midrule
\\multicolumn{{6}}{{l}}{{\\footnotesize {n_rows} especialidades; split {g['n_train']}/{g['n_test_split']} (tr/te); mediana $n_{{tr}}$={med:.0f}; OVR por classe.}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def cpu_gpu_md(metrics_path: Path) -> str:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    cpu, gpu = data["cpu"], data["gpu"]
    lines = [
        "# Qwen2.5-3B + LoRA — CPU vs GPU",
        "",
        f"Experimento: `{metrics_path.name}` | `n_eval` = {cpu['n_eval']} (mesmo holdout)",
        "",
        "| Dispositivo | Accuracy | Macro-F1 | Weighted-F1 | Fallback | Latência p50 (ms) | Latência p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| CPU | {cpu['accuracy']:.3f} | {cpu['macro_f1']:.3f} | {cpu['weighted_f1']:.3f} | "
        f"{cpu['fallback_rate']:.3f} | {cpu['latency_p50_ms']:.0f} | {cpu['latency_p95_ms']:.0f} |",
        f"| GPU (CUDA) | {gpu['accuracy']:.3f} | {gpu['macro_f1']:.3f} | {gpu['weighted_f1']:.3f} | "
        f"{gpu['fallback_rate']:.3f} | {gpu['latency_p50_ms']:.0f} | {gpu['latency_p95_ms']:.0f} |",
        "",
        "**Leitura:** métricas de classificação muito próximas; GPU reduz latência em ~18× (p50).",
    ]
    return "\n".join(lines) + "\n"


def cpu_gpu_tex(metrics_path: Path) -> str:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    cpu, gpu = data["cpu"], data["gpu"]
    return f"""\\begin{{table}}[htbp]
\\centering
\\caption{{Qwen2.5-3B + LoRA: comparação CPU vs GPU ($n={cpu['n_eval']}$).}}
\\label{{tab:qwen-lora-cpu-gpu}}
\\footnotesize
\\begin{{tabular}}{{lrrrrrr}}
\\toprule
Dispositivo & Acc. & Macro-F1 & W-F1 & Fallback & $t_{{50}}$ (ms) & $t_{{95}}$ (ms) \\\\
\\midrule
CPU & {cpu['accuracy']:.3f} & {cpu['macro_f1']:.3f} & {cpu['weighted_f1']:.3f} & {cpu['fallback_rate']:.3f} & {cpu['latency_p50_ms']:.0f} & {cpu['latency_p95_ms']:.0f} \\\\
GPU & {gpu['accuracy']:.3f} & {gpu['macro_f1']:.3f} & {gpu['weighted_f1']:.3f} & {gpu['fallback_rate']:.3f} & {gpu['latency_p50_ms']:.0f} & {gpu['latency_p95_ms']:.0f} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--internal-csv",
        type=Path,
        default=_ROOT / "teleconsultations/internal/teleconsultations_internal.csv",
    )
    p.add_argument("--min-label-count", type=int, default=5)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--out-dir", type=Path, default=_ROOT / "docs")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df_spec, global_m = per_specialty_table(
        PRED_FULL, args.internal_csv, args.min_label_count, args.test_size
    )
    csv_out = args.out_dir / "tabela_qwen_lora_por_especialidade.csv"
    df_spec.to_csv(csv_out, index=False, encoding="utf-8")

    df_10 = _select_stratified(df_spec, per_segment=5)

    (args.out_dir / "tabela_qwen_lora_por_especialidade.md").write_text(
        _df_to_md(
            df_spec,
            global_m,
            "Qwen2.5-3B + LoRA — todas as especialidades no teste (completa)",
        ),
        encoding="utf-8",
    )
    (args.out_dir / "tabela_qwen_lora_por_especialidade.tex").write_text(
        _df_to_tex(
            df_spec,
            global_m,
            "Qwen2.5-3B + LoRA por especialidade (completa).",
            "tab:qwen-lora-por-especialidade-full",
        ),
        encoding="utf-8",
    )

    title_10 = (
        "Qwen2.5-3B + LoRA — 10 especialidades estratificadas "
        "(5 alto + 5 baixo volume no treino)"
    )
    (args.out_dir / "tabela_qwen_lora_por_especialidade_10.md").write_text(
        _df_to_md(df_10, global_m, title_10, stratified=True),
        encoding="utf-8",
    )
    (args.out_dir / "tabela_qwen_lora_por_especialidade_10.tex").write_text(
        _df_to_tex(
            df_10,
            global_m,
            "Qwen2.5-3B + LoRA: 10 especialidades estratificadas por volume no treino.",
            "tab:qwen-lora-por-especialidade",
        ),
        encoding="utf-8",
    )
    df_10.to_csv(args.out_dir / "tabela_qwen_lora_por_especialidade_10.csv", index=False, encoding="utf-8")

    df_ranked = df_spec.sort_values("macro_f1", ascending=True)
    df_ranked.to_csv(
        args.out_dir / "tabela_qwen_lora_por_especialidade_por_macro_f1.csv",
        index=False,
        encoding="utf-8",
    )
    (args.out_dir / "tabela_qwen_lora_por_especialidade_por_macro_f1.md").write_text(
        _df_to_md_ranked_macro(df_spec, global_m, ascending=True),
        encoding="utf-8",
    )
    (args.out_dir / "tabela_qwen_lora_por_especialidade_por_macro_f1.tex").write_text(
        _df_to_tex_ranked_macro(df_spec, global_m, ascending=True),
        encoding="utf-8",
    )

    sem_teste = _classes_sem_teste(args.internal_csv, args.min_label_count, args.test_size)
    df_leitura = build_leitura_table(df_spec, PRED_FULL)
    df_leitura.to_csv(
        args.out_dir / "tabela_qwen_lora_leitura_especialidade.csv",
        index=False,
        encoding="utf-8",
    )
    (args.out_dir / "tabela_qwen_lora_leitura_especialidade.md").write_text(
        _df_leitura_md(df_leitura, global_m, sem_teste),
        encoding="utf-8",
    )
    (args.out_dir / "tabela_qwen_lora_leitura_especialidade.tex").write_text(
        _df_leitura_tex(df_leitura, global_m, sem_teste),
        encoding="utf-8",
    )

    (args.out_dir / "tabela_qwen_lora_cpu_vs_gpu.md").write_text(
        cpu_gpu_md(CPU_GPU_METRICS), encoding="utf-8"
    )
    (args.out_dir / "tabela_qwen_lora_cpu_vs_gpu.tex").write_text(
        cpu_gpu_tex(CPU_GPU_METRICS), encoding="utf-8"
    )

    print(f"Wrote {csv_out} ({len(df_spec)} especialidades)")
    print(f"Wrote tabela_qwen_lora_por_especialidade_10.* ({len(df_10)} linhas estratificadas)")
    print("Wrote tabela_qwen_lora_por_especialidade_por_macro_f1.* (ordenada por Macro-F1 OVR)")
    print("Wrote tabela_qwen_lora_leitura_especialidade.* (multiclasse + confiabilidade)")
    print(f"n_train={global_m['n_train']} n_test={global_m['n_test_split']} mediana_n_treino={global_m['median_n_treino']}")


if __name__ == "__main__":
    main()
