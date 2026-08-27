"""
Gera figuras finais (Opção A — suite E2E homogênea) para Resultados/Discussão.

Figuras:
  - fig_desempenho_latencia.{pdf,png}  — Macro-F1 × latência p50 E2E
  - fig_f1_especialidade_heatmap.{pdf,png} — F1 por especialidade × pipeline

NÃO altera arquivos .tex da dissertação.
NÃO reexecuta modelos nem recalcula predições.

Uso (raiz do repo):
  python scripts/analysis/export_dissertation_pipeline_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "teleconsultations" / "processed" / "experiments"

PATH_MACRO = EXP / "specialty_rf_random_holdout" / "tfidf_rf_final" / "pipelines_comparison.csv"
PATH_RF_PER_CLASS = EXP / "specialty_rf_random_holdout" / "tfidf_rf_final" / "per_class.csv"
PATH_F1_WIDE = EXP / "specialty_pipelines" / "f1_by_specialty_wide.csv"
PATH_LAT_AUG18 = EXP / "specialty_latency_final_20260818" / "latency_summary.csv"
PATH_LAT_GEMMA = EXP / "specialty_latency_gemma_eos_corrected_20260819" / "latency_summary.csv"

OUT_DIR = EXP / "specialty_pipelines" / "figures"

# Ordem da tabela da dissertação / ANALISE_POR_ESPECIALIDADE.md / f1_by_specialty_wide.csv
SPECIALTY_ORDER = [
    "Oftalmologia",
    "Dermatologia",
    "Ortopedia e Traumatologia",
    "Cardiologia",
    "Endocrinologia",
    "Nefrologia",
    "Pneumologia",
    "Neurologia Pediátrica",
    "Mastologia",
    "Neurologia Adulto",
    "Cirurgia Geral",
    "Psiquiatria",
    "Pediatria",
    "Gastroenterologia",
]

# Colunas SLM no wide CSV (RF vem de per_class.csv canônico)
SLM_COLS = {
    "Qwen2.5-7B baseline": "Qwen2.5-7B base",
    "Qwen2.5-3B + QLoRA": "Qwen2.5-3B + QLoRA",
    "Gemma-2-2B + QLoRA": "Gemma-2-2B + QLoRA",
    "Phi-3.5-mini + QLoRA": "Phi-3.5-mini + QLoRA",
}

HEATMAP_COL_ORDER = [
    "Qwen2.5-7B base",
    "Qwen2.5-3B + QLoRA",
    "Gemma-2-2B + QLoRA",
    "Phi-3.5-mini + QLoRA",
    "TF-IDF + Random Forest",
]


def _load_tradeoff_table() -> pd.DataFrame:
    macro = pd.read_csv(PATH_MACRO)
    lat = pd.read_csv(PATH_LAT_AUG18)
    gemma = pd.read_csv(PATH_LAT_GEMMA)

    lat_by_pipe = {str(r["pipeline"]): float(r["p50_ms"]) for _, r in lat.iterrows()}
    gemma_p50 = float(gemma.loc[0, "p50_ms"])

    # Map pipelines_comparison key → (display label, latency key)
    rows = [
        {
            "pipeline": "TF-IDF + Random Forest",
            "key": "tfidf_rf_final",
            "latency_source": "specialty_latency_final_20260818/rf",
            "latency_p50_ms": lat_by_pipe["rf"],
        },
        {
            "pipeline": "Qwen2.5-7B base",
            "key": "qwen25_7b",
            "latency_source": "specialty_latency_final_20260818/qwen7b",
            "latency_p50_ms": lat_by_pipe["qwen7b"],
        },
        {
            "pipeline": "Qwen2.5-3B + QLoRA",
            "key": "qwen25_3b_qlora",
            "latency_source": "specialty_latency_final_20260818/qwen3b_lora",
            "latency_p50_ms": lat_by_pipe["qwen3b_lora"],
        },
        {
            "pipeline": "Gemma-2-2B + QLoRA",
            "key": "gemma2_2b_qlora",
            "latency_source": "specialty_latency_gemma_eos_corrected_20260819",
            "latency_p50_ms": gemma_p50,
        },
        {
            "pipeline": "Phi-3.5-mini + QLoRA",
            "key": "phi35_mini_qlora",
            "latency_source": "specialty_latency_final_20260818/phi_lora",
            "latency_p50_ms": lat_by_pipe["phi_lora"],
        },
    ]

    key_to_f1 = {str(r["key"]): float(r["macro_f1"]) for _, r in macro.iterrows()}
    for r in rows:
        r["macro_f1"] = key_to_f1[r["key"]]
        r["macro_f1_source"] = "tfidf_rf_final/pipelines_comparison.csv"

    return pd.DataFrame(rows)


def _load_heatmap_matrix() -> pd.DataFrame:
    wide = pd.read_csv(PATH_F1_WIDE)
    rf = pd.read_csv(PATH_RF_PER_CLASS)

    missing = [s for s in SPECIALTY_ORDER if s not in set(wide["specialty"])]
    if missing:
        raise ValueError(f"Especialidades ausentes no wide CSV: {missing}")

    wide = wide.set_index("specialty").loc[SPECIALTY_ORDER]
    rf_map = {str(r["specialty"]): float(r["f1"]) for _, r in rf.iterrows()}

    data = {}
    for src_col, display in SLM_COLS.items():
        data[display] = [float(wide.loc[s, src_col]) for s in SPECIALTY_ORDER]
    data["TF-IDF + Random Forest"] = [rf_map[s] for s in SPECIALTY_ORDER]

    mat = pd.DataFrame(data, index=SPECIALTY_ORDER)
    mat = mat[HEATMAP_COL_ORDER]
    return mat


def plot_tradeoff(df: pd.DataFrame, out_dir: Path) -> None:
    """Scatter Macro-F1 × latência p50 E2E (estilo dissertação / A4)."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # ~0.9\\textwidth em A4 (largura útil ≈ 15–16 cm)
    fig, ax = plt.subplots(figsize=(6.8, 4.4))

    colors = {
        "TF-IDF + Random Forest": "#1b4f72",
        "Qwen2.5-7B base": "#117a65",
        "Qwen2.5-3B + QLoRA": "#b9770e",
        "Gemma-2-2B + QLoRA": "#6c3483",
        "Phi-3.5-mini + QLoRA": "#922b21",
    }
    markers = {
        "TF-IDF + Random Forest": "s",
        "Qwen2.5-7B base": "o",
        "Qwen2.5-3B + QLoRA": "D",
        "Gemma-2-2B + QLoRA": "^",
        "Phi-3.5-mini + QLoRA": "v",
    }
    # Rótulos compactos (nomenclatura completa na caption)
    short_labels = {
        "TF-IDF + Random Forest": "TF-IDF + RF",
        "Qwen2.5-7B base": "Qwen2.5-7B",
        "Qwen2.5-3B + QLoRA": "Qwen2.5-3B + QLoRA",
        "Gemma-2-2B + QLoRA": "Gemma-2-2B + QLoRA",
        "Phi-3.5-mini + QLoRA": "Phi-3.5-mini + QLoRA",
    }
    # Offset em pontos tipográficos — proximidade ao marcador; guia só se necessário
    # (dx, dy, ha, va, use_guide)
    label_layout = {
        "TF-IDF + Random Forest": (9, 8, "left", "bottom", False),
        "Qwen2.5-7B base": (9, 8, "left", "bottom", False),
        "Qwen2.5-3B + QLoRA": (10, 8, "left", "bottom", False),
        "Gemma-2-2B + QLoRA": (0, -12, "center", "top", False),
        "Phi-3.5-mini + QLoRA": (9, -13, "left", "top", False),
    }

    for _, r in df.iterrows():
        name = str(r["pipeline"])
        x, y = float(r["latency_p50_ms"]), float(r["macro_f1"])
        ax.scatter(
            x,
            y,
            s=100,
            c=colors[name],
            marker=markers[name],
            zorder=3,
            edgecolors="white",
            linewidths=0.7,
        )
        dx, dy, ha, va, use_guide = label_layout[name]
        ann_kwargs: dict = {
            "xy": (x, y),
            "xytext": (dx, dy),
            "textcoords": "offset points",
            "fontsize": 10,
            "color": "#1a1a1a",
            "ha": ha,
            "va": va,
            "clip_on": False,
        }
        if use_guide:
            ann_kwargs["arrowprops"] = dict(
                arrowstyle="-",
                color="#aaaaaa",
                lw=0.55,
                shrinkA=0,
                shrinkB=3,
            )
        ax.annotate(short_labels[name], **ann_kwargs)

    ax.set_xscale("log")
    ax.set_xlabel("Latência p50 E2E (ms)")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Desempenho preditivo versus latência E2E")
    ax.set_ylim(0.51, 0.71)
    ax.set_xlim(35, 4500)
    ax.grid(True, which="major", linestyle=":", linewidth=0.55, alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.35, alpha=0.35)
    ax.minorticks_on()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    # Preservar versão anterior uma vez, se ainda não existir backup
    prev_pdf = out_dir / "fig_desempenho_latencia_previous.pdf"
    prev_png = out_dir / "fig_desempenho_latencia_previous.png"
    cur_pdf = out_dir / "fig_desempenho_latencia.pdf"
    cur_png = out_dir / "fig_desempenho_latencia.png"
    if cur_pdf.is_file() and not prev_pdf.is_file():
        prev_pdf.write_bytes(cur_pdf.read_bytes())
    if cur_png.is_file() and not prev_png.is_file():
        prev_png.write_bytes(cur_png.read_bytes())

    refined_pdf = out_dir / "fig_desempenho_latencia_refined.pdf"
    refined_png = out_dir / "fig_desempenho_latencia_refined.png"
    fig.savefig(refined_pdf, bbox_inches="tight")
    fig.savefig(refined_png, bbox_inches="tight")
    # Manter nomes canônicos alinhados à versão refinada
    fig.savefig(cur_pdf, bbox_inches="tight")
    fig.savefig(cur_png, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(mat: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    sns.heatmap(
        mat,
        ax=ax,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "F1", "shrink": 0.85},
        annot_kws={"size": 8},
    )
    ax.set_xlabel("Pipeline")
    ax.set_ylabel("Especialidade")
    ax.set_title("F1 por especialidade × pipeline (holdout final, n=1.315)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_f1_especialidade_heatmap.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_f1_especialidade_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def write_report(df_trade: pd.DataFrame, mat: pd.DataFrame, out_dir: Path) -> None:
    report = {
        "policy": "Opção A — Suite E2E homogênea",
        "notes": [
            "Latência: specialty_latency_final_20260818 para RF, Qwen7B, Qwen3B QLoRA, Phi QLoRA.",
            "Latência Gemma: specialty_latency_gemma_eos_corrected_20260819 (NÃO usar gemma_lora Aug-18).",
            "Macro-F1: tfidf_rf_final/pipelines_comparison.csv (RF canônico texto-only).",
            "Heatmap RF: tfidf_rf_final/per_class.csv (NÃO a coluna RF histórica de f1_by_specialty_wide.csv).",
            "Heatmap SLMs: colunas SLM de specialty_pipelines/f1_by_specialty_wide.csv.",
            "Não utilizar latency_p50_ms dos metrics.json do holdout original.",
            "Eixo X do scatter em escala log10 (somente visualização).",
            "Figura de trade-off NÃO representa eficiência intrínseca das arquiteturas.",
        ],
        "sources": {
            "macro_f1": str(PATH_MACRO.relative_to(REPO)).replace("\\", "/"),
            "latency_aug18": str(PATH_LAT_AUG18.relative_to(REPO)).replace("\\", "/"),
            "latency_gemma_eos": str(PATH_LAT_GEMMA.relative_to(REPO)).replace("\\", "/"),
            "f1_slm_wide": str(PATH_F1_WIDE.relative_to(REPO)).replace("\\", "/"),
            "f1_rf_per_class": str(PATH_RF_PER_CLASS.relative_to(REPO)).replace("\\", "/"),
        },
        "figure_1_tradeoff": {
            "files": [
                "fig_desempenho_latencia.pdf",
                "fig_desempenho_latencia.png",
            ],
            "x": "latency_p50_ms (E2E, ms); escala log10",
            "y": "macro_f1 (adimensional, holdout n=1315)",
            "unit_of_analysis": "pipeline (configuração experimental completa)",
            "n_latency_per_pipeline": 1315,
            "warmup_excluded": True,
            "transformations": [
                "arredondamento de exibição nas anotações implícito via flutuantes brutos plotados",
                "eixo X em log10",
            ],
            "values": df_trade[
                ["pipeline", "macro_f1", "latency_p50_ms", "latency_source", "macro_f1_source"]
            ].to_dict(orient="records"),
        },
        "figure_2_heatmap": {
            "files": [
                "fig_f1_especialidade_heatmap.pdf",
                "fig_f1_especialidade_heatmap.png",
            ],
            "rows": "14 especialidades (ordem da tabela da dissertação / f1_by_specialty_wide.csv)",
            "columns": HEATMAP_COL_ORDER,
            "cell_unit": "F1 por classe (adimensional)",
            "display_rounding": "3 casas decimais nas células",
            "transformations": [
                "substituição da coluna RF do wide CSV pela coluna f1 de tfidf_rf_final/per_class.csv",
                "nenhuma renormalização; valores brutos do artefato",
            ],
            "matrix": {
                spec: {col: float(mat.loc[spec, col]) for col in mat.columns}
                for spec in mat.index
            },
        },
    }

    # Markdown legível
    lines = [
        "# Relatório de proveniência — figuras finais (Opção A)",
        "",
        "## Política",
        "",
        "Suite E2E homogênea (`specialty_latency_final_20260818`), com Gemma-2-2B + QLoRA",
        "substituído por `specialty_latency_gemma_eos_corrected_20260819`.",
        "",
        "Não foram usados `latency_p50_ms` dos `metrics.json` do holdout original,",
        "nem a execução Gemma Aug-18 com EOS inadequado.",
        "",
        "## Arquivos-fonte",
        "",
    ]
    for k, v in report["sources"].items():
        lines.append(f"- **{k}:** `{v}`")
    lines += [
        "",
        "## Figura 1 — Macro-F1 × latência p50 E2E",
        "",
        "| Pipeline | Macro-F1 | Latência p50 (ms) | Fonte latência |",
        "|----------|---------:|------------------:|----------------|",
    ]
    for r in report["figure_1_tradeoff"]["values"]:
        lines.append(
            f"| {r['pipeline']} | {r['macro_f1']:.6f} | {r['latency_p50_ms']:.6f} | `{r['latency_source']}` |"
        )
    lines += [
        "",
        "**Dimensões/unidades:** X = ms (log10); Y = Macro-F1 (adimensional).",
        "**Transformações:** escala log10 no eixo X; demais valores sem recálculo.",
        "**Ressalva:** configurações experimentais distintas (runtime/quantização/adapters);",
        "não interpretar como eficiência intrínseca das arquiteturas.",
        "",
        "## Figura 2 — Heatmap F1 por especialidade × pipeline",
        "",
        f"**Ordem das especialidades:** {', '.join(SPECIALTY_ORDER)}",
        "",
        f"**Colunas:** {', '.join(HEATMAP_COL_ORDER)}",
        "",
        "**Transformação:** RF = `tfidf_rf_final/per_class.csv` (f1); SLMs = wide CSV.",
        "A coluna RF histórica em `f1_by_specialty_wide.csv` **não** foi usada.",
        "",
        "| Especialidade | " + " | ".join(HEATMAP_COL_ORDER) + " |",
        "|---|" + "|".join(["---:" for _ in HEATMAP_COL_ORDER]) + "|",
    ]
    for spec in SPECIALTY_ORDER:
        vals = " | ".join(f"{mat.loc[spec, c]:.3f}" for c in HEATMAP_COL_ORDER)
        lines.append(f"| {spec} | {vals} |")

    lines += [
        "",
        "## Saídas",
        "",
        f"- `{out_dir.relative_to(REPO).as_posix()}/fig_desempenho_latencia.pdf`",
        f"- `{out_dir.relative_to(REPO).as_posix()}/fig_desempenho_latencia.png`",
        f"- `{out_dir.relative_to(REPO).as_posix()}/fig_f1_especialidade_heatmap.pdf`",
        f"- `{out_dir.relative_to(REPO).as_posix()}/fig_f1_especialidade_heatmap.png`",
        f"- `{out_dir.relative_to(REPO).as_posix()}/FIGURAS_PROVENIENCIA.md`",
        f"- `{out_dir.relative_to(REPO).as_posix()}/FIGURAS_PROVENIENCIA.json`",
        "",
    ]

    (out_dir / "FIGURAS_PROVENIENCIA.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "FIGURAS_PROVENIENCIA.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # CSV tabular dos pontos do scatter
    df_trade.to_csv(out_dir / "fig_desempenho_latencia_values.csv", index=False, encoding="utf-8")
    mat.to_csv(out_dir / "fig_f1_especialidade_heatmap_values.csv", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_trade = _load_tradeoff_table()
    mat = _load_heatmap_matrix()

    # Sanity: 14×5
    assert mat.shape == (14, 5), mat.shape
    assert len(df_trade) == 5

    plot_tradeoff(df_trade, OUT_DIR)
    plot_heatmap(mat, OUT_DIR)
    write_report(df_trade, mat, OUT_DIR)

    print("OK — figuras geradas em", OUT_DIR)
    print(df_trade[["pipeline", "macro_f1", "latency_p50_ms"]].to_string(index=False))


if __name__ == "__main__":
    main()
