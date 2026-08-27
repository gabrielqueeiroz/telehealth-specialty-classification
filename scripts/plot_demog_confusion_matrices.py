"""Gera heatmaps legíveis das matrizes de confusão (4 variantes demog)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "teleconsultations/processed/experiments/specialty_demog_comparison"
FIG_DIR = OUT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Abreviações para eixos legíveis
SHORT = {
    "Cardiologia": "Cardio",
    "Cirurgia Geral": "Cir Geral",
    "Dermatologia": "Derma",
    "Endocrinologia": "Endocr",
    "Gastroenterologia": "Gastro",
    "Mastologia": "Masto",
    "Nefrologia": "Nefro",
    "Neurologia Adulto": "Neur Ad",
    "Neurologia Pediátrica": "Neur Ped",
    "Oftalmologia": "Oftal",
    "Ortopedia e Traumatologia": "Ortop",
    "Pediatria": "Ped",
    "Pneumologia": "Pneumo",
    "Psiquiatria": "Psiq",
}

MATRICES = [
    ("Qwen3B_sem_demog", "Qwen 2.5-3B QLoRA — sem demografia"),
    ("Qwen3B_com_demog", "Qwen 2.5-3B QLoRA — com demografia"),
    ("RF_sem_demog", "TF-IDF + RF — sem demog (texto + CIAP)"),
    ("RF_com_demog", "TF-IDF + RF — com demog (texto + idade/sexo)"),
]


def _load_cm(key: str) -> pd.DataFrame:
    path = OUT / f"confusion_matrix_{key}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Execute build_demog_comparison_tables.py primeiro: {path}")
    cm = pd.read_csv(path, index_col=0)
    cm.index = [SHORT.get(str(i), str(i)) for i in cm.index]
    cm.columns = [SHORT.get(str(c), str(c)) for c in cm.columns]
    return cm


def _plot_heatmap(
    cm: pd.DataFrame,
    title: str,
    out_path: Path,
    *,
    normalize: str | None = "true",
) -> None:
    data = cm.astype(float)
    if normalize == "true":
        row_sum = data.sum(axis=1).replace(0, np.nan)
        plot_data = data.div(row_sum, axis=0) * 100
        fmt = ".0f"
        cbar_label = "% por linha (recall da classe verdadeira)"
        vmax = 100
        cmap = "YlGnBu"
    else:
        plot_data = data
        fmt = "d"
        cbar_label = "Número de casos"
        vmax = None
        cmap = "Blues"

    n = len(cm)
    fig_w = max(12, n * 0.85)
    fig_h = max(10, n * 0.75)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    annot = np.empty(plot_data.shape, dtype=object)
    for i in range(plot_data.shape[0]):
        for j in range(plot_data.shape[1]):
            v = plot_data.iloc[i, j]
            if normalize == "true":
                raw = int(data.iloc[i, j])
                if raw == 0:
                    annot[i, j] = ""
                elif i == j:
                    annot[i, j] = f"{v:.0f}%\n({raw})"
                elif v >= 8:
                    annot[i, j] = f"{v:.0f}%\n({raw})"
                else:
                    annot[i, j] = ""
            else:
                raw = int(v)
                annot[i, j] = str(raw) if raw > 0 else ""

    sns.heatmap(
        plot_data,
        annot=annot,
        fmt="",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": cbar_label, "shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Classe predita", fontsize=11)
    ax.set_ylabel("Classe verdadeira", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_combined(normalize: str | None) -> Path:
    suffix = "normalizado" if normalize == "true" else "contagens"
    fig, axes = plt.subplots(2, 2, figsize=(22, 18))
    axes = axes.flatten()

    for ax, (key, title) in zip(axes, MATRICES):
        cm = _load_cm(key)
        data = cm.astype(float)
        if normalize == "true":
            row_sum = data.sum(axis=1).replace(0, np.nan)
            plot_data = data.div(row_sum, axis=0) * 100
            vmax = 100
            cmap = "YlGnBu"
            cbar_label = "% linha"
        else:
            plot_data = data
            vmax = None
            cmap = "Blues"
            cbar_label = "n"

        sns.heatmap(
            plot_data,
            annot=False,
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            square=True,
            linewidths=0.3,
            linecolor="gray",
            cbar_kws={"label": cbar_label, "shrink": 0.6},
            ax=ax,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predito", fontsize=9)
        ax.set_ylabel("Verdadeiro", fontsize=9)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", rotation=0, labelsize=7)

    fig.suptitle(
        f"Matrizes de confusão — holdout 1315 ({suffix})",
        fontsize=16,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out = FIG_DIR / f"confusion_matrices_4variants_{suffix}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    outputs: list[Path] = []

    for key, title in MATRICES:
        cm = _load_cm(key)
        p1 = FIG_DIR / f"confusion_{key}_normalizado.png"
        p2 = FIG_DIR / f"confusion_{key}_contagens.png"
        _plot_heatmap(cm, f"{title}\n(% por linha + contagem na diagonal/erros ≥8%)", p1, normalize="true")
        _plot_heatmap(cm, title, p2, normalize=None)
        outputs.extend([p1, p2])

    outputs.append(_plot_combined("true"))
    outputs.append(_plot_combined(None))

    print("Figuras geradas:")
    for p in outputs:
        print(f"  {p}")


if __name__ == "__main__":
    main()
