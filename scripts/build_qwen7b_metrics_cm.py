"""Métricas e figuras de confusão — Qwen 2.5-7B base GGUF."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "teleconsultations/processed/experiments"
OUT = EXP / "specialty_demog_comparison"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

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

VARIANTS = [
    (
        "Qwen7B_sem_demog",
        "Qwen 2.5-7B base GGUF — sem demografia",
        "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_predictions.csv",
        "specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json",
    ),
    (
        "Qwen7B_com_demog",
        "Qwen 2.5-7B base GGUF — com demografia",
        "specialty_base_random_holdout_demog/specialty_rh_demog_qwen25_7b_base_predictions.csv",
        "specialty_base_random_holdout_demog/specialty_rh_demog_qwen25_7b_base_metrics.json",
    ),
]


def _plot_heatmap(cm: pd.DataFrame, title: str, out_path: Path, *, normalize: bool) -> None:
    data = cm.astype(float)
    if normalize:
        plot_data = data.div(data.sum(axis=1).replace(0, np.nan), axis=0) * 100
        vmax, cmap, cbar_label = 100, "YlGnBu", "% por linha (recall)"
    else:
        plot_data, vmax, cmap, cbar_label = data, None, "Blues", "Número de casos"

    n = len(cm)
    fig, ax = plt.subplots(figsize=(max(12, n * 0.85), max(10, n * 0.75)))
    annot = np.empty(plot_data.shape, dtype=object)
    for i in range(plot_data.shape[0]):
        for j in range(plot_data.shape[1]):
            raw = int(data.iloc[i, j])
            v = plot_data.iloc[i, j]
            if raw == 0:
                annot[i, j] = ""
            elif normalize:
                annot[i, j] = (
                    f"{v:.0f}%\n({raw})" if (i == j or v >= 8) else ""
                )
            else:
                annot[i, j] = str(raw)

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


def main() -> None:
    sns.set_theme(style="whitegrid")
    for key, title, pred_rel, met_rel in VARIANTS:
        df = pd.read_csv(EXP / pred_rel, encoding="utf-8")
        y_true = df["y_true"].astype(str)
        y_pred = df["y_pred"].astype(str)

        rep = classification_report(
            y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True
        )
        pd.DataFrame(rep).T.to_csv(OUT / f"per_class_{key}.csv", encoding="utf-8")

        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
        cm_df = pd.DataFrame(cm, index=LABELS, columns=LABELS)
        cm_df.to_csv(OUT / f"confusion_matrix_{key}.csv", encoding="utf-8")
        cm_short = cm_df.copy()
        cm_short.index = [SHORT[x] for x in cm_short.index]
        cm_short.columns = [SHORT[x] for x in cm_short.columns]

        _plot_heatmap(
            cm_short,
            f"{title}\n(% por linha + contagem na diagonal/erros ≥8%)",
            FIG / f"confusion_{key}_normalizado.png",
            normalize=True,
        )
        _plot_heatmap(cm_short, title, FIG / f"confusion_{key}_contagens.png", normalize=False)

        acc = float((y_true == y_pred).mean())
        print(f"{key}: acc={acc:.3f} macro_f1={rep['macro avg']['f1-score']:.3f}")


if __name__ == "__main__":
    main()
