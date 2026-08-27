"""
Gera figuras de EDA para a base stable (qualificacao).

Entrada padrao: teleconsultations/internal/teleconsultations_internal.csv
Saida: teleconsultations/processed/eda_v2/stable_qualificacao/

Figuras:
  - evolucao_mensal_registros.png
  - status_mensal_empilhado.png
  - distribuicao_status_global.png
  - top_unidades.png
  - top_especialidades.png
  - especialidades_cumulativo.png (curva % acumulado do volume, Pareto)
  - tipos_teleconsulta.png
  - missingness_campos_texto_mensal.png (eixo Y ampliado quando taxas sao baixas)
  - missingness_campos_texto_global.png (taxa global por campo, barras)
  - taxa_ciap_texto_mensal.png (CIAP no texto; mesma concatenacao que supplement_metrics)
  - comparativo_especialidade_inicio_vs_subsequente.png
  - comparativo_status_inicio_vs_subsequente.png
  - comparativo_missingness_texto_inicio_vs_subsequente.png
  - full_context/ (opcional) evolucao_mensal_registros_full.png e .pdf se --full-input existir
  - full_context/fig_evolucao_mensal_coortes_experimentais.png e .pdf (coortes inicial/estável)

Uso (raiz do repo):
  python scripts/eda_stable_qualificacao_plots.py
  python scripts/eda_stable_qualificacao_plots.py --early-months 3 --full-input teleconsultations/internal/teleconsultations_internal_v2.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import default_text_columns  # noqa: E402
from teleconsultations.preprocessing.codes import extract_text_codes, normalize_clinical_text  # noqa: E402

DEFAULT_INPUT = REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv"
DEFAULT_FULL_INPUT = REPO / "teleconsultations" / "internal" / "teleconsultations_internal.csv"
DEFAULT_OUT = REPO / "teleconsultations" / "processed" / "eda_v2" / "stable_qualificacao"

PERIODO_INICIAL = "Periodo inicial"
PERIODO_SUBSEQUENTE = "Periodo subsequente"

# Recortes alinhados a docs/tabela_coortes_experimentais.tex (extremos documentados em UTC).
COHORT_X_START = pd.Timestamp("2024-06-01")
COHORT_X_END = pd.Timestamp("2026-05-01")

WINDOW_EXPERIMENTAL_START = pd.Timestamp("2024-06-01")
STABLE_COHORT_START = pd.Timestamp("2025-01-01")
TRANSITION_FILL = "#e8ecef"

EXPERIMENTAL_COHORTS: tuple[dict[str, str], ...] = (
    {
        "legend": "Início da janela experimental",
        "start": "2024-06-01",
        "color": "#2c7fb8",
    },
    {
        "legend": "Início da coorte operacional estável",
        "start": "2025-01-01",
        "color": "#41ab5d",
    },
)

TEXT_FIELDS = [
    "doubts",
    "casedescription",
    "clinicalexam",
    "diagnostichypothesis",
    "medicalprescription",
]


def _primary_text_series(df: pd.DataFrame) -> pd.Series:
    """Concatena campos de texto como em `eda_supplement_metrics` / `build_classification_table`."""
    tc = [c for c in default_text_columns() if c in df.columns]
    if not tc:
        return pd.Series([""] * len(df), index=df.index, dtype=object)

    def _row_text(row: pd.Series) -> str:
        vals = [row[c] if pd.notna(row[c]) else "" for c in tc]
        return normalize_clinical_text(*vals)

    return df.apply(_row_text, axis=1)


def _has_any_ciap_series(txt: pd.Series) -> pd.Series:
    ext = txt.map(lambda t: extract_text_codes(t if isinstance(t, str) else ""))
    return ext.map(lambda e: len(e.ciap) > 0)


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["registration_datetime"] = pd.to_datetime(
        out["registration_datetime"], errors="coerce", utc=True
    )
    month_src = out["registration_datetime"].dt.tz_convert(None)
    out["month"] = month_src.dt.to_period("M").dt.to_timestamp()

    if "medicalspecialty_first" in out.columns:
        spec = out["medicalspecialty_first"].astype(str)
    else:
        spec = pd.Series("", index=out.index)
    if "medicalspecialty" in out.columns:
        fill = out["medicalspecialty"].astype(str).str.split(";").str[0].str.strip()
        spec = spec.where(spec.str.strip().ne("") & spec.ne("nan"), fill)
    out["_specialty_plot"] = spec.replace({"nan": ""}).replace({"None": ""})
    out["_specialty_plot"] = out["_specialty_plot"].fillna("").replace("", "(sem especialidade)")

    out["unit_plot"] = (
        out["unit_name"].fillna("(sem unidade)").astype(str).replace({"nan": "(sem unidade)"})
    )
    out["status_plot"] = (
        out["status_normalized"].fillna("(sem status)").astype(str)
        if "status_normalized" in out.columns
        else "(sem status)"
    )
    out["type_plot"] = (
        out["typeteleconsultation"].fillna("(sem tipo)").astype(str)
        if "typeteleconsultation" in out.columns
        else "(sem tipo)"
    )
    return out


def _save(
    fig: plt.Figure,
    path: Path,
    *,
    formats: tuple[str, ...] = ("png",),
    dpi: int = 180,
    pad_inches: float = 0.12,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    kw = dict(bbox_inches="tight", pad_inches=pad_inches, facecolor="white", edgecolor="none")
    for fmt in formats:
        out = stem.with_suffix(f".{fmt}")
        if fmt == "png":
            fig.savefig(out, format=fmt, dpi=dpi, **kw)
        else:
            fig.savefig(out, format=fmt, **kw)
    plt.close(fig)


def _assign_epoch(df: pd.DataFrame, early_months: int) -> pd.Series:
    """
    Classifica linhas com `month` valido em periodo inicial (primeiros N meses
    calendario observados) vs periodo subsequente. Requer pelo menos 2 meses distintos.
    """
    out = pd.Series(pd.NA, index=df.index, dtype=object)
    months_ord = sorted(df["month"].dropna().unique())
    if len(months_ord) < 2:
        return out
    n_early = min(max(1, early_months), len(months_ord) - 1)
    early_set = set(months_ord[:n_early])
    m = df["month"]
    valid = m.notna()
    out.loc[valid & m.isin(early_set)] = PERIODO_INICIAL
    out.loc[valid & ~m.isin(early_set)] = PERIODO_SUBSEQUENTE
    return out


def plot_monthly_volume(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    filename: str = "evolucao_mensal_registros.png",
    title: str = "Evolução temporal de teleconsultas por mês",
    subtitle: str | None = None,
    cutoff_month: str | None = "2025-01",
    cutoff_label: str = "Início da coorte estável",
    save_formats: tuple[str, ...] = ("png",),
) -> None:
    sub = df.dropna(subset=["month"]).copy()
    g = sub.groupby("month", as_index=False).size().rename(columns={"size": "n"})
    fig, ax = plt.subplots(figsize=(11, 4))
    sns.lineplot(data=g, x="month", y="n", marker="o", ax=ax, color="#2c7fb8")
    ax.set_title(title)
    if subtitle:
        ax.text(
            0.0,
            1.04,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color="#4d4d4d",
        )
    ax.set_xlabel("Mês")
    ax.set_ylabel("Quantidade de teleconsultas")
    months = pd.DatetimeIndex(sorted(g["month"].unique()))
    ax.set_xticks(months)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    if cutoff_month:
        cutoff_ts = pd.Timestamp(f"{cutoff_month}-01")
        ax.axvline(
            cutoff_ts,
            color="#636363",
            linestyle="--",
            linewidth=1.4,
            alpha=0.85,
            label=cutoff_label,
        )
        ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save(fig, out_dir / filename, formats=save_formats)


def plot_monthly_volume_cohorts(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    filename: str = "fig_evolucao_mensal_coortes_experimentais.png",
    title: str = "Evolução temporal das solicitações clínicas e definição das coortes experimentais",
    save_formats: tuple[str, ...] = ("png", "pdf"),
) -> None:
    """
    Volume mensal no export interno (jun/2024--mai/2026) com linhas verticais de início
    das coortes inicial (janela experimental) e estável (>= 2025-01).
    """
    from matplotlib.lines import Line2D

    sub = df.dropna(subset=["month"]).copy()
    g = sub.groupby("month", as_index=False).size().rename(columns={"size": "n"})
    g = g[(g["month"] >= COHORT_X_START) & (g["month"] <= COHORT_X_END)].copy()
    if g.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 4.8))
    y_top = float(g["n"].max()) * 1.08 if g["n"].max() > 0 else 1.0

    ax.axvspan(
        WINDOW_EXPERIMENTAL_START,
        STABLE_COHORT_START,
        facecolor=TRANSITION_FILL,
        alpha=0.55,
        zorder=0,
        linewidth=0,
    )

    for cohort in EXPERIMENTAL_COHORTS:
        ax.axvline(
            pd.Timestamp(cohort["start"]),
            color=cohort["color"],
            linestyle="--",
            linewidth=1.8,
            alpha=0.92,
            zorder=2,
        )

    sns.lineplot(
        data=g,
        x="month",
        y="n",
        marker="o",
        ax=ax,
        color="#333333",
        linewidth=2,
        markersize=5,
        zorder=4,
    )

    ax.set_title(title, fontsize=12, pad=12)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Quantidade de solicitações clínicas")
    ax.set_ylim(0, y_top)

    # Padding leve no eixo X para o último mês (mai/2026).
    ax.set_xlim(
        COHORT_X_START - pd.Timedelta(days=12),
        COHORT_X_END + pd.Timedelta(days=16),
    )

    months = pd.date_range(COHORT_X_START, COHORT_X_END, freq="MS")
    ax.set_xticks(months)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    cohort_handles = [
        Line2D([0], [0], color=c["color"], linestyle="--", linewidth=2, label=c["legend"])
        for c in EXPERIMENTAL_COHORTS
    ]
    ax.legend(handles=cohort_handles, loc="upper left", fontsize=8, framealpha=0.92)
    ax.grid(True, alpha=0.25, zorder=1)
    plt.tight_layout()
    _save(fig, out_dir / filename, formats=save_formats)


def plot_status_stacked_monthly(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df.dropna(subset=["month"]).copy()
    if sub.empty:
        return
    ct = (
        sub.groupby(["month", "status_plot"])
        .size()
        .reset_index(name="n")
        .pivot(index="month", columns="status_plot", values="n")
        .fillna(0)
        .sort_index()
    )
    ct_plot = ct.copy()
    ct_plot.index = pd.DatetimeIndex(ct_plot.index).strftime("%Y-%m")
    fig, ax = plt.subplots(figsize=(11, 5))
    ct_plot.plot(kind="bar", stacked=True, ax=ax, width=0.85, colormap="tab20")
    ax.set_title("Distribuição mensal de teleconsultas por status")
    ax.text(
        0.0,
        1.04,
        "Período: janeiro de 2025 a abril de 2026",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        color="#4d4d4d",
    )
    ax.set_xlabel("Mês")
    ax.set_ylabel("Quantidade de teleconsultas")
    ax.legend(title="status_normalized", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, out_dir / "status_mensal_empilhado.png")


def plot_status_global(df: pd.DataFrame, out_dir: Path) -> None:
    vc = df["status_plot"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=vc.values, y=vc.index, ax=ax, orient="h", color="#54278f")
    ax.set_title("Distribuicao global — status normalizado (top 12)")
    ax.set_xlabel("Registros")
    _save(fig, out_dir / "distribuicao_status_global.png")


def plot_top_units(df: pd.DataFrame, out_dir: Path, top: int = 25) -> None:
    vc = df["unit_plot"].value_counts().head(top)
    fig, ax = plt.subplots(figsize=(10, max(5, top * 0.22)))
    sns.barplot(x=vc.values, y=vc.index, ax=ax, orient="h", color="#2171b5")
    ax.set_title(f"Top {top} unidades — volume de registros")
    ax.set_xlabel("Registros")
    _save(fig, out_dir / "top_unidades.png")


def plot_top_specialties(df: pd.DataFrame, out_dir: Path, top: int = 20) -> None:
    vc = df["_specialty_plot"].value_counts().head(top)
    fig, ax = plt.subplots(figsize=(10, max(5, top * 0.22)))
    sns.barplot(x=vc.values, y=vc.index, ax=ax, orient="h", color="#d94801")
    ax.set_title(f"Top {top} especialidades (primeira / derivada)")
    ax.set_xlabel("Registros")
    _save(fig, out_dir / "top_especialidades.png")


def plot_specialty_cumulative(df: pd.DataFrame, out_dir: Path) -> None:
    vc = df["_specialty_plot"].value_counts()
    if vc.empty:
        return
    total = int(vc.sum())
    cum_pct = vc.cumsum() / total * 100.0
    ranks = np.arange(1, len(cum_pct) + 1)

    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.plot(ranks, cum_pct.values, color="#d94801", linewidth=2, marker=".", markersize=4)
    ax.axhline(80.0, color="#636363", linestyle="--", linewidth=1, alpha=0.8, label="Referencia 80%")
    ax.axhline(50.0, color="#bdbdbd", linestyle=":", linewidth=1, alpha=0.8, label="Referencia 50%")
    idx80 = int(np.searchsorted(cum_pct.values, 80.0, side="left")) + 1
    if idx80 <= len(cum_pct):
        ax.axvline(idx80, color="#636363", linestyle="--", linewidth=0.8, alpha=0.45)

    ax.set_title(
        "Concentracao de registros por especialidade (curva cumulativa)\n"
        "Interpretacao: somamos as especialidades da mais para a menos frequente; "
        "no eixo Y lemos quantos % de todos os registros ficam cobertos."
    )
    ax.set_xlabel("Quantas especialidades mais frequentes entram na soma (K)")
    ax.set_ylabel("% dos registros cobertos pelas K especialidades mais frequentes")

    n_dist = len(cum_pct)
    note_lines = [
        f"Passo a passo: em K=1 esta so a especialidade mais comum; em K={n_dist} entram todas ({n_dist} valores distintos no grafico).",
    ]
    if idx80 <= len(cum_pct):
        note_lines.append(
            f"As {idx80} especialidades mais frequentes correspondem a ~80% dos registros (referencia)."
        )
    ax.text(
        0.02,
        0.02,
        "\n".join(note_lines),
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_ylim(0, 105)
    ax.set_xlim(1, len(cum_pct))
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    _save(fig, out_dir / "especialidades_cumulativo.png")


def plot_ciap_rate_monthly(
    df: pd.DataFrame,
    primary_txt: pd.Series,
    has_ciap: pd.Series,
    out_dir: Path,
) -> None:
    """Taxa mensal: linhas com texto não vazio que têm ≥1 código CIAP detectável no texto."""
    sub = df.dropna(subset=["month"])
    if sub.empty:
        return
    pt = primary_txt.reindex(sub.index)
    hc = has_ciap.reindex(sub.index)
    nonempty = pt.str.len() > 0
    tmp = pd.DataFrame({"month": sub["month"].values, "nonempty": nonempty.values, "hc": hc.values})
    ne = tmp[tmp["nonempty"]]
    if ne.empty:
        return
    g = ne.groupby("month", as_index=False).agg(n=("hc", "size"), n_ciap=("hc", "sum"))
    g["taxa_ciap"] = g["n_ciap"] / g["n"]

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.lineplot(data=g, x="month", y="taxa_ciap", marker="o", ax=ax, color="#7b3294")
    ax.set_title("Taxa mensal de identificação de CIAP no texto clínico")
    ax.text(
        0.0,
        1.04,
        "Período: janeiro de 2025 a abril de 2026",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        color="#4d4d4d",
    )
    ax.set_xlabel("Ano-mes (YYYY-MM)")
    ax.set_ylabel("Proporção de teleconsultas com CIAP")
    ax.set_ylim(0, 1)
    months = pd.DatetimeIndex(sorted(g["month"].unique()))
    ax.set_xticks(months)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    ax.grid(True, alpha=0.25)
    ax.text(
        0.0,
        -0.28,
        "Critério: numerador = teleconsultas com pelo menos 1 CIAP no texto; "
        "denominador = teleconsultas com texto clínico não vazio.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#4d4d4d",
    )
    plt.tight_layout()
    _save(fig, out_dir / "taxa_ciap_texto_mensal.png")


def plot_type_teleconsult(df: pd.DataFrame, out_dir: Path, top: int = 12) -> None:
    vc = df["type_plot"].value_counts().head(top)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=vc.values, y=vc.index, ax=ax, orient="h", color="#238b45")
    ax.set_title(f"Tipos de teleconsulta (top {top})")
    ax.set_xlabel("Registros")
    _save(fig, out_dir / "tipos_teleconsulta.png")


def plot_missingness_text_monthly(df: pd.DataFrame, out_dir: Path) -> None:
    sub = df.dropna(subset=["month"]).copy()
    rows = []
    for month, g in sub.groupby("month"):
        row = {"month": month, "n": len(g)}
        for c in TEXT_FIELDS:
            if c in g.columns:
                row[f"missing_{c}"] = float(g[c].isna().mean())
            else:
                row[f"missing_{c}"] = float("nan")
        rows.append(row)
    if not rows:
        return
    miss = pd.DataFrame(rows).sort_values("month")
    melt_cols = [c for c in miss.columns if c.startswith("missing_")]
    if not melt_cols:
        return
    long = miss.melt(id_vars=["month"], value_vars=melt_cols, var_name="campo", value_name="taxa")
    long["campo"] = long["campo"].str.replace("missing_", "", regex=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(data=long, x="month", y="taxa", hue="campo", marker="o", ax=ax)
    mx = float(long["taxa"].max())
    if np.isnan(mx):
        y_top = 1.0
    elif mx <= 0:
        y_top = 0.05
    else:
        y_top = min(1.0, max(0.03, mx * 1.35))
    ax.set_title(
        "Taxa de missing — campos de texto clinico (por mes)\n"
        + (
            f"(eixo Y ate {y_top:.0%}; amplia variacao quando todas as taxas sao baixas)"
            if y_top < 1.0
            else "(proporcao ausente por mes)"
        )
    )
    ax.set_xlabel("Ano-mes (YYYY-MM)")
    ax.set_ylabel("Proporcao ausente")
    ax.set_ylim(0, y_top)
    ax.legend(title="Campo", bbox_to_anchor=(1.02, 1), loc="upper left")
    months = pd.DatetimeIndex(sorted(long["month"].unique()))
    ax.set_xticks(months)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, out_dir / "missingness_campos_texto_mensal.png")


def plot_missingness_text_global(df: pd.DataFrame, out_dir: Path) -> None:
    """Barras horizontais com taxa global de NA por campo (legivel mesmo com taxas baixas)."""
    rows: list[dict[str, object]] = []
    for c in TEXT_FIELDS:
        if c not in df.columns:
            continue
        rows.append({"campo": c, "taxa_missing": float(df[c].isna().mean())})
    if not rows:
        return
    plot_df = pd.DataFrame(rows).sort_values("taxa_missing", ascending=True)
    order = plot_df["campo"].tolist()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.barplot(
        data=plot_df,
        x="taxa_missing",
        y="campo",
        ax=ax,
        orient="h",
        color="#3690c0",
        order=order,
    )
    mx = float(plot_df["taxa_missing"].max())
    x_right = min(1.0, max(0.02, mx * 1.45)) if mx > 0 else 1.0
    ax.set_xlim(0, x_right)
    ax.set_title(
        "Taxa global de missing por campo de texto\n"
        "(dataset inteiro; valores baixos indicam boa cobertura do campo)"
    )
    ax.set_xlabel("Proporcao ausente")
    ax.set_ylabel("Campo")
    for i, row in enumerate(plot_df.itertuples(index=False)):
        ax.text(
            row.taxa_missing + 0.01 * x_right,
            i,
            f"{row.taxa_missing:.2%}",
            va="center",
            fontsize=9,
        )
    plt.tight_layout()
    _save(fig, out_dir / "missingness_campos_texto_global.png")


def plot_early_vs_late_specialties(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    early_months: int,
    top_k: int = 10,
) -> None:
    d = df.copy()
    d["_epoch"] = _assign_epoch(d, early_months)
    sub = d.dropna(subset=["month"])
    sub = sub.loc[sub["_epoch"].notna()]
    if sub.empty or sub["_epoch"].nunique() < 2:
        return

    order = sub["_specialty_plot"].value_counts().head(top_k).index.tolist()
    cats = order + ["(outras)"]
    epoch_order = [PERIODO_INICIAL, PERIODO_SUBSEQUENTE]

    rows: list[dict[str, object]] = []
    for epoch in epoch_order:
        chunk = sub.loc[sub["_epoch"] == epoch, "_specialty_plot"]
        if chunk.empty:
            continue
        lab = chunk.where(chunk.isin(order), other="(outras)")
        vc = lab.value_counts()
        tot = int(vc.sum())
        for cat in cats:
            rows.append(
                {
                    "periodo": epoch,
                    "especialidade": cat,
                    "fracao": float(vc.get(cat, 0)) / max(tot, 1),
                    "n": int(vc.get(cat, 0)),
                }
            )

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(max(11, top_k * 0.75), 5))
    sns.barplot(
        data=plot_df,
        x="especialidade",
        y="fracao",
        hue="periodo",
        hue_order=[e for e in epoch_order if e in plot_df["periodo"].unique()],
        ax=ax,
        order=cats,
    )
    ax.set_title(
        "Distribuicao de especialidade — periodo inicial vs subsequente\n"
        f"(inicial = primeiros {early_months} mes(es) calendaricos na serie; mesmo recorte da analise)"
    )
    ax.set_xlabel("Especialidade (plot)")
    ax.set_ylabel("Proporcao dentro do periodo")
    ax.set_ylim(0, 1)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right")
    ax.legend(title="Periodo", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, out_dir / "comparativo_especialidade_inicio_vs_subsequente.png")


def plot_early_vs_late_status(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    early_months: int,
    top_k: int = 8,
) -> None:
    d = df.copy()
    d["_epoch"] = _assign_epoch(d, early_months)
    sub = d.dropna(subset=["month"])
    sub = sub.loc[sub["_epoch"].notna()]
    if sub.empty or sub["_epoch"].nunique() < 2:
        return

    order = sub["status_plot"].value_counts().head(top_k).index.tolist()
    cats = order + ["(outros)"]
    epoch_order = [PERIODO_INICIAL, PERIODO_SUBSEQUENTE]

    rows: list[dict[str, object]] = []
    for epoch in epoch_order:
        chunk = sub.loc[sub["_epoch"] == epoch, "status_plot"]
        if chunk.empty:
            continue
        lab = chunk.where(chunk.isin(order), other="(outros)")
        vc = lab.value_counts()
        tot = int(vc.sum())
        for cat in cats:
            rows.append(
                {
                    "periodo": epoch,
                    "status": cat,
                    "fracao": float(vc.get(cat, 0)) / max(tot, 1),
                }
            )

    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(max(10, top_k * 0.65), 5))
    sns.barplot(
        data=plot_df,
        x="status",
        y="fracao",
        hue="periodo",
        hue_order=[e for e in epoch_order if e in plot_df["periodo"].unique()],
        ax=ax,
        order=cats,
    )
    ax.set_title(
        "Distribuicao de status normalizado — periodo inicial vs subsequente\n"
        f"(inicial = primeiros {early_months} mes(es) calendaricos na serie)"
    )
    ax.set_xlabel("status_normalized")
    ax.set_ylabel("Proporcao dentro do periodo")
    ax.set_ylim(0, 1)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right")
    ax.legend(title="Periodo", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, out_dir / "comparativo_status_inicio_vs_subsequente.png")


def plot_early_vs_late_missingness(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    early_months: int,
) -> None:
    d = df.copy()
    d["_epoch"] = _assign_epoch(d, early_months)
    sub = d.dropna(subset=["month"])
    sub = sub.loc[sub["_epoch"].notna()]
    if sub.empty or sub["_epoch"].nunique() < 2:
        return

    epoch_order = [PERIODO_INICIAL, PERIODO_SUBSEQUENTE]
    rows: list[dict[str, object]] = []
    for epoch in epoch_order:
        g = sub.loc[sub["_epoch"] == epoch]
        if g.empty:
            continue
        for c in TEXT_FIELDS:
            if c not in g.columns:
                continue
            rows.append(
                {
                    "periodo": epoch,
                    "campo": c,
                    "taxa_missing": float(g[c].isna().mean()),
                    "n": len(g),
                }
            )

    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        return

    mx = float(plot_df["taxa_missing"].max())
    y_top = min(1.0, max(0.05, mx * 1.3)) if mx > 0 else 1.0

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=plot_df,
        x="campo",
        y="taxa_missing",
        hue="periodo",
        hue_order=[e for e in epoch_order if e in plot_df["periodo"].unique()],
        ax=ax,
    )
    ax.set_title(
        "Taxa de missing por campo de texto — periodo inicial vs subsequente\n"
        f"(inicial = primeiros {early_months} mes(es) calendaricos na serie)"
        + (f"; eixo Y ate ~{y_top:.0%}" if y_top < 1.0 else "")
    )
    ax.set_xlabel("Campo")
    ax.set_ylabel("Proporcao ausente")
    ax.set_ylim(0, y_top)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")
    ax.legend(title="Periodo", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    _save(fig, out_dir / "comparativo_missingness_texto_inicio_vs_subsequente.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top-units", type=int, default=25)
    parser.add_argument("--top-specialties", type=int, default=20)
    parser.add_argument(
        "--early-months",
        type=int,
        default=3,
        help="Meses calendario iniciais usados no comparativo inicial vs subsequente (default: 3).",
    )
    parser.add_argument(
        "--compare-top-specialties",
        type=int,
        default=10,
        help="Top-K especialidades no grafico comparativo (default: 10).",
    )
    parser.add_argument(
        "--compare-top-status",
        type=int,
        default=8,
        help="Top-K status no grafico comparativo (default: 8).",
    )
    parser.add_argument(
        "--full-input",
        type=Path,
        default=DEFAULT_FULL_INPUT,
        help=f"CSV v2 full para figuras em subpasta full_context (default: {DEFAULT_FULL_INPUT.name}). Ignorado se arquivo nao existir.",
    )
    parser.add_argument(
        "--skip-full",
        action="store_true",
        help="Nao gerar figuras do export full mesmo se o arquivo existir.",
    )
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.size"] = 10

    if not args.input.is_file():
        raise FileNotFoundError(f"CSV nao encontrado: {args.input}")

    df = pd.read_csv(args.input, low_memory=False, encoding="utf-8", encoding_errors="replace")
    df = _prep(df)
    primary_txt = _primary_text_series(df)
    has_ciap = _has_any_ciap_series(primary_txt)

    meta_path = args.out_dir / "meta_stable_qualificacao.txt"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dt_max = df["registration_datetime"].max()
    dt_min = df["registration_datetime"].min()
    last_month = None
    if pd.notna(dt_max):
        last_month = pd.Timestamp(dt_max).tz_convert(None).strftime("%Y-%m")

    meta_lines = [
        f"input={args.input}",
        f"rows={len(df)}",
        f"registration_datetime_min={dt_min}",
        f"registration_datetime_max={dt_max}",
        f"ultimo_mes_civil_com_dados={last_month}",
        f"early_months_comparativo={args.early_months}",
        "",
        "Figuras geradas neste diretorio:",
        "  evolucao_mensal_registros.png",
        "  status_mensal_empilhado.png",
        "  distribuicao_status_global.png",
        "  top_unidades.png",
        "  top_especialidades.png",
        "  especialidades_cumulativo.png",
        "  tipos_teleconsulta.png",
        "  missingness_campos_texto_mensal.png",
        "  missingness_campos_texto_global.png",
        "  taxa_ciap_texto_mensal.png",
        "  comparativo_especialidade_inicio_vs_subsequente.png",
        "  comparativo_status_inicio_vs_subsequente.png",
        "  comparativo_missingness_texto_inicio_vs_subsequente.png",
    ]
    meta_path.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    plot_monthly_volume(
        df,
        args.out_dir,
        title="Evolução temporal de teleconsultas por mês",
        subtitle="Período: janeiro de 2025 a maio de 2026",
    )
    plot_status_stacked_monthly(df, args.out_dir)
    plot_status_global(df, args.out_dir)
    plot_top_units(df, args.out_dir, top=args.top_units)
    plot_top_specialties(df, args.out_dir, top=args.top_specialties)
    plot_specialty_cumulative(df, args.out_dir)
    plot_type_teleconsult(df, args.out_dir)
    plot_missingness_text_monthly(df, args.out_dir)
    plot_missingness_text_global(df, args.out_dir)
    plot_ciap_rate_monthly(df, primary_txt, has_ciap, args.out_dir)
    plot_early_vs_late_specialties(
        df,
        args.out_dir,
        early_months=args.early_months,
        top_k=args.compare_top_specialties,
    )
    plot_early_vs_late_status(
        df,
        args.out_dir,
        early_months=args.early_months,
        top_k=args.compare_top_status,
    )
    plot_early_vs_late_missingness(df, args.out_dir, early_months=args.early_months)

    if not args.skip_full and args.full_input.is_file():
        full_out = args.out_dir / "full_context"
        df_f = pd.read_csv(
            args.full_input,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace",
        )
        df_f = _prep(df_f)
        plot_monthly_volume(
            df_f,
            full_out,
            filename="evolucao_mensal_registros_full.png",
            title="Evolução temporal de teleconsultas por mês",
            subtitle="Período: junho de 2024 a maio de 2026",
            save_formats=("png", "pdf"),
        )
        plot_monthly_volume_cohorts(df_f, full_out)
        append_meta = [
            "",
            f"full_context_input={args.full_input}",
            f"full_context_rows={len(df_f)}",
            f"full_registration_datetime_min={df_f['registration_datetime'].min()}",
            f"full_registration_datetime_max={df_f['registration_datetime'].max()}",
            "  full_context/evolucao_mensal_registros_full.png",
            "  full_context/evolucao_mensal_registros_full.pdf",
            "  full_context/fig_evolucao_mensal_coortes_experimentais.png",
            "  full_context/fig_evolucao_mensal_coortes_experimentais.pdf",
        ]
        prev = meta_path.read_text(encoding="utf-8").rstrip()
        meta_path.write_text(prev + "\n" + "\n".join(append_meta).lstrip("\n") + "\n", encoding="utf-8")

    print(f"Figuras salvas em: {args.out_dir}")
    print(meta_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
