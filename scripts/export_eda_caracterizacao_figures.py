"""
Exporta figuras do EDA de caracterização (notebook eda_telessaude_caracterizacao.ipynb).

Saída padrão: teleconsultations/processed/eda_v2/caracterizacao/

Figuras:
  - fig_teleconsultas_por_especialidade_tempo.png|.pdf
  - fig_demanda_vs_tempo_espera_especialidade.png|.pdf
  - fig_heatmap_especialidade_tempo.png|.pdf
  - fig_heatmap_especialidade_tempo_annotado.png|.pdf  (contagens nas células; análise)

Uso (raiz do repo):
  python scripts/export_eda_caracterizacao_figures.py
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import _clean_label, _normalize_specialty_label  # noqa: E402

DEFAULT_INPUT = REPO / "data" / "internal" / "teleconsultations_internal.csv"
DEFAULT_V2_FULL_INPUT = REPO / "teleconsultations" / "internal" / "teleconsultations_internal_v2.csv"
V2_FULL_FALLBACK_INPUT = REPO / "data" / "internal" / "teleconsultations_internal.csv"
DEFAULT_OUT = REPO / "teleconsultations" / "processed" / "eda_v2" / "caracterizacao"

# Lista vazia serializada do Firestore (`medicalspecialty` / `medicalspecialty_first` == "[]").
INVALID_SPECIALTY_TOKENS = frozenset({"", "nan", "None", "[]"})

HEATMAP_TITLE = "Distribuição mensal das solicitações clínicas por especialidade normalizada"

LABEL_OFFSETS: dict[str, tuple[int, int]] = {
    "Neurologia": (8, -4),
    "Oftalmologia": (8, -4),
    "Cardiologia": (8, -4),
    "Dermatologia": (8, -4),
    "Cirurgia Geral": (8, -4),
    "Endocrinologia": (8, -4),
    "Ortopedia e Traumatologia": (8, -4),
    "Psiquiatria": (8, -4),
    "Mastologia": (-20, -15),
    "Reumatologia": (8, -4),
    "Pediatria": (8, -4),
    "Pneumologia": (8, 4),
    "Gastroenterologia": (-40, -15),
    "Nefrologia": (8, -4),
}


def _sanitize_firestore_literal(raw: object) -> str:
    s = str(raw)

    def _dt_repl(match: re.Match[str]) -> str:
        parts = [int(g) if g else 0 for g in match.groups()]
        while len(parts) < 6:
            parts.append(0)
        y, mo, d, h, mi, se = parts[:6]
        return f"datetime.datetime({y}, {mo}, {d}, {h}, {mi}, {se})"

    s = re.sub(
        r"DatetimeWithNanoseconds\((\d+),\s*(\d+),\s*(\d+)"
        r"(?:,\s*(\d+))?(?:,\s*(\d+))?(?:,\s*(\d+))?\s*[^)]*\)",
        _dt_repl,
        s,
    )
    s = s.replace("tzinfo=datetime.timezone.utc", "")
    return s


def _literal_list(raw: object) -> list | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    if isinstance(raw, (list, tuple, np.ndarray)):
        return list(raw)
    text = _sanitize_firestore_literal(raw).strip()
    if not text or text in {"nan", "None", "[]"}:
        return None
    try:
        val = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None
    if isinstance(val, list):
        return val
    return [val]


def extract_first_specialty(x: object) -> str | None:
    if isinstance(x, (list, tuple, np.ndarray)):
        return str(x[0]).strip() if len(x) else None
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    parsed = _literal_list(x)
    if parsed:
        return str(parsed[0]).strip()
    s = str(x).strip()
    return s if s and s not in INVALID_SPECIALTY_TOKENS else None


def normalize_specialty(s: object) -> str | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip()
    if not s or s in {"nan", "None"}:
        return None
    if "Cardiologia" in s:
        return "Cardiologia"
    if "Dermatologia" in s:
        return "Dermatologia"
    if "Endocrinologia" in s:
        return "Endocrinologia"
    if "Neurologia" in s:
        return "Neurologia"
    if "Oftalmologia" in s:
        return "Oftalmologia"
    if "Ortopedia" in s:
        return "Ortopedia e Traumatologia"
    if "Reumatologia" in s:
        return "Reumatologia"
    return s


def _parse_appointment_datetime(val: object) -> pd.Timestamp | pd.NaT:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return pd.NaT
    if isinstance(val, pd.Timestamp):
        ts = val
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    if isinstance(val, np.datetime64):
        return pd.Timestamp(val, tz="UTC")
    text = str(val).strip()
    m = re.match(
        r"datetime\.datetime\((\d+),\s*(\d+),\s*(\d+)(?:,\s*(\d+))?(?:,\s*(\d+))?(?:,\s*(\d+))?",
        text,
    )
    if m:
        parts = [int(g) if g else 0 for g in m.groups()]
        while len(parts) < 6:
            parts.append(0)
        y, mo, d, h, mi, se = parts[:6]
        return pd.Timestamp(year=y, month=mo, day=d, hour=h, minute=mi, second=se, tz="UTC")
    return pd.to_datetime(val, errors="coerce", utc=True, dayfirst=True)


def _first_appointment_datetime(raw: object) -> pd.Timestamp | pd.NaT:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return pd.NaT
    text = str(raw)
    dates: list[pd.Timestamp] = []
    for match in re.finditer(
        r"'date':\s*DatetimeWithNanoseconds\((\d+),\s*(\d+),\s*(\d+)"
        r"(?:,\s*(\d+))?(?:,\s*(\d+))?(?:,\s*(\d+))?",
        text,
    ):
        parts = [int(g) if g else 0 for g in match.groups()]
        while len(parts) < 6:
            parts.append(0)
        y, mo, d, h, mi, se = parts[:6]
        dates.append(pd.Timestamp(year=y, month=mo, day=d, hour=h, minute=mi, second=se, tz="UTC"))

    if not dates:
        items = _literal_list(raw)
        if items:
            for item in items:
                if isinstance(item, dict):
                    dt = _parse_appointment_datetime(item.get("date"))
                    if pd.notna(dt):
                        dates.append(dt)

    if not dates:
        return pd.NaT
    return min(dates)


def resolve_v2_full_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Arquivo v2 full não encontrado: {explicit}")
        return explicit
    for candidate in (DEFAULT_V2_FULL_INPUT, V2_FULL_FALLBACK_INPUT):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Export v2 full não encontrado. Esperado em "
        f"{DEFAULT_V2_FULL_INPUT} ou {V2_FULL_FALLBACK_INPUT}."
    )


def apply_pipeline_specialty_label(series: pd.Series) -> pd.Series:
    """Rótulo pós-normalização do pipeline (`SPECIALTY_NORMALIZATION_MAP`), nome completo."""
    return series.map(extract_first_specialty).map(_clean_label).map(_normalize_specialty_label)


_CANCELED_STATUSES = frozenset({"canceled", "cancelled"})

# Status operacionais para o heatmap (exclui canceladas, pendentes e rótulos sem fluxo clínico).
_HEATMAP_STATUS_ALLOWLIST = frozenset({
    "completed",
    "inprogress",
    "followup",
    "accepted",
})


def _status_series(tele: pd.DataFrame) -> pd.Series:
    if "status_normalized" in tele.columns:
        return tele["status_normalized"]
    if "status" in tele.columns:
        return tele["status"]
    raise KeyError("Coluna de status não encontrada (status_normalized ou status).")


def _filter_status(
    tele: pd.DataFrame,
    status: Literal["any", "completed", "not_canceled", "heatmap_eligible"],
) -> pd.DataFrame:
    if status == "any":
        return tele
    st = _status_series(tele).astype(str).str.strip().str.lower()
    if status == "completed":
        return tele[st == "completed"].copy()
    if status == "not_canceled":
        return tele[~st.isin(_CANCELED_STATUSES)].copy()
    if status == "heatmap_eligible":
        return tele[st.isin(_HEATMAP_STATUS_ALLOWLIST)].copy()
    raise ValueError(f"Filtro de status desconhecido: {status}")


def load_v2_full(
    path: Path | None = None,
    *,
    status: Literal["any", "completed", "not_canceled", "heatmap_eligible"] = "any",
) -> pd.DataFrame:
    """Coorte v2 full com especialidade após o pré-processamento de rótulos do pipeline."""
    src = resolve_v2_full_path(path)
    tele = pd.read_csv(src, low_memory=False, encoding="utf-8", encoding_errors="replace")

    if "registration_datetime" in tele.columns:
        tele["registration_datetime"] = pd.to_datetime(
            tele["registration_datetime"], errors="coerce", utc=True
        )
    elif "registrationdate" in tele.columns:
        tele["registration_datetime"] = pd.to_datetime(
            tele["registrationdate"], errors="coerce", utc=True, dayfirst=True
        )
    else:
        raise KeyError("Coluna de data de registro não encontrada.")

    if "medicalspecialty_first" in tele.columns:
        raw_spec = tele["medicalspecialty_first"]
    elif "medicalspecialty" in tele.columns:
        raw_spec = tele["medicalspecialty"]
    else:
        raise KeyError("Coluna de especialidade não encontrada.")

    tele["specialty_label"] = apply_pipeline_specialty_label(raw_spec)
    tele = tele[
        tele["specialty_label"].notna()
        & (~tele["specialty_label"].astype(str).str.strip().isin(INVALID_SPECIALTY_TOKENS))
    ].copy()
    tele = _filter_status(tele, status)
    tele = tele[tele["registration_datetime"].notna()].copy()
    return tele


def load_and_prepare(path: Path) -> pd.DataFrame:
    tele = pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")

    if "registration_datetime" in tele.columns:
        tele["registration_datetime"] = pd.to_datetime(
            tele["registration_datetime"], errors="coerce", utc=True
        )
    elif "registrationdate" in tele.columns:
        tele["registration_datetime"] = pd.to_datetime(
            tele["registrationdate"], errors="coerce", utc=True, dayfirst=True
        )
    else:
        raise KeyError("Coluna de data de registro não encontrada.")

    if "medicalspecialty_first" not in tele.columns and "medicalspecialty" in tele.columns:
        tele["medicalspecialty_first"] = tele["medicalspecialty"].map(extract_first_specialty)
    else:
        tele["medicalspecialty_first"] = tele["medicalspecialty_first"].map(extract_first_specialty)

    tele["medicalspecialty_first"] = (
        tele["medicalspecialty_first"]
        .astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    tele.loc[tele["medicalspecialty_first"].isin(["None", "nan", ""]), "medicalspecialty_first"] = pd.NA

    tele["medicalspecialty_norm"] = tele["medicalspecialty_first"].map(normalize_specialty)

    tele = tele[tele["medicalspecialty_norm"].notna()].copy()
    tele["month"] = tele["registration_datetime"].dt.to_period("M")

    if "waiting_time_hours" in tele.columns:
        tele["waiting_time_hours"] = pd.to_numeric(tele["waiting_time_hours"], errors="coerce")
    elif "appointments" in tele.columns:
        first_appt = pd.to_datetime(
            tele["appointments"].map(_first_appointment_datetime), errors="coerce", utc=True
        )
        reg = pd.to_datetime(tele["registration_datetime"], errors="coerce", utc=True)
        tele["waiting_time_hours"] = (first_appt - reg).dt.total_seconds() / 3600.0
    else:
        tele["waiting_time_hours"] = np.nan

    tele["waiting_time_days"] = tele["waiting_time_hours"] / 24.0
    return tele


def _subset_with_waiting(tele: pd.DataFrame) -> pd.DataFrame:
    out = tele[tele["waiting_time_hours"].notna()].copy()
    out = out[out["waiting_time_hours"] >= 0].copy()
    if out.empty:
        return out
    upper = out["waiting_time_hours"].quantile(0.95)
    return out[out["waiting_time_hours"] <= upper].copy()


def _save(fig: plt.Figure, stem: Path, *, dpi: int = 180) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.12, facecolor="white", edgecolor="none")
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, **kw)
    fig.savefig(stem.with_suffix(".pdf"), **kw)
    plt.close(fig)


def plot_specialty_over_time(tele: pd.DataFrame, out_dir: Path) -> None:
    top_specialties = tele["medicalspecialty_norm"].value_counts().head(5).index
    data = tele[tele["medicalspecialty_norm"].isin(top_specialties)].copy()

    monthly = data.groupby(["month", "medicalspecialty_norm"]).size().unstack(fill_value=0)
    all_months = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    monthly = monthly.reindex(all_months, fill_value=0)
    monthly.columns.name = None
    monthly.index = monthly.index.astype(str)

    fig, ax = plt.subplots(figsize=(14, 6))
    monthly.plot(ax=ax, marker="o", linewidth=2)
    ax.set_title("Teleconsultas por especialidade ao longo do tempo", fontsize=14)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Número de consultas")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(range(len(monthly.index)))
    ax.set_xticklabels(monthly.index, rotation=45, ha="right")

    for i, col in enumerate(monthly.columns):
        peak_val = monthly[col].max()
        peak_positions = [j for j, v in enumerate(monthly[col].values) if v == peak_val]
        if peak_positions:
            x_pos = peak_positions[-1]
            offset_y = 8 + (i % 3) * 8
            ax.annotate(
                f"{int(peak_val)}",
                (x_pos, peak_val),
                textcoords="offset points",
                xytext=(0, offset_y),
                ha="center",
                fontsize=9,
            )

    ax.legend(title=None)
    plt.tight_layout()
    _save(fig, out_dir / "fig_teleconsultas_por_especialidade_tempo")


def plot_demand_vs_waiting(tele: pd.DataFrame, out_dir: Path) -> None:
    subset = tele[
        tele["medicalspecialty_norm"].notna()
        & (tele["medicalspecialty_norm"].astype(str).str.strip() != "")
    ].copy()

    specialty_summary = (
        subset.groupby("medicalspecialty_norm")
        .agg(
            total_teleconsultas=("medicalspecialty_norm", "size"),
            tempo_espera_mediano_dias=("waiting_time_days", "median"),
        )
    )
    specialty_summary = specialty_summary[specialty_summary["total_teleconsultas"] >= 20]
    specialty_summary = specialty_summary.sort_values("total_teleconsultas", ascending=False)

    if specialty_summary.empty:
        raise ValueError("Sem especialidades com >= 20 casos para demanda x tempo de espera.")

    x_median = specialty_summary["total_teleconsultas"].median()
    y_median = specialty_summary["tempo_espera_mediano_dias"].median()

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(
        specialty_summary["total_teleconsultas"],
        specialty_summary["tempo_espera_mediano_dias"],
        s=85,
        alpha=0.9,
    )

    for specialty, row in specialty_summary.iterrows():
        x = row["total_teleconsultas"]
        y = row["tempo_espera_mediano_dias"]
        dx, dy = LABEL_OFFSETS.get(str(specialty), (6, 6))
        ax.annotate(
            specialty,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7),
            arrowprops=dict(arrowstyle="-", color="gray", lw=0.6, alpha=0.5),
        )

    ax.axvline(
        x=x_median,
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        color="grey",
        label=f"Mediana de demanda = {x_median:.0f}",
    )
    ax.axhline(
        y=y_median,
        linestyle="--",
        linewidth=1.5,
        alpha=0.8,
        color="grey",
        label=f"Mediana de espera = {y_median:.1f} dias",
    )
    ax.set_title("Demanda x tempo de espera por especialidade", fontsize=14)
    ax.set_xlabel("Número de teleconsultas")
    ax.set_ylabel("Tempo de espera mediano (dias)")
    ax.grid(linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()
    _save(fig, out_dir / "fig_demanda_vs_tempo_espera_especialidade")


def _heatmap_pivot(tele: pd.DataFrame) -> pd.DataFrame:
    spec_col = "specialty_label"
    tele = tele.copy()
    tele["month_str"] = tele["registration_datetime"].dt.to_period("M").astype(str)
    pivot = (
        tele.groupby([spec_col, "month_str"])
        .size()
        .reset_index(name="n")
        .pivot(index=spec_col, columns="month_str", values="n")
        .fillna(0)
    )
    return pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]


def _render_heatmap(
    pivot: pd.DataFrame,
    out_dir: Path,
    stem: str,
    *,
    annotated: bool,
) -> None:
    n_rows = len(pivot)
    fig_h = max(6.0, 0.32 * n_rows + 2.0)
    fig_w = max(12.0, 0.45 * pivot.shape[1] + 4.0) if annotated else 12.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    annot_kw = {"size": 7} if annotated else {}
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        annot=annotated,
        fmt=".0f" if annotated else None,
        annot_kws=annot_kw,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Número de solicitações clínicas"},
        ax=ax,
    )
    ax.set_title(HEATMAP_TITLE, fontsize=12)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Especialidade")
    plt.tight_layout()
    _save(fig, out_dir / stem)


def plot_heatmap(
    out_dir: Path,
    *,
    v2_path: Path | None = None,
    status: Literal["any", "completed", "not_canceled", "heatmap_eligible"] = "heatmap_eligible",
) -> int:
    tele = load_v2_full(v2_path, status=status)
    pivot = _heatmap_pivot(tele)
    _render_heatmap(pivot, out_dir, "fig_heatmap_especialidade_tempo", annotated=False)
    _render_heatmap(pivot, out_dir, "fig_heatmap_especialidade_tempo_annotado", annotated=True)
    return len(pivot)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--v2-input",
        type=Path,
        default=None,
        help="CSV da coorte v2 full (default: teleconsultations/internal/..._v2.csv ou fallback data/internal).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {args.input}")

    tele = load_and_prepare(args.input)
    if tele.empty:
        raise ValueError("Nenhum registro com especialidade válida após preparação.")

    plot_specialty_over_time(tele, args.out_dir)
    n_spec_heatmap = plot_heatmap(args.out_dir, v2_path=args.v2_input)

    tele_wait = _subset_with_waiting(tele)
    if tele_wait.empty:
        raise ValueError(
            "Não foi possível derivar tempo de espera (appointments → primeira data). "
            "Verifique a coluna appointments ou forneça waiting_time_hours."
        )
    plot_demand_vs_waiting(tele_wait, args.out_dir)

    print(f"Figuras salvas em: {args.out_dir.resolve()}")
    print(
        f"Heatmap: {n_spec_heatmap} especialidades "
        "(v2 full; completed/inprogress/followup/accepted; com especialidade válida)"
    )
    for stem in (
        "fig_teleconsultas_por_especialidade_tempo",
        "fig_demanda_vs_tempo_espera_especialidade",
        "fig_heatmap_especialidade_tempo",
        "fig_heatmap_especialidade_tempo_annotado",
    ):
        for ext in (".png", ".pdf"):
            p = args.out_dir / f"{stem}{ext}"
            print(f"  {p.name}")


if __name__ == "__main__":
    main()
