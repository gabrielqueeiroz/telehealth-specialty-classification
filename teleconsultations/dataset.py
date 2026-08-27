"""Carregar export interno e produzir tabelas de treino para especialidades/ontologias."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Literal

import pandas as pd

from .config import INTERNAL_CSV, INTERNAL_PARQUET, PROCESSED_DIR, OPTIONAL_CID10_JSON
from .ontologies.cid10 import load_optional_cid10_index
from .preprocessing.codes import (
    ExtractedCodes,
    codes_to_dict_features,
    extract_text_codes,
    normalize_clinical_text,
)

# Normalizacao de rótulos (reduz variantes administrativas para macroespecialidade)
SPECIALTY_NORMALIZATION_MAP = {
    "Cardiologia": "Cardiologia",
    "Cardiologia - RISCO CIRÚRGICO": "Cardiologia",
    "Cardiologia Geral": "Cardiologia",
    "Endocrinologia": "Endocrinologia",
    "Endocrinologia e Metabologia": "Endocrinologia",
    "Oftalmologia": "Oftalmologia",
    "Oftalmologia Geral": "Oftalmologia",
    "Ortopedia e Traumatologia": "Ortopedia e Traumatologia",
    "Ortopedia e Traumatologia - Adulto": "Ortopedia e Traumatologia",
    "Odontologia": "Odontologia",
    "Teleodontologia": "Odontologia",
    # Grafia canonica alinhada a Neurologia Adulto / Reumatologia Pediátrica
    "Reumatologia adulto": "Reumatologia Adulto",
    "Reumatologia Adulto": "Reumatologia Adulto",
}

# Termos para decidir se "Neurologia" sem faixa etaria tende a pediatria
_NEURO_PED_KEYWORDS = (
    "PEDI",
    "INFANT",
    "CRIAN",
    "LACT",
    "NEONAT",
    "RECEM",
    "RN ",
    "RN,",
    "ADOLESC",
)


def default_text_columns() -> list[str]:
    return [
        "doubts",
        "casedescription",
        "clinicalexam",
        "diagnostichypothesis",
        "medicalprescription",
    ]


def load_internal(
    path: str | Path | None = None,
    prefer_parquet: bool = True,
) -> pd.DataFrame:
    """Lê o dataset interno. Usa Parquet se existir, pyarrow disponível, e prefer_parquet."""
    p = Path(path) if path else None
    if p and p.is_file():
        if p.suffix.lower() == ".parquet":
            return _read_parquet(p)
        return _read_csv(p)
    if prefer_parquet and INTERNAL_PARQUET.is_file():
        try:
            return _read_parquet(INTERNAL_PARQUET)
        except Exception:
            pass
    if INTERNAL_CSV.is_file():
        return _read_csv(INTERNAL_CSV)
    raise FileNotFoundError(
        f"Não foi encontrado export em {INTERNAL_CSV} (nem Parquet em {INTERNAL_PARQUET})"
    )


def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(
        p,
        low_memory=False,
        encoding="utf-8",
        encoding_errors="replace",
    )


def _read_parquet(p: Path) -> pd.DataFrame:
    import pandas as pd  # noqa: F401

    return pd.read_parquet(p)


def build_classification_table(
    df: pd.DataFrame | None = None,
    *,
    label_col: str = "medicalspecialty_first",
    text_cols: list[str] | None = None,
    target_mode: Literal["single", "multi"] = "single",
    status: Literal["any", "completed"] = "completed",
    min_label_count: int = 1,
    with_code_dict: bool = True,
    include_cid10: bool = True,
    normalize_specialties: bool = True,
    split_unspecified_neurology: bool = False,
) -> pd.DataFrame:
    """
    Constroi tabela alinhada ao classificador multiclase.

    - Rótulo:
      - single: coluna `medicalspecialty_first` (ou `label_col`)
      - multi: lista em `medicalspecialty` (parse com literal_eval), em `specialty_labels`
    - Filtra classes com frequência < `min_label_count`.
    - `primary_text`: concatenação dos campos de texto relevantes.
    - `code_dict`: dicionário esparso (DictVectorizer no treino).

    `with_code_dict`: se False, não extrai ontologias (só texto).
    `include_cid10`: quando False, mantém apenas CIAP-2 no `code_dict`.
    `normalize_specialties`: aplica mapeamento para remover variantes redundantes.
    `split_unspecified_neurology`: no modo single, distribui "Neurologia" para
    adulto/pediátrica por heurística textual.
    """
    if df is None:
        df = load_internal()
    text_cols = list(text_cols or default_text_columns())

    out = df.copy()
    if status == "completed" and "status_normalized" in out.columns:
        out = out[out["status_normalized"] == "completed"].copy()

    if target_mode == "single":
        if label_col not in out.columns:
            raise ValueError(f"Coluna de rótulo inexistente: {label_col}")
        out[label_col] = out[label_col].map(_clean_label)
        out = out[out[label_col].notna() & (out[label_col] != "")].copy()
    else:
        if "medicalspecialty" not in out.columns:
            raise ValueError("Coluna 'medicalspecialty' não encontrada para modo multi.")
        out["specialty_labels"] = out["medicalspecialty"].map(_parse_specialty_list)
        out = out[out["specialty_labels"].map(len) > 0].copy()

    tc = [c for c in text_cols if c in out.columns]
    if not tc:
        raise ValueError("Nenhuma coluna de texto de entrada encontrada.")

    def _row_text(row: pd.Series) -> str:
        parts = (row.get(c) for c in tc)
        return normalize_clinical_text(*[p if pd.notna(p) else "" for p in parts])

    out["primary_text"] = out.apply(_row_text, axis=1)
    if normalize_specialties:
        if target_mode == "single":
            out[label_col] = out[label_col].map(_normalize_specialty_label)
            if split_unspecified_neurology:
                out[label_col] = out.apply(
                    lambda r: _resolve_unspecified_neurology(
                        label=r[label_col],
                        clinical_text=r["primary_text"],
                    ),
                    axis=1,
                )
        else:
            out["specialty_labels"] = out["specialty_labels"].map(
                lambda labels: [_normalize_specialty_label(x) for x in labels]
            )
            out["specialty_labels"] = out["specialty_labels"].map(
                lambda labels: sorted(set([x for x in labels if x]))
            )

    if min_label_count > 1:
        if target_mode == "single":
            counts = out[label_col].value_counts()
            keep = set(counts[counts >= min_label_count].index.tolist())
            out = out[out[label_col].isin(keep)].copy()
        else:
            counts_multi = _flatten_counts(out["specialty_labels"])
            keep = set(counts_multi[counts_multi >= min_label_count].index.tolist())
            out["specialty_labels"] = out["specialty_labels"].map(
                lambda labels: [l for l in labels if l in keep]
            )
            out = out[out["specialty_labels"].map(len) > 0].copy()

    out = out[out["primary_text"].str.len() > 0].copy()

    if with_code_dict:
        # Reservado: filtrar contra ontologia CID-10 completa quando necessário.
        load_optional_cid10_index(OPTIONAL_CID10_JSON)
        out["code_dict"] = out["primary_text"].map(
            lambda t: _extract_code_dict(t, include_cid10=include_cid10)
        )
    if target_mode == "single":
        out = out.rename(columns={label_col: "specialty_label"})
    return out


def _clean_label(v) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    s = s.replace("  ", " ")
    return s or None


def _normalize_specialty_label(label: str | None) -> str | None:
    c = _clean_label(label)
    if not c:
        return c
    return SPECIALTY_NORMALIZATION_MAP.get(c, c)


def _resolve_unspecified_neurology(*, label: str | None, clinical_text: str) -> str | None:
    """
    Converte "Neurologia" generica para Adulto/Pediátrica.
    Regra:
    - se texto contem pistas pediátricas -> Neurologia Pediátrica
    - caso contrario -> Neurologia Adulto (fallback operacional)
    """
    c = _clean_label(label)
    if c != "Neurologia":
        return c
    txt = (clinical_text or "").upper()
    if any(k in txt for k in _NEURO_PED_KEYWORDS):
        return "Neurologia Pediátrica"
    return "Neurologia Adulto"


def _parse_specialty_list(v) -> list[str]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return []
    raw = str(v).strip()
    if not raw:
        return []
    labels: list[str] = []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            labels = [_clean_label(x) for x in parsed]
        else:
            labels = [_clean_label(parsed)]
    except Exception:
        # fallback conservador para strings fora do padrão
        labels = [_clean_label(x) for x in raw.split(";")]
    return [x for x in labels if x]


def _flatten_counts(series_of_lists: pd.Series) -> pd.Series:
    values: list[str] = []
    for labels in series_of_lists:
        values.extend(labels)
    return pd.Series(values).value_counts()


def _extract_code_dict(text: str, *, include_cid10: bool) -> dict[str, int]:
    ext = extract_text_codes(text)
    if include_cid10:
        return codes_to_dict_features(ext)
    ciap_only = ExtractedCodes(ciap=ext.ciap, cid10=set())
    return codes_to_dict_features(ciap_only)
