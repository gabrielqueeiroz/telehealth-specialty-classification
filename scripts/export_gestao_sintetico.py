"""Gera cópia da planilha de gestão com identificadores fictícios (avaliação de estrutura)."""

from __future__ import annotations

import argparse
import re
import sys
import uuid
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.collect_postgres_snapshot import DEFAULT_BASE_DIR  # noqa: E402
from teleconsultations.gestao_workbook import (  # noqa: E402
    _excel_safe,
    build_gestao_sheets,
    build_gestao_sheets_v2,
)

UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
NS = uuid.UUID("5b8c0a12-4f3e-4c9a-9d71-2e6f0b1a7c44")

KEEP_COL = {
    "especialidade",
    "especialidade_solicitada",
    "especialidade_do_atendimento",
    "especialidade_atendimento",
    "especialidade_mais_solicitada",
    "especialidade_nome",
    "raca",
    "raca_cor",
    "perfil_indigena",
    "sexo",
    "sexo_biologico",
    "estado",
    "estado_atual",
    "tipo_atendimento",
    "tipo_consulta",
    "tipo_desfecho",
    "desfecho",
    "classificacao_de_risco",
    "classificacao_risco",
    "faixa_etaria",
    "paciente_faixa_etaria",
    "como_foi_regulada",
    "categoria_profissional",
    "visao",
    "periodo",
    "ano",
    "mes",
    "indicador",
    "o_que_mede",
    "sinal_observado",
    "categoria",
    "aba",
    "campo",
    "significado",
    "aba_origem",
    "como_foi_selecionado",
}

PII_COL_SUB = (
    "unidade",
    "municipio",
    "polo",
    "dsei",
    "aldeia",
    "etnia",
    "cnes",
    "regulador",
    "teleconsultor",
    "profissional",
    "nome_profissional",
    "id_solicitacao",
)

PLACEHOLDERS = {
    "",
    "nan",
    "none",
    "<na>",
    "nat",
    "(todas)",
    "(todos)",
    "(sem nome)",
    "(sem unidade)",
    "(sem especialidade)",
    "(sem dsei)",
    "(sem polo)",
    "(sem aldeia)",
    "(sem etnia)",
    "historico",
    "total",
    "pessoas cadastradas",
    "solicitações",
    "solicitacoes",
    "solicitação",
    "solicitacao",
}


def _norm_key(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in PLACEHOLDERS:
        return None
    return text


def _is_keep_col(col: str) -> bool:
    return col.strip().lower() in KEEP_COL


def _is_pii_col(col: str) -> bool:
    n = col.strip().lower()
    if _is_keep_col(col):
        return False
    if n.endswith("_estado") or n.endswith("_ibge") or n in {"uf", "estado"}:
        return False
    if n in {"id_solicitacao", "cnes", "unidade_origem_cnes"}:
        return True
    return any(p in n for p in PII_COL_SUB)


def _usable_key(key: str, *, for_substring: bool) -> bool:
    if key is None:
        return False
    if key.lower() in PLACEHOLDERS:
        return False
    if UUID_RE.match(key):
        return True
    if for_substring:
        if len(key) < 5:
            return False
        if key.isdigit() and len(key) < 7:
            return False
        if key.isalpha() and len(key) <= 3:
            return False
    return True


def _fake_uuid(original: str) -> str:
    return str(uuid.uuid5(NS, f"sintetico:{original}"))


def _label(kind: str, i: int) -> str:
    return {
        "unidade": f"Unidade exemplo {i:02d}",
        "municipio": f"Município exemplo {i:02d}",
        "polo": f"Polo exemplo {i:02d}",
        "dsei": f"DSEI exemplo {i:02d}",
        "aldeia": f"Aldeia exemplo {i:02d}",
        "etnia": f"Povo exemplo {i:02d}",
        "cnes": str(8100000 + i),
        "pessoa": f"Profissional exemplo {i:02d}",
        "id": _fake_uuid(str(i)),
        "outro": f"Registro exemplo {i:02d}",
    }.get(kind, f"Item exemplo {i:02d}")


def _kind_for_col(col: str) -> str:
    n = col.lower()
    if "cnes" in n:
        return "cnes"
    if "id_solicitacao" in n or n == "id":
        return "id"
    if "municipio" in n:
        return "municipio"
    if "aldeia" in n:
        return "aldeia"
    if "etnia" in n:
        return "etnia"
    if "polo" in n:
        return "polo"
    if "dsei" in n:
        return "dsei"
    if "unidade" in n:
        return "unidade"
    if any(k in n for k in ("regulador", "teleconsultor", "profissional", "nome")):
        return "pessoa"
    return "outro"


def _collect(sheets: dict[str, pd.DataFrame]) -> dict[str, dict[str, str]]:
    buckets: dict[str, dict[str, str]] = {}
    counters: dict[str, int] = {}
    for df in sheets.values():
        if df is None or df.empty:
            continue
        for col in df.columns:
            if not _is_pii_col(col):
                continue
            kind = _kind_for_col(col)
            bucket = buckets.setdefault(kind, {})
            for raw in df[col].dropna().unique():
                key = _norm_key(raw)
                if key is None or key in bucket:
                    continue
                if not _usable_key(key, for_substring=False):
                    continue
                if UUID_RE.match(key) or kind == "id":
                    bucket[key] = _fake_uuid(key)
                    continue
                if kind == "cnes" and not any(ch.isdigit() for ch in key):
                    continue
                counters[kind] = counters.get(kind, 0) + 1
                bucket[key] = _label(kind, counters[kind])
    return buckets


def _apply_series(series: pd.Series, mapping: dict[str, str]) -> pd.Series:
    def conv(v: object) -> object:
        key = _norm_key(v)
        if key is None:
            return v
        return mapping.get(key, v)

    return series.map(conv)


def _replace_in_text(text: str, replacements: list[tuple[str, str]]) -> str:
    out = text
    for old, new in replacements:
        if old and old in out:
            out = out.replace(old, new)
    return out


def anonymize_sheets(sheets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    buckets = _collect(sheets)
    replacements: list[tuple[str, str]] = []
    seen: set[str] = set()
    exact_all: dict[str, str] = {}
    for mapping in buckets.values():
        exact_all.update(mapping)
        for old, new in mapping.items():
            if old not in seen and old != new and _usable_key(old, for_substring=True):
                seen.add(old)
                replacements.append((old, new))
    replacements.sort(key=lambda x: len(x[0]), reverse=True)

    out: dict[str, pd.DataFrame] = {}
    for name, df in sheets.items():
        if df is None or df.empty:
            out[name] = df
            continue
        work = df.copy()
        for col in work.columns:
            if work[col].dtype == object or str(work[col].dtype) == "string":
                if _is_pii_col(col):
                    kind = _kind_for_col(col)
                    work[col] = _apply_series(work[col], buckets.get(kind, {}))
                    if kind == "id":
                        work[col] = _apply_series(work[col], buckets.get("id", {}))
                elif col.lower() in {"evidencia", "detalhe", "aviso", "significado", "objeto"}:
                    def _text(v: object, _repl=replacements, _exact=exact_all) -> object:
                        key = _norm_key(v)
                        if key is None:
                            return v
                        if key in _exact:
                            return _exact[key]
                        return _replace_in_text(str(v), _repl)

                    work[col] = work[col].map(_text)
                else:
                    sample = work[col].dropna().astype(str)
                    if not sample.empty and sample.map(lambda s: bool(UUID_RE.match(s.strip()))).any():
                        work[col] = _apply_series(
                            work[col],
                            {
                                k: _fake_uuid(k)
                                for k in sample.unique()
                                if UUID_RE.match(str(k).strip())
                            },
                        )
        out[name] = work
    return out


def _aviso() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "aba": "_aviso",
                "campo": "dados_ficticios",
                "significado": (
                    "CÓPIA SINTÉTICA para avaliação de estrutura e qualidade da planilha. "
                    "Nomes de unidades, municípios, DSEI/polo/aldeia, profissionais, CNES e IDs "
                    "foram substituídos por valores fictícios consistentes. "
                    "Volumes, estados, especialidades, tempos e percentuais preservam o formato "
                    "da planilha real, sem identificar pessoas, aldeias ou unidades concretas."
                ),
            }
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "gestao_telessaude_sintetico_avaliacao.xlsx",
    )
    args = parser.parse_args()

    fatos = pd.read_csv(args.base_dir / "analytics" / "latest" / "fatos_solicitacoes.csv", low_memory=False)
    sheets = build_gestao_sheets_v2(fatos, base_dir=args.base_dir)
    legado = build_gestao_sheets(fatos)
    rename_legado = {
        "1 Resumo": "L1 Resumo",
        "2 Funil-SLA": "L2 Funil-SLA",
        "3 Demografia": "L3 Demografia",
        "4 Indigenas": "L4 Indigenas",
        "5 Operacional": "L5 Operacional",
        "6 Desfechos": "L6 Desfechos",
        "7 Atrito": "L7 Atrito",
        "8 Risco": "L8 Risco",
        "9 Base": "L9 Base antiga",
    }
    for old, new in rename_legado.items():
        if old in legado:
            sheets[new] = legado[old]

    if "00 Dicionario" in sheets:
        sheets["00 Dicionario"] = pd.concat(
            [_aviso(), sheets["00 Dicionario"]],
            ignore_index=True,
            sort=False,
        )

    fake = anonymize_sheets(sheets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        for name, df in fake.items():
            safe = name[:31]
            _excel_safe(df if df is not None else pd.DataFrame()).to_excel(
                writer, sheet_name=safe, index=False
            )
            ws = writer.sheets[safe]
            ws.freeze_panes = "A2"
            if df is not None and df.shape[0] > 0 and df.shape[1] > 0:
                ws.auto_filter.ref = ws.dimensions

    latest = args.base_dir / "analytics" / "latest" / "gestao_telessaude_sintetico_avaliacao.xlsx"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_bytes(args.output.read_bytes())
    print(f"[ok] sintetico={args.output}")
    print(f"[ok] copia={latest}")


if __name__ == "__main__":
    main()
