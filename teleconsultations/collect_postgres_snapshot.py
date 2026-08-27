"""
Coleta idempotente do PostgreSQL telessaude (plataforma nova).

Segunda base, isolada da coleta Firestore em `data/`.
Camadas: raw / internal / research + analytics (CSV/Parquet).

Características:
- Incremental por watermark temporal (por tabela)
- Deduplicação por chave primária `id`
- Exclui colunas binárias (bytea) e segredos (senha_hash)
- Export analytics densificado para EDA mensal

Uso:
  # variáveis PG* no ambiente ou arquivo .env
  python teleconsultations/collect_postgres_snapshot.py
  python teleconsultations/collect_postgres_snapshot.py --full-refresh
  python teleconsultations/collect_postgres_snapshot.py --datasets solicitacoes_consulta unidades_saude
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:  # optional
    def load_dotenv(*_a, **_k):  # type: ignore
        return False


REPO = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = REPO / "data_pg"

# Datasets operacionais / dimensões para analytics.
# exclude_cols: nunca baixadas (binário/segredo).
# watermark: coluna temporal preferida para incremental.
DATASET_SPECS: dict[str, dict[str, Any]] = {
    "solicitacoes_consulta": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "pacientes": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "pacientes",
    },
    "unidades_saude": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "unidades",
    },
    "especialidades": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "catalogos",
    },
    "usuarios": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "profissionais",
    },
    "pessoas": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": ["senha_hash"],
        "group": "profissionais",
    },
    "perfis": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "profissionais",
    },
    "usuarios_perfis": {
        "pk": "id",
        "watermark": None,  # sem timestamp; full merge por pk
        "exclude_cols": [],
        "group": "profissionais",
    },
    "profissionais_envolvidos_solicitacao": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "desfechos_atendimento": {
        "pk": "id",
        "watermark": "data_conclusao",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "historico_status_solicitacoes": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "consultas_marcadas": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "calendarios": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "anexos_solicitacoes": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": ["arquivo"],
        "group": "teleconsultas",
    },
    "anexos_pacientes": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": ["arquivo"],
        "group": "pacientes",
    },
    "anexos_desfecho": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": ["arquivo"],
        "group": "teleconsultas",
    },
    "mensagens_chat_solicitacao": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": [],
        "group": "teleconsultas",
    },
    "municipios": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "geografia",
    },
    "polos": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "geografia",
    },
    "areas": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "geografia",
    },
    "aldeias": {
        "pk": "id",
        "watermark": None,
        "exclude_cols": [],
        "group": "geografia",
    },
    "etnias_indigenas": {
        "pk": "id",
        "watermark": None,
        "exclude_cols": [],
        "group": "catalogos",
    },
    "nacionalidades": {
        "pk": "id",
        "watermark": None,
        "exclude_cols": [],
        "group": "catalogos",
    },
    "hipoteses_diagnosticas": {
        "pk": "id",
        "watermark": "atualizado_em",
        "exclude_cols": [],
        "group": "catalogos",
    },
    "hipoteses_solicitacao": {
        "table": '_HipoteseDiagnosticaToSolicitacaoConsulta',
        "pk": None,  # composite A+B
        "watermark": None,
        "exclude_cols": [],
        "group": "teleconsultas",
        "composite_pk": ["A", "B"],
    },
    "logs_auditoria": {
        "pk": "id",
        "watermark": "criado_em",
        "exclude_cols": [],
        "group": "auditoria",
    },
}

# Tokens de PII para camada research (além de exclusões hard).
PII_DROP_TOKENS = [
    "nome",
    "name",
    "cpf",
    "cns",
    "rg",
    "documento",
    "email",
    "celular",
    "telefone",
    "phone",
    "endereco",
    "address",
    "cep",
    "bairro",
    "complemento",
    "nascimento",
    "mae",
    "pai",
    "responsavel",
    "senha",
    "password",
    "hash",
]

# Texto clínico livre: mantido em internal; research mantém para EDA sob termo.
# Conteúdo de chat: removido da research.
RESEARCH_DROP_EXACT = {
    "conteudo",  # mensagens_chat
    "informacoes_extras",
    "medico_solicitante",
    "registro_profissional",
    "ip",
    "user_agent",
}


@dataclass
class CollectionResult:
    dataset: str
    group: str
    n_fetched: int
    n_new_or_updated: int
    n_raw_after_merge: int
    watermark_field: str | None
    watermark_value: str | None
    raw_csv: Path
    internal_csv: Path
    research_csv: Path


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.replace(r"[^\w]+", "_", regex=True)
        .str.strip("_")
        .str.lower()
    )
    return out


def _load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"source": "postgres_telessaude", "datasets": {}, "last_run_at": None}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


def _pg_connect():
    import psycopg2

    missing = [k for k in ("PGHOST", "PGUSER", "PGPASSWORD", "PGDATABASE") if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            "Variáveis ausentes: "
            + ", ".join(missing)
            + ". Configure .env (veja .env.example) ou exporte PGHOST/PGUSER/PGPASSWORD/PGDATABASE."
        )
    return psycopg2.connect(
        host=os.environ["PGHOST"],
        port=os.environ.get("PGPORT", "5432"),
        user=os.environ["PGUSER"],
        password=os.environ["PGPASSWORD"],
        dbname=os.environ["PGDATABASE"],
        connect_timeout=30,
    )


def _list_columns(conn, table: str) -> list[tuple[str, str]]:
    """Return [(column_name, udt_name), ...] for public.table."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name, udt_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position
            """,
            (table,),
        )
        return [(r[0], r[1]) for r in cur.fetchall()]


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _fetch_dataset(
    conn,
    *,
    dataset: str,
    spec: dict[str, Any],
    previous_watermark: str | None,
    full_refresh: bool,
) -> pd.DataFrame:
    table = spec.get("table", dataset)
    cols = _list_columns(conn, table)
    if not cols:
        raise ValueError(f"Tabela inexistente: public.{table}")

    exclude = set(spec.get("exclude_cols") or [])
    select_cols = [c for c, udt in cols if c not in exclude and udt != "bytea"]
    if not select_cols:
        return pd.DataFrame()

    select_exprs = []
    for c, udt in cols:
        if c not in select_cols:
            continue
        qi = _quote_ident(c)
        if udt == "jsonb":
            select_exprs.append(f"{qi}::text AS {qi}")
        else:
            select_exprs.append(qi)

    sql = f"SELECT {', '.join(select_exprs)} FROM {_quote_ident(table)}"
    params: tuple[Any, ...] = ()
    wm = spec.get("watermark")
    if wm and not full_refresh and previous_watermark:
        sql += (
            f" WHERE {_quote_ident(wm)} IS NULL"
            f" OR {_quote_ident(wm)} > %s::timestamp"
        )
        params = (previous_watermark,)

    with conn.cursor() as cur:
        cur.execute(sql, params)
        col_names = [d[0] for d in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame.from_records(rows, columns=col_names)


def _merge_idempotent(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
    *,
    pk: str | None,
    composite_pk: list[str] | None,
    watermark_field: str | None,
) -> pd.DataFrame:
    if existing.empty:
        base = incoming.copy()
    elif incoming.empty:
        base = existing.copy()
    else:
        # alinhar colunas
        all_cols = list(dict.fromkeys([*existing.columns.tolist(), *incoming.columns.tolist()]))
        existing = existing.reindex(columns=all_cols)
        incoming = incoming.reindex(columns=all_cols)
        base = pd.concat([existing, incoming], axis=0, ignore_index=True)

    if base.empty:
        return base

    if composite_pk:
        keys = [c for c in composite_pk if c in base.columns]
        if not keys:
            return base.drop_duplicates().reset_index(drop=True)
        work = base.copy()
        if watermark_field and watermark_field in work.columns:
            work["_wm"] = pd.to_datetime(work[watermark_field], errors="coerce")
            work = work.sort_values(by=[*keys, "_wm"], ascending=[True] * len(keys) + [True], na_position="first")
            work = work.drop_duplicates(subset=keys, keep="last").drop(columns=["_wm"])
        else:
            work = work.drop_duplicates(subset=keys, keep="last")
        return work.reset_index(drop=True)

    if pk and pk in base.columns:
        work = base.copy()
        if watermark_field and watermark_field in work.columns:
            work["_wm"] = pd.to_datetime(work[watermark_field], errors="coerce")
            work = work.sort_values(by=[pk, "_wm"], ascending=[True, True], na_position="first")
            work = work.drop_duplicates(subset=[pk], keep="last").drop(columns=["_wm"])
        else:
            work = work.drop_duplicates(subset=[pk], keep="last")
        return work.reset_index(drop=True)

    return base.drop_duplicates().reset_index(drop=True)


def _sanitize_research(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    to_drop: list[str] = []
    for col in df.columns:
        lower = col.lower()
        if lower in RESEARCH_DROP_EXACT:
            to_drop.append(col)
            continue
        if any(tok in lower for tok in PII_DROP_TOKENS):
            to_drop.append(col)
    out = df.drop(columns=sorted(set(to_drop)), errors="ignore").copy()
    if to_drop:
        out["_research_dropped_columns"] = json.dumps(sorted(set(to_drop)), ensure_ascii=False)
    return out


def collect_one(
    *,
    conn,
    dataset: str,
    spec: dict[str, Any],
    base_dir: Path,
    state_entry: dict[str, Any] | None,
    full_refresh: bool,
) -> CollectionResult:
    raw_dir = base_dir / "raw"
    internal_dir = base_dir / "internal"
    research_dir = base_dir / "research"
    for d in (raw_dir, internal_dir, research_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_csv = raw_dir / f"{dataset}_raw.csv"
    internal_csv = internal_dir / f"{dataset}_internal.csv"
    research_csv = research_dir / f"{dataset}_research.csv"

    prev_wm = None if full_refresh else (state_entry or {}).get("watermark_value")
    fetched = _fetch_dataset(
        conn,
        dataset=dataset,
        spec=spec,
        previous_watermark=prev_wm,
        full_refresh=full_refresh,
    )
    n_fetched = int(len(fetched))

    existing = pd.DataFrame() if full_refresh else _read_existing(raw_csv)
    # raw merge uses original column names from PG (before standardize)
    # but existing CSV may already be standardized from previous runs.
    # Standardize both sides for stable merge.
    fetched_std = _standardize_columns(fetched) if not fetched.empty else fetched
    existing_std = _standardize_columns(existing) if not existing.empty else existing

    pk = spec.get("pk")
    composite = spec.get("composite_pk")
    # after standardize, composite A,B -> a,b; pk id stays id
    pk_std = pk.lower() if isinstance(pk, str) else None
    composite_std = [c.lower() for c in composite] if composite else None
    wm = spec.get("watermark")
    wm_std = wm.lower() if isinstance(wm, str) else None

    # Map junction columns after standardize
    if dataset == "hipoteses_solicitacao" and not fetched_std.empty:
        # Prisma join table A/B -> a/b after standardize; rename for clarity in internal
        pass

    merged = _merge_idempotent(
        existing_std,
        fetched_std,
        pk=pk_std,
        composite_pk=composite_std,
        watermark_field=wm_std,
    )

    if dataset == "hipoteses_solicitacao" and not merged.empty:
        rename = {}
        if "a" in merged.columns:
            rename["a"] = "hipotese_diagnostica_id"
        if "b" in merged.columns:
            rename["b"] = "solicitacao_id"
        merged = merged.rename(columns=rename)

    watermark_value = None
    if wm_std and wm_std in merged.columns and not merged.empty:
        series = pd.to_datetime(merged[wm_std], errors="coerce").dropna()
        if len(series):
            watermark_value = series.max().isoformat()

    internal = merged.copy()
    internal["_source"] = "postgres_telessaude"
    internal["_ingested_at"] = _now_utc_iso()
    research = _sanitize_research(internal)

    merged.to_csv(raw_csv, index=False, encoding="utf-8")
    internal.to_csv(internal_csv, index=False, encoding="utf-8")
    research.to_csv(research_csv, index=False, encoding="utf-8")

    return CollectionResult(
        dataset=dataset,
        group=str(spec.get("group", "outros")),
        n_fetched=n_fetched,
        n_new_or_updated=n_fetched,
        n_raw_after_merge=int(len(merged)),
        watermark_field=wm_std,
        watermark_value=watermark_value,
        raw_csv=raw_csv,
        internal_csv=internal_csv,
        research_csv=research_csv,
    )


def _safe_read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


# Textos clínicos / campos sensíveis — removidos da camada de gestão.
CLINICAL_TEXT_COLS = {
    "motivo_consulta",
    "descricao_caso",
    "exame_fisico",
    "medicacao_tratamento",
    "observacoes_agenda",
    "motivo_recusa",
    "motivo_pendencia",
    "hipoteses_diagnosticas_descricao",
    "validacao_secoes",
    "descricao",  # desfechos / perfis / areas
    "conteudo",  # chat
    "motivo",  # historico_status
    "medico_solicitante",
    "registro_profissional",
    "informacoes_extras",
    "jitsi_room_id",
    "nome_original",  # anexos
}

# Identificadores nominais / rastreáveis — não necessários para macro gestão.
ID_COLS_DROP = {
    "paciente_id",
    "solicitante_id",
    "regulador_id",
    "usuario_id",
    "pessoa_id",
    "autor_id",
    "criado_por_id",
    "numero_protocolo",
    "ip",
    "user_agent",
    "metadados",
}


def _age_band(age: float | None) -> str | None:
    if age is None or (isinstance(age, float) and pd.isna(age)):
        return None
    try:
        a = float(age)
    except (TypeError, ValueError):
        return None
    if a < 0:
        return None
    if a < 18:
        return "0-17"
    if a < 40:
        return "18-39"
    if a < 60:
        return "40-59"
    return "60+"


def _perfil_indigena_from_raca(raca: Any) -> str | None:
    if raca is None or (isinstance(raca, float) and pd.isna(raca)):
        return None
    s = str(raca).strip().upper()
    if s == "INDIGENA":
        return "INDIGENA_ALDEADO"
    if s == "INDIGENA_NAO_ALDEADO":
        return "INDIGENA_NAO_ALDEADO"
    if s in {"", "NAN", "NONE"}:
        return None
    return "NAO_INDIGENA"


def _clear_analytics_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for p in path.iterdir():
        if p.is_file():
            try:
                p.unlink()
            except PermissionError:
                # Excel aberto no Windows: não aborta a regeneração
                continue


def _macro_select(df: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    cols = [c for c in keep if c in df.columns]
    return df.loc[:, cols].copy()


def export_analytics(base_dir: Path, stamp: str | None = None) -> dict[str, Any]:
    """Camada macro para gestão: sem textos clínicos e sem PII rastreável."""
    internal = base_dir / "internal"
    analytics_latest = base_dir / "analytics" / "latest"
    _clear_analytics_dir(analytics_latest)
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    snap = base_dir / "analytics" / "snapshots" / stamp
    _clear_analytics_dir(snap)

    sol = _safe_read(internal / "solicitacoes_consulta_internal.csv")
    esp = _safe_read(internal / "especialidades_internal.csv")
    uni = _safe_read(internal / "unidades_saude_internal.csv")
    mun = _safe_read(internal / "municipios_internal.csv")
    pac = _safe_read(internal / "pacientes_internal.csv")
    polos = _safe_read(internal / "polos_internal.csv")
    etnias = _safe_read(internal / "etnias_indigenas_internal.csv")
    usu = _safe_read(internal / "usuarios_internal.csv")
    des = _safe_read(internal / "desfechos_atendimento_internal.csv")
    hist = _safe_read(internal / "historico_status_solicitacoes_internal.csv")
    cm = _safe_read(internal / "consultas_marcadas_internal.csv")
    cal = _safe_read(internal / "calendarios_internal.csv")
    envol = _safe_read(internal / "profissionais_envolvidos_solicitacao_internal.csv")
    anex_sol = _safe_read(internal / "anexos_solicitacoes_internal.csv")
    msg = _safe_read(internal / "mensagens_chat_solicitacao_internal.csv")

    outputs: dict[str, Any] = {}
    fatos = pd.DataFrame()

    # --- fato principal: solicitacoes (macro) ---
    if not sol.empty:
        out = sol.copy()
        if not esp.empty and "especialidade_solicitada_id" in out.columns:
            esp_s = esp.rename(
                columns={
                    "id": "especialidade_solicitada_id",
                    "nome": "especialidade_nome",
                    "tipo": "especialidade_tipo",
                }
            )
            cols = [
                c
                for c in [
                    "especialidade_solicitada_id",
                    "especialidade_nome",
                    "especialidade_tipo",
                ]
                if c in esp_s.columns
            ]
            out = out.merge(esp_s[cols], on="especialidade_solicitada_id", how="left")
        if not uni.empty and "unidade_origem_id" in out.columns:
            uni_s = uni.rename(
                columns={
                    "id": "unidade_origem_id",
                    "nome": "unidade_origem_nome",
                    "cnes": "unidade_origem_cnes",
                    "municipio_id": "unidade_municipio_id",
                    "tipo_unidade": "unidade_tipo",
                }
            )
            cols = [
                c
                for c in [
                    "unidade_origem_id",
                    "unidade_origem_nome",
                    "unidade_origem_cnes",
                    "unidade_municipio_id",
                    "unidade_tipo",
                ]
                if c in uni_s.columns
            ]
            out = out.merge(uni_s[cols], on="unidade_origem_id", how="left")
            if not mun.empty and "unidade_municipio_id" in out.columns:
                mun_s = mun.rename(
                    columns={
                        "id": "unidade_municipio_id",
                        "nome": "municipio_nome",
                        "estado": "municipio_estado",
                        "codigo": "municipio_ibge",
                    }
                )
                cols = [
                    c
                    for c in [
                        "unidade_municipio_id",
                        "municipio_nome",
                        "municipio_estado",
                        "municipio_ibge",
                    ]
                    if c in mun_s.columns
                ]
                out = out.merge(mun_s[cols], on="unidade_municipio_id", how="left")

        if not pac.empty and "paciente_id" in out.columns:
            keep_pac = [
                c
                for c in [
                    "id",
                    "data_nascimento",
                    "sexo_biologico",
                    "raca",
                    "status",
                    "etnia_id",
                    "dsei_id",
                    "polo_id",
                    "aldeia_nome",
                ]
                if c in pac.columns
            ]
            pac_s = pac[keep_pac].rename(
                columns={
                    "id": "paciente_id",
                    "status": "paciente_status",
                    "aldeia_nome": "paciente_aldeia_nome",
                }
            )
            if not etnias.empty and "etnia_id" in pac_s.columns:
                etn_s = etnias.rename(columns={"id": "etnia_id", "nome": "paciente_etnia_nome"})
                cols = [c for c in ["etnia_id", "paciente_etnia_nome"] if c in etn_s.columns]
                pac_s = pac_s.merge(etn_s[cols], on="etnia_id", how="left")
            if not polos.empty and "polo_id" in pac_s.columns:
                pol_s = polos.rename(columns={"id": "polo_id", "nome": "paciente_polo_nome"})
                cols = [c for c in ["polo_id", "paciente_polo_nome"] if c in pol_s.columns]
                pac_s = pac_s.merge(pol_s[cols], on="polo_id", how="left")
            if not uni.empty and "dsei_id" in pac_s.columns:
                dsei_s = uni.rename(columns={"id": "dsei_id", "nome": "paciente_dsei_nome"})
                cols = [c for c in ["dsei_id", "paciente_dsei_nome"] if c in dsei_s.columns]
                pac_s = pac_s.merge(dsei_s[cols], on="dsei_id", how="left")
            pac_s = pac_s.drop(
                columns=[c for c in ["etnia_id", "dsei_id", "polo_id"] if c in pac_s.columns],
                errors="ignore",
            )
            out = out.merge(pac_s, on="paciente_id", how="left")
            if "data_nascimento" in out.columns and "criado_em" in out.columns:
                dn = pd.to_datetime(out["data_nascimento"], errors="coerce")
                cr = pd.to_datetime(out["criado_em"], errors="coerce")
                age = (cr - dn).dt.days / 365.25
                out["paciente_faixa_etaria"] = age.map(_age_band)
                out = out.drop(columns=["data_nascimento"], errors="ignore")
            # perfil indígena (macro): INDIGENA ≈ aldeado no cadastro
            if "raca" in out.columns:
                out["perfil_indigena"] = out["raca"].map(_perfil_indigena_from_raca)

        # flags operacionais derivados
        if "enviado_em" in out.columns:
            out["foi_enviada"] = out["enviado_em"].notna()
        if "data_regulacao" in out.columns:
            out["foi_regulada"] = out["data_regulacao"].notna()
        if "criado_em" in out.columns:
            criado = pd.to_datetime(out["criado_em"], errors="coerce")
            out["ano_mes"] = criado.dt.strftime("%Y-%m")
            out["ano_semana"] = criado.dt.strftime("%G-W%V")
            if "data_regulacao" in out.columns:
                reg = pd.to_datetime(out["data_regulacao"], errors="coerce")
                out["dias_ate_regulacao"] = (reg - criado).dt.total_seconds() / 86400.0
                out["dias_ate_regulacao"] = out["dias_ate_regulacao"].round(1)
            if "prazo_limite" in out.columns and "data_regulacao" in out.columns:
                prazo = pd.to_datetime(out["prazo_limite"], errors="coerce")
                reg = pd.to_datetime(out["data_regulacao"], errors="coerce")
                out["regulado_apos_prazo"] = (reg.notna() & prazo.notna() & (reg > prazo))
                out["tem_prazo_limite"] = prazo.notna()

        # desfecho (só tipo + data; sem descrição clínica)
        if not des.empty and "solicitacao_id" in des.columns:
            des_s = des.rename(
                columns={
                    "tipo_desfecho": "tipo_desfecho",
                    "data_conclusao": "data_conclusao",
                }
            )
            cols = [
                c
                for c in ["solicitacao_id", "tipo_desfecho", "data_conclusao"]
                if c in des_s.columns
            ]
            # 1 desfecho por solicitação (mais recente)
            des_s = des_s[cols].copy()
            if "data_conclusao" in des_s.columns:
                des_s["_ord"] = pd.to_datetime(des_s["data_conclusao"], errors="coerce")
                des_s = des_s.sort_values("_ord").drop_duplicates("solicitacao_id", keep="last")
                des_s = des_s.drop(columns=["_ord"], errors="ignore")
            else:
                des_s = des_s.drop_duplicates("solicitacao_id", keep="last")
            out = out.merge(des_s, left_on="id", right_on="solicitacao_id", how="left")
            out = out.drop(columns=["solicitacao_id"], errors="ignore")
            out["foi_concluida"] = out["tipo_desfecho"].notna() if "tipo_desfecho" in out.columns else False

        # atrito operacional (flags; sem texto de motivo)
        if "status" in out.columns:
            out["foi_cancelada"] = out["status"].astype(str).str.upper().eq("CANCELADA")
        if not hist.empty and "solicitacao_id" in hist.columns:
            pend_mask = pd.Series(False, index=hist.index)
            for col in ["status_anterior", "status_novo"]:
                if col in hist.columns:
                    pend_mask = pend_mask | hist[col].astype(str).str.contains(
                        "PENDENTE", case=False, na=False
                    )
            teve_pend_ids = set(hist.loc[pend_mask, "solicitacao_id"].dropna().astype(str))
            out["teve_pendencia"] = out["id"].astype(str).isin(teve_pend_ids)

            # datas de estágio via histórico (primeira ocorrência)
            h = hist.copy()
            h["_ts"] = pd.to_datetime(h.get("criado_em"), errors="coerce")
            if "status_novo" in h.columns:
                h["_st"] = h["status_novo"].astype(str).str.upper()
                first_apr = (
                    h.loc[h["_st"].eq("APROVADA")]
                    .sort_values("_ts")
                    .drop_duplicates("solicitacao_id", keep="first")
                    [["solicitacao_id", "_ts"]]
                    .rename(columns={"_ts": "data_aprovacao"})
                )
                first_ag = (
                    h.loc[h["_st"].eq("AGENDADA")]
                    .sort_values("_ts")
                    .drop_duplicates("solicitacao_id", keep="first")
                    [["solicitacao_id", "_ts"]]
                    .rename(columns={"_ts": "data_agendamento_hist"})
                )
                first_real = (
                    h.loc[h["_st"].eq("REALIZADA")]
                    .sort_values("_ts")
                    .drop_duplicates("solicitacao_id", keep="first")
                    [["solicitacao_id", "_ts"]]
                    .rename(columns={"_ts": "data_atendimento_hist"})
                )
                out = out.merge(first_apr, left_on="id", right_on="solicitacao_id", how="left")
                out = out.drop(columns=["solicitacao_id"], errors="ignore")
                out = out.merge(first_ag, left_on="id", right_on="solicitacao_id", how="left")
                out = out.drop(columns=["solicitacao_id"], errors="ignore")
                out = out.merge(first_real, left_on="id", right_on="solicitacao_id", how="left")
                out = out.drop(columns=["solicitacao_id"], errors="ignore")
        elif "pendencia_resolvida" in out.columns:
            out["teve_pendencia"] = out["pendencia_resolvida"].fillna(False).astype(bool)
        if "motivo_recusa" in out.columns:
            out["tem_motivo_recusa"] = out["motivo_recusa"].notna() & (
                out["motivo_recusa"].astype(str).str.strip() != ""
            )

        # slot de agenda (calendarios via consultas_marcadas) + data_agendamento
        if not cm.empty and "solicitacao_id" in cm.columns:
            cm_s = cm.copy()
            cm_s["_cm_ts"] = pd.to_datetime(cm_s.get("criado_em"), errors="coerce")
            if not cal.empty and "calendario_id" in cm_s.columns and "id" in cal.columns:
                cal_s = cal.rename(columns={"id": "calendario_id"})
                keep_cal = [c for c in ["calendario_id", "data_inicio", "data_fim"] if c in cal_s.columns]
                cm_s = cm_s.merge(cal_s[keep_cal], on="calendario_id", how="left")
            cm_s = cm_s.sort_values("_cm_ts")
            first_cm = cm_s.drop_duplicates("solicitacao_id", keep="first")
            rename_cm = {
                "criado_em": "data_agendamento_cm",
                "data_inicio": "data_slot",
            }
            cols_cm = ["solicitacao_id"] + [
                c for c in ["criado_em", "data_inicio"] if c in first_cm.columns
            ]
            cm_join = first_cm[cols_cm].rename(
                columns={k: v for k, v in rename_cm.items() if k in first_cm.columns}
            )
            out = out.merge(cm_join, left_on="id", right_on="solicitacao_id", how="left")
            out = out.drop(columns=["solicitacao_id"], errors="ignore")

        # consolidar datas de agendamento / atendimento
        ag_hist = pd.to_datetime(out.get("data_agendamento_hist"), errors="coerce") if "data_agendamento_hist" in out.columns else None
        ag_cm = pd.to_datetime(out.get("data_agendamento_cm"), errors="coerce") if "data_agendamento_cm" in out.columns else None
        if ag_hist is not None and ag_cm is not None:
            out["data_agendamento"] = ag_hist.fillna(ag_cm)
        elif ag_hist is not None:
            out["data_agendamento"] = ag_hist
        elif ag_cm is not None:
            out["data_agendamento"] = ag_cm

        if "data_slot" in out.columns:
            out["data_slot"] = pd.to_datetime(out["data_slot"], errors="coerce")

        at_hist = (
            pd.to_datetime(out.get("data_atendimento_hist"), errors="coerce")
            if "data_atendimento_hist" in out.columns
            else None
        )
        at_conc = (
            pd.to_datetime(out.get("data_conclusao"), errors="coerce")
            if "data_conclusao" in out.columns
            else None
        )
        if at_hist is not None and at_conc is not None:
            out["data_atendimento"] = at_hist.fillna(at_conc)
        elif at_hist is not None:
            out["data_atendimento"] = at_hist
        elif at_conc is not None:
            out["data_atendimento"] = at_conc

        out["foi_agendada"] = (
            out["data_agendamento"].notna() if "data_agendamento" in out.columns else False
        )

        # dias até agendamento / atendimento
        if "criado_em" in out.columns:
            criado = pd.to_datetime(out["criado_em"], errors="coerce")
            reg = (
                pd.to_datetime(out["data_regulacao"], errors="coerce")
                if "data_regulacao" in out.columns
                else pd.Series(pd.NaT, index=out.index)
            )
            aprov = (
                pd.to_datetime(out["data_aprovacao"], errors="coerce")
                if "data_aprovacao" in out.columns
                else pd.Series(pd.NaT, index=out.index)
            )
            if "data_agendamento" in out.columns:
                ag = pd.to_datetime(out["data_agendamento"], errors="coerce")
                # Nesta plataforma data_regulacao ≈ instante do AGENDADA;
                # o intervalo útil é APROVADA → AGENDADA (fallback: criação → agenda).
                base_ag = aprov.fillna(criado)
                out["dias_ate_agendamento"] = ((ag - base_ag).dt.total_seconds() / 86400.0).round(1)
            if "data_atendimento" in out.columns:
                at = pd.to_datetime(out["data_atendimento"], errors="coerce")
                slot = (
                    pd.to_datetime(out["data_slot"], errors="coerce")
                    if "data_slot" in out.columns
                    else pd.Series(pd.NaT, index=out.index)
                )
                ag = (
                    pd.to_datetime(out["data_agendamento"], errors="coerce")
                    if "data_agendamento" in out.columns
                    else pd.Series(pd.NaT, index=out.index)
                )
                # preferência: slot → agendamento → regulação → criação
                base_at = slot.fillna(ag).fillna(reg).fillna(criado)
                out["dias_ate_atendimento"] = ((at - base_at).dt.total_seconds() / 86400.0).round(1)

        out = out.drop(
            columns=[
                c
                for c in [
                    "data_agendamento_hist",
                    "data_agendamento_cm",
                    "data_atendimento_hist",
                ]
                if c in out.columns
            ],
            errors="ignore",
        )

        # anexos / mensagens por solicitação (volumes, sem conteúdo)
        if not anex_sol.empty and "solicitacao_id" in anex_sol.columns:
            n_anx = (
                anex_sol.groupby("solicitacao_id")
                .size()
                .rename("n_anexos")
                .reset_index()
            )
            out = out.merge(n_anx, left_on="id", right_on="solicitacao_id", how="left")
            out = out.drop(columns=["solicitacao_id"], errors="ignore")
            out["n_anexos"] = out["n_anexos"].fillna(0).astype(int)
        if not msg.empty and "solicitacao_id" in msg.columns:
            n_msg = (
                msg.groupby("solicitacao_id").size().rename("n_mensagens").reset_index()
            )
            out = out.merge(n_msg, left_on="id", right_on="solicitacao_id", how="left")
            out = out.drop(columns=["solicitacao_id"], errors="ignore")
            out["n_mensagens"] = out["n_mensagens"].fillna(0).astype(int)

        keep_fato = [
            "id",
            "status",
            "tipo_consulta",
            "classificacao_risco",
            "intencao_agendamento",
            "pendencia_resolvida",
            "especialidade_nome",
            "especialidade_tipo",
            "unidade_origem_nome",
            "unidade_origem_cnes",
            "unidade_tipo",
            "municipio_nome",
            "municipio_estado",
            "municipio_ibge",
            "sexo_biologico",
            "raca",
            "perfil_indigena",
            "paciente_status",
            "paciente_faixa_etaria",
            "paciente_dsei_nome",
            "paciente_polo_nome",
            "paciente_aldeia_nome",
            "paciente_etnia_nome",
            "criado_em",
            "atualizado_em",
            "enviado_em",
            "data_regulacao",
            "em_analise_em",
            "prazo_limite",
            "periodo_especifico_inicio",
            "periodo_especifico_fim",
            "foi_enviada",
            "foi_regulada",
            "foi_agendada",
            "foi_concluida",
            "foi_cancelada",
            "teve_pendencia",
            "tem_motivo_recusa",
            "tem_prazo_limite",
            "regulado_apos_prazo",
            "tipo_desfecho",
            "data_conclusao",
            "data_aprovacao",
            "data_agendamento",
            "data_slot",
            "data_atendimento",
            "ano_mes",
            "ano_semana",
            "dias_ate_regulacao",
            "dias_ate_agendamento",
            "dias_ate_atendimento",
            "n_anexos",
            "n_mensagens",
        ]
        fatos = _macro_select(out, keep_fato)
        # guarda-chuva: nunca exportar texto clínico / ids nominais
        leak = [
            c
            for c in fatos.columns
            if c in CLINICAL_TEXT_COLS or c in ID_COLS_DROP
        ]
        if leak:
            fatos = fatos.drop(columns=leak, errors="ignore")
        path = analytics_latest / "fatos_solicitacoes"
        _write_analytics(fatos, path)
        outputs["fatos_solicitacoes"] = str(path)

    # --- desfechos (sem descrição clínica) ---
    if not des.empty:
        keep_des = ["id", "solicitacao_id", "tipo_desfecho", "data_conclusao"]
        des_m = _macro_select(des, keep_des)
        if not fatos.empty and "id" in fatos.columns:
            des_m = des_m.merge(
                fatos[
                    [
                        c
                        for c in [
                            "id",
                            "especialidade_nome",
                            "municipio_nome",
                            "status",
                            "ano_mes",
                        ]
                        if c in fatos.columns
                    ]
                ].rename(columns={"id": "solicitacao_id", "status": "status_solicitacao"}),
                on="solicitacao_id",
                how="left",
            )
        des_m = des_m.drop(columns=["solicitacao_id"], errors="ignore")
        path = analytics_latest / "fatos_desfechos"
        _write_analytics(des_m, path)
        outputs["fatos_desfechos"] = str(path)

    # --- transições de status (sem motivo / usuário) ---
    if not hist.empty:
        keep_h = ["status_anterior", "status_novo", "criado_em", "solicitacao_id"]
        hist_m = _macro_select(hist, keep_h)
        if "criado_em" in hist_m.columns:
            hist_m["ano_mes"] = pd.to_datetime(hist_m["criado_em"], errors="coerce").dt.strftime(
                "%Y-%m"
            )
        hist_m = hist_m.drop(columns=["solicitacao_id"], errors="ignore")
        path = analytics_latest / "fatos_transicoes_status"
        _write_analytics(hist_m, path)
        outputs["fatos_transicoes_status"] = str(path)

    # --- dimensões cadastrais (sem endereço) ---
    if not esp.empty:
        path = analytics_latest / "dim_especialidades"
        _write_analytics(
            _macro_select(
                esp,
                ["id", "nome", "tipo", "status_cadastro", "status_solicitacao", "criado_em", "atualizado_em"],
            ),
            path,
        )
        outputs["dim_especialidades"] = str(path)
    if not uni.empty:
        uni_m = uni.copy()
        if not mun.empty and "municipio_id" in uni_m.columns:
            mun_s = mun.rename(
                columns={"id": "municipio_id", "nome": "municipio_nome", "estado": "municipio_estado"}
            )
            cols = [c for c in ["municipio_id", "municipio_nome", "municipio_estado"] if c in mun_s.columns]
            uni_m = uni_m.merge(mun_s[cols], on="municipio_id", how="left")
        path = analytics_latest / "dim_unidades"
        _write_analytics(
            _macro_select(
                uni_m,
                [
                    "id",
                    "nome",
                    "cnes",
                    "tipo_unidade",
                    "municipio_nome",
                    "municipio_estado",
                    "criado_em",
                    "atualizado_em",
                ],
            ),
            path,
        )
        outputs["dim_unidades"] = str(path)
    if not mun.empty:
        path = analytics_latest / "dim_municipios"
        _write_analytics(
            _macro_select(mun, ["id", "nome", "codigo", "estado", "criado_em", "atualizado_em"]),
            path,
        )
        outputs["dim_municipios"] = str(path)

    # --- profissionais: apenas contagens agregadas ---
    if not usu.empty:
        u = usu.copy()
        if not esp.empty and "especialidade_id" in u.columns:
            esp_s = esp.rename(columns={"id": "especialidade_id", "nome": "especialidade_nome"})
            u = u.merge(
                esp_s[[c for c in ["especialidade_id", "especialidade_nome"] if c in esp_s.columns]],
                on="especialidade_id",
                how="left",
            )
        if not uni.empty and "unidade_id" in u.columns:
            uni_s = uni.rename(columns={"id": "unidade_id", "nome": "unidade_nome"})
            u = u.merge(
                uni_s[[c for c in ["unidade_id", "unidade_nome"] if c in uni_s.columns]],
                on="unidade_id",
                how="left",
            )
        if not mun.empty and "municipio_id" in u.columns:
            mun_s = mun.rename(columns={"id": "municipio_id", "nome": "municipio_nome"})
            u = u.merge(
                mun_s[[c for c in ["municipio_id", "municipio_nome"] if c in mun_s.columns]],
                on="municipio_id",
                how="left",
            )
        kpi_prof = (
            u.groupby(
                [
                    c
                    for c in ["status", "especialidade_nome", "unidade_nome", "municipio_nome"]
                    if c in u.columns
                ],
                dropna=False,
            )
            .size()
            .reset_index(name="n_profissionais")
        )
        path = analytics_latest / "kpi_profissionais"
        _write_analytics(kpi_prof, path)
        outputs["kpi_profissionais"] = str(path)

    # --- KPIs prontos para gestão ---
    if not fatos.empty:
        kpis = {
            "kpi_por_status": ["status"],
            "kpi_por_especialidade": ["especialidade_nome"],
            "kpi_por_municipio": ["municipio_nome", "municipio_estado"],
            "kpi_por_unidade": ["unidade_origem_nome", "municipio_nome"],
            "kpi_por_tipo_consulta": ["tipo_consulta"],
            "kpi_por_risco": ["classificacao_risco"],
            "kpi_por_faixa_etaria": ["paciente_faixa_etaria"],
            "kpi_por_raca": ["raca"],
            "kpi_por_perfil_indigena": ["perfil_indigena"],
            "kpi_por_dsei_paciente": ["paciente_dsei_nome"],
            "kpi_especialidade_municipio": ["municipio_nome", "especialidade_nome"],
            "kpi_raca_municipio": ["municipio_nome", "raca"],
            "kpi_mensal": ["ano_mes"],
            "kpi_mensal_especialidade": ["ano_mes", "especialidade_nome"],
            "kpi_mensal_status": ["ano_mes", "status"],
            "kpi_mensal_raca": ["ano_mes", "raca"],
            "kpi_mensal_municipio": ["ano_mes", "municipio_nome"],
        }
        for name, keys in kpis.items():
            keys_ok = [k for k in keys if k in fatos.columns]
            if not keys_ok:
                continue
            g = fatos.groupby(keys_ok, dropna=False)
            agg = g.size().reset_index(name="n_solicitacoes")
            if "dias_ate_regulacao" in fatos.columns:
                med = (
                    g["dias_ate_regulacao"]
                    .median()
                    .reset_index(name="mediana_dias_ate_regulacao")
                )
                agg = agg.merge(med, on=keys_ok, how="left")
            if "foi_regulada" in fatos.columns:
                reg = (
                    g["foi_regulada"]
                    .mean()
                    .reset_index(name="taxa_regulacao")
                )
                agg = agg.merge(reg, on=keys_ok, how="left")
                agg["taxa_regulacao"] = (agg["taxa_regulacao"] * 100).round(1)
            path = analytics_latest / name
            _write_analytics(agg.sort_values("n_solicitacoes", ascending=False), path)
            outputs[name] = str(path)

        # resumo executivo (1 linha)
        resumo = {
            "gerado_em_utc": _now_utc_iso(),
            "n_solicitacoes": int(len(fatos)),
            "n_especialidades": int(fatos["especialidade_nome"].nunique())
            if "especialidade_nome" in fatos.columns
            else None,
            "n_unidades": int(fatos["unidade_origem_nome"].nunique())
            if "unidade_origem_nome" in fatos.columns
            else None,
            "n_municipios": int(fatos["municipio_nome"].nunique())
            if "municipio_nome" in fatos.columns
            else None,
            "taxa_regulacao_pct": round(float(fatos["foi_regulada"].mean() * 100), 1)
            if "foi_regulada" in fatos.columns
            else None,
            "mediana_dias_ate_regulacao": round(float(fatos["dias_ate_regulacao"].median()), 1)
            if "dias_ate_regulacao" in fatos.columns
            else None,
            "n_desfechos": int(len(des)) if not des.empty else 0,
            "n_profissionais_ativos": int((usu["status"] == "ATIVO").sum())
            if (not usu.empty and "status" in usu.columns)
            else (int(len(usu)) if not usu.empty else 0),
        }
        # status breakdown as columns
        if "status" in fatos.columns:
            for st, n in fatos["status"].value_counts().items():
                resumo[f"n_status_{st}"] = int(n)
        resumo_df = pd.DataFrame([resumo])
        path = analytics_latest / "kpi_resumo_executivo"
        _write_analytics(resumo_df, path)
        outputs["kpi_resumo_executivo"] = str(path)

    if not des.empty and "tipo_desfecho" in des.columns:
        kpi_des = (
            des.groupby("tipo_desfecho", dropna=False)
            .size()
            .reset_index(name="n_desfechos")
            .sort_values("n_desfechos", ascending=False)
        )
        path = analytics_latest / "kpi_por_tipo_desfecho"
        _write_analytics(kpi_des, path)
        outputs["kpi_por_tipo_desfecho"] = str(path)

    # envolvimento: volume por solicitação (sem ids de usuário)
    if not envol.empty:
        vol = (
            envol.groupby("solicitacao_id")
            .size()
            .describe()
            .rename("valor")
            .reset_index()
            .rename(columns={"index": "metrica"})
        )
        path = analytics_latest / "kpi_profissionais_por_solicitacao"
        _write_analytics(vol, path)
        outputs["kpi_profissionais_por_solicitacao"] = str(path)

    # workbook Excel para assessoria (dados gerais + mensais)
    if not fatos.empty:
        try:
            from teleconsultations.gestao_workbook import write_gestao_workbook

            xlsx_name = f"gestao_telessaude_{stamp.replace('-', '')}.xlsx"
            xlsx_path = analytics_latest / xlsx_name
            try:
                write_gestao_workbook(fatos, xlsx_path, base_dir=base_dir)
            except PermissionError:
                alt = analytics_latest / f"gestao_telessaude_{stamp.replace('-', '')}_novo.xlsx"
                write_gestao_workbook(fatos, alt, base_dir=base_dir)
                xlsx_path = alt
            outputs["gestao_workbook"] = str(xlsx_path)
            # atalho estável para o time
            latest_xlsx = analytics_latest / "gestao_telessaude_latest.xlsx"
            try:
                latest_xlsx.write_bytes(xlsx_path.read_bytes())
                outputs["gestao_workbook_latest"] = str(latest_xlsx)
            except PermissionError:
                outputs["gestao_workbook_latest"] = (
                    f"locked:{latest_xlsx} (use {xlsx_path.name})"
                )
        except Exception as exc:  # noqa: BLE001 — não bloquear CSV/Parquet
            outputs["gestao_workbook_error"] = str(exc)

        # Painel Executivo (gestora) — abas enxutas + SLAs
        try:
            from teleconsultations.painel_executivo_workbook import write_painel_executivo

            painel_name = f"Painel_Executivo_Telessaude_{stamp.replace('-', '')}.xlsx"
            painel_path = analytics_latest / painel_name
            try:
                write_painel_executivo(fatos, painel_path, base_dir=base_dir)
            except PermissionError:
                alt = analytics_latest / f"Painel_Executivo_Telessaude_{stamp.replace('-', '')}_novo.xlsx"
                write_painel_executivo(fatos, alt, base_dir=base_dir)
                painel_path = alt
            outputs["painel_executivo"] = str(painel_path)
            latest_painel = analytics_latest / "Painel_Executivo_Telessaude_latest.xlsx"
            try:
                latest_painel.write_bytes(painel_path.read_bytes())
                outputs["painel_executivo_latest"] = str(latest_painel)
            except PermissionError:
                outputs["painel_executivo_latest"] = (
                    f"locked:{latest_painel} (use {painel_path.name})"
                )
            # atalho institucional na raiz do repositório
            try:
                root_painel = Path(__file__).resolve().parents[1] / "Painel_Executivo_Telessaude_UFAM_2026.xlsx"
                root_painel.write_bytes(painel_path.read_bytes())
                outputs["painel_executivo_repo_root"] = str(root_painel)
            except PermissionError:
                outputs["painel_executivo_repo_root"] = "locked:Painel_Executivo_Telessaude_UFAM_2026.xlsx"
        except Exception as exc:  # noqa: BLE001
            outputs["painel_executivo_error"] = str(exc)

    # snapshot
    for p in analytics_latest.iterdir():
        if not p.is_file():
            continue
        if p.name.startswith("~$"):
            continue  # lock file do Excel
        try:
            (snap / p.name).write_bytes(p.read_bytes())
        except PermissionError:
            continue

    readme = analytics_latest / "README.md"
    readme.write_text(
        f"""# Analytics de gestão (macro) — telessaude Postgres

Gerado em: {_now_utc_iso()}
Snapshot: `analytics/snapshots/{stamp}/`

Camada **somente para apoio à gestão**. Sem textos clínicos e sem identificadores
nominais de paciente/profissional.

## Entrega principal (gestora)

- `Painel_Executivo_Telessaude_latest.xlsx` — abas enxutas (Painel, Especialidade, Demografia, Indigenas, Desfechos, SLA, Instrucoes, Parametros)
- Cópia institucional na raiz do repo: `Painel_Executivo_Telessaude_UFAM_2026.xlsx`

## Extrato técnico (assessoria)

- `gestao_telessaude_latest.xlsx` (sempre o mais recente)
- ou `gestao_telessaude_{stamp.replace('-', '')}.xlsx`

Organização das abas (gestao técnica):

0. **Dicionario** — significado das colunas
1. **Resumo** — histórico + mensal; raça; estoque por status; SLA
2. **Funil-SLA** — status + taxa regulação / prazo / conclusão / cancelamento / pendência
3. **Demografia** — raça por período
4. **Indigenas** — DSEI, polo, aldeia, etnia
5. **Operacional** — município × especialidade
6. **Desfechos** — concluídas (tipo_desfecho × tipo/risco/especialidade)
7. **Atrito** — cancelamentos e pendências
8. **Risco** — classificação de risco
9. **Base** — linhas macro com `id_solicitacao` (sem CPF)

Em todas as abas agregadas, filtre `periodo = HISTORICO` ou `periodo = AAAA-MM`.

## Arquivos técnicos (CSV/Parquet)

### Fatos
- `fatos_solicitacoes` — status, especialidade, município, raça, DSEI/polo/aldeia/etnia, prazos
- `fatos_desfechos`, `fatos_transicoes_status`

### KPIs
- `kpi_resumo_executivo`, `kpi_por_status`, `kpi_por_especialidade`, `kpi_por_municipio`
- `kpi_por_raca`, `kpi_por_perfil_indigena`, `kpi_por_dsei_paciente`
- `kpi_especialidade_municipio`, `kpi_raca_municipio`
- `kpi_mensal*`

Os CSVs brutos com texto clínico permanecem apenas em `data_pg/internal/` (acesso restrito).
""",
        encoding="utf-8",
    )

    meta = {
        "generated_at_utc": _now_utc_iso(),
        "snapshot_stamp": stamp,
        "layer": "gestao_macro",
        "contains_clinical_free_text": False,
        "contains_direct_patient_identifiers": False,
        "outputs": outputs,
    }
    (analytics_latest / "analytics_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (snap / "analytics_manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def _write_analytics(df: pd.DataFrame, path_stem: Path) -> None:
    csv_path = Path(str(path_stem) + ".csv")
    pq_path = Path(str(path_stem) + ".parquet")
    df.to_csv(csv_path, index=False, encoding="utf-8")
    try:
        df.to_parquet(pq_path, index=False)
    except Exception:
        pass


def _build_manifest(
    *,
    output_path: Path,
    started_at: str,
    finished_at: str,
    results: list[CollectionResult],
    analytics_meta: dict[str, Any] | None,
) -> None:
    payload = {
        "source": "postgres_telessaude",
        "started_at": started_at,
        "finished_at": finished_at,
        "datasets": [],
        "analytics": analytics_meta,
    }
    for r in results:
        payload["datasets"].append(
            {
                "dataset": r.dataset,
                "group": r.group,
                "n_fetched": r.n_fetched,
                "n_new_or_updated": r.n_new_or_updated,
                "n_raw_after_merge": r.n_raw_after_merge,
                "watermark_field": r.watermark_field,
                "watermark_value": r.watermark_value,
                "files": {
                    "raw_csv": {"path": str(r.raw_csv), "sha256": _sha256(r.raw_csv)},
                    "internal_csv": {"path": str(r.internal_csv), "sha256": _sha256(r.internal_csv)},
                    "research_csv": {"path": str(r.research_csv), "sha256": _sha256(r.research_csv)},
                },
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv(REPO / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASET_SPECS.keys()),
        help="Datasets a coletar (default: todos os mapeados).",
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--state-path", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--full-refresh", action="store_true")
    parser.add_argument("--skip-analytics", action="store_true")
    parser.add_argument("--analytics-stamp", type=str, default=None, help="YYYY-MM-DD para snapshot analytics")
    args = parser.parse_args()

    base_dir = args.base_dir
    state_path = args.state_path or (base_dir / "collection_state.json")
    manifest_path = args.manifest_path or (base_dir / "collection_snapshot_manifest.json")

    started_at = _now_utc_iso()
    state = _load_state(state_path)
    conn = _pg_connect()
    results: list[CollectionResult] = []

    try:
        for dataset in args.datasets:
            if dataset not in DATASET_SPECS:
                raise ValueError(f"Dataset desconhecido: {dataset}. Opções: {sorted(DATASET_SPECS)}")
            spec = DATASET_SPECS[dataset]
            prev = state.get("datasets", {}).get(dataset, {})
            result = collect_one(
                conn=conn,
                dataset=dataset,
                spec=spec,
                base_dir=base_dir,
                state_entry=prev,
                full_refresh=args.full_refresh,
            )
            results.append(result)
            state.setdefault("datasets", {})[dataset] = {
                "group": result.group,
                "watermark_field": result.watermark_field,
                "watermark_value": result.watermark_value,
                "last_run_at": _now_utc_iso(),
                "n_raw_after_merge": result.n_raw_after_merge,
            }
            print(
                f"[{dataset}] group={result.group} fetched={result.n_fetched} "
                f"raw_total={result.n_raw_after_merge} wm={result.watermark_value}"
            )
    finally:
        conn.close()

    analytics_meta = None
    if not args.skip_analytics:
        analytics_meta = export_analytics(base_dir, stamp=args.analytics_stamp)
        print(f"[analytics] latest -> {base_dir / 'analytics' / 'latest'}")

    finished_at = _now_utc_iso()
    state["last_run_at"] = finished_at
    state["source"] = "postgres_telessaude"
    _save_state(state_path, state)
    _build_manifest(
        output_path=manifest_path,
        started_at=started_at,
        finished_at=finished_at,
        results=results,
        analytics_meta=analytics_meta,
    )
    print(f"Estado: {state_path}")
    print(f"Manifesto: {manifest_path}")


if __name__ == "__main__":
    main()
