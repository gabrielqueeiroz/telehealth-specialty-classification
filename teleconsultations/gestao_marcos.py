"""Marcos temporais e atribuição de profissionais para o workbook de gestão.

Não altera a extração Postgres. Lê tabelas já coletadas em data_pg/internal/.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

STATUS_FRONTEND = {
    "AGUARDANDO_REGULACAO": "Solicitado",
    "EM_REGULACAO": "Em análise",
    "PENDENTE_UNIDADE": "Pendente Unidade",
    "PENDENTE_CENTRAL": "Pendente Central",
    "APROVADA": "Regulado",
    "AGENDADA": "Agendado",
    "REALIZADA": "Concluído",
    "CANCELADA": "Cancelado",
}

STATUS_BACKEND_ORDER = [
    "AGUARDANDO_REGULACAO",
    "EM_REGULACAO",
    "PENDENTE_UNIDADE",
    "PENDENTE_CENTRAL",
    "APROVADA",
    "AGENDADA",
    "REALIZADA",
    "CANCELADA",
]

BACKLOG_BACKEND = {
    "AGUARDANDO_REGULACAO",
    "EM_REGULACAO",
    "PENDENTE_UNIDADE",
    "PENDENTE_CENTRAL",
    "APROVADA",
    "AGENDADA",
}

SKIP_MAX_SECONDS = 2.0


def _safe_read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False, encoding="utf-8", encoding_errors="replace")


def load_internal(base_dir: Path) -> dict[str, pd.DataFrame]:
    internal = Path(base_dir) / "internal"
    return {
        "historico": _safe_read(internal / "historico_status_solicitacoes_internal.csv"),
        "usuarios": _safe_read(internal / "usuarios_internal.csv"),
        "pessoas": _safe_read(internal / "pessoas_internal.csv"),
        "perfis": _safe_read(internal / "perfis_internal.csv"),
        "usuarios_perfis": _safe_read(internal / "usuarios_perfis_internal.csv"),
        "especialidades": _safe_read(internal / "especialidades_internal.csv"),
        "desfechos": _safe_read(internal / "desfechos_atendimento_internal.csv"),
        "solicitacoes": _safe_read(internal / "solicitacoes_consulta_internal.csv"),
        "pacientes": _safe_read(internal / "pacientes_internal.csv"),
        "unidades": _safe_read(internal / "unidades_saude_internal.csv"),
        "polos": _safe_read(internal / "polos_internal.csv"),
        "etnias": _safe_read(internal / "etnias_indigenas_internal.csv"),
    }


def frontend_status(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    key = str(value).strip().upper()
    if key in {"", "NAN", "NONE"}:
        return None
    return STATUS_FRONTEND.get(key, str(value))


def _norm_id(series: pd.Series) -> pd.Series:
    return series.astype(str).where(series.notna(), None).replace({"nan": None, "None": None, "": None})


def staff_lookup(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Uma linha por usuario_id com nome, perfis e especialidade cadastrada."""
    usu = tables["usuarios"]
    pes = tables["pessoas"]
    perf = tables["perfis"]
    up = tables["usuarios_perfis"]
    esp = tables["especialidades"]
    if usu.empty:
        return pd.DataFrame(columns=["usuario_id", "nome_profissional", "perfis", "is_regulador", "especialidade_cadastro"])
    u = usu.rename(columns={"id": "usuario_id"}).copy()
    u["usuario_id"] = u["usuario_id"].astype(str)
    keep_u = [c for c in ["usuario_id", "pessoa_id", "especialidade_id"] if c in u.columns]
    out = u[keep_u].drop_duplicates("usuario_id")
    if not pes.empty and "pessoa_id" in out.columns:
        p = pes.rename(columns={"id": "pessoa_id"})
        cols = [c for c in ["pessoa_id", "nome_completo"] if c in p.columns]
        out = out.merge(p[cols], on="pessoa_id", how="left")
    else:
        out["nome_completo"] = pd.NA
    out["nome_profissional"] = out.get("nome_completo")
    if not esp.empty and "especialidade_id" in out.columns:
        e = esp.rename(columns={"id": "especialidade_id", "nome": "especialidade_cadastro"})
        cols = [c for c in ["especialidade_id", "especialidade_cadastro"] if c in e.columns]
        out = out.merge(e[cols], on="especialidade_id", how="left")
    else:
        out["especialidade_cadastro"] = pd.NA
    out["perfis"] = ""
    out["is_regulador"] = False
    if not perf.empty and not up.empty:
        pr = perf.rename(columns={"id": "perfil_id", "nome": "perfil"})
        uj = up.copy()
        uj["usuario_id"] = uj["usuario_id"].astype(str)
        uj = uj.merge(pr[["perfil_id", "perfil"]], on="perfil_id", how="left")
        g = (
            uj.groupby("usuario_id")["perfil"]
            .apply(lambda s: " | ".join(sorted({str(x) for x in s.dropna()})))
            .reset_index(name="perfis")
        )
        is_reg = (
            uj.assign(_r=uj["perfil"].astype(str).str.contains("Regulador", case=False, na=False))
            .groupby("usuario_id")["_r"]
            .any()
            .reset_index(name="is_regulador")
        )
        out = out.drop(columns=["perfis", "is_regulador"], errors="ignore")
        out = out.merge(g, on="usuario_id", how="left").merge(is_reg, on="usuario_id", how="left")
        out["perfis"] = out["perfis"].fillna("")
        out["is_regulador"] = out["is_regulador"].fillna(False).astype(bool)
    tel = out["perfis"].astype(str).str.contains("Teleconsultor", case=False, na=False)
    out["categoria_teleconsultor"] = pd.NA
    out["tipo_teleconsultor"] = pd.NA
    if tel.any():
        out.loc[tel, "categoria_teleconsultor"] = out.loc[tel, "perfis"].map(
            lambda s: " | ".join(
                [p for p in str(s).split(" | ") if "Teleconsultor" in p]
            )
            or str(s)
        )
        out.loc[tel, "tipo_teleconsultor"] = out.loc[tel, "perfis"].map(_tipo_teleconsultor_de_perfis)
    # Dentista teleconsultor sem especialidade_id: especialidade implícita do perfil
    dent = out["tipo_teleconsultor"].eq("Cirurgião Dentista Teleconsultor")
    missing_esp = out["especialidade_cadastro"].isna()
    out.loc[dent & missing_esp, "especialidade_cadastro"] = "Odontologia"
    return out.drop_duplicates("usuario_id")


def _tipo_teleconsultor_de_perfis(perfis: Any) -> str:
    p = _perfis_texto(perfis)
    if "Cirurgião Dentista Teleconsultor" in p or "Cirurgiao Dentista Teleconsultor" in p:
        return "Cirurgião Dentista Teleconsultor"
    if "Enfermeiro Teleconsultor" in p:
        return "Enfermeiro Teleconsultor"
    if "Médico Teleconsultor" in p or "Medico Teleconsultor" in p:
        return "Médico Teleconsultor"
    if "Teleconsultor" in p:
        return "Teleconsultor (outros)"
    return "(não teleconsultor)"


def _hist_prepared(hist: pd.DataFrame) -> pd.DataFrame:
    if hist.empty:
        return hist
    h = hist.copy()
    h["solicitacao_id"] = h["solicitacao_id"].astype(str)
    h["_ts"] = pd.to_datetime(h.get("criado_em"), errors="coerce")
    h["_st"] = h["status_novo"].astype(str).str.upper()
    h["_prev"] = h["status_anterior"].astype(str).str.upper()
    if "usuario_id" in h.columns:
        h["usuario_id"] = _norm_id(h["usuario_id"])
    else:
        h["usuario_id"] = None
    return h


def dias_entre(inicio: pd.Series, fim: pd.Series) -> pd.Series:
    a = pd.to_datetime(inicio, utc=True, errors="coerce")
    b = pd.to_datetime(fim, utc=True, errors="coerce")
    sec = (b - a).dt.total_seconds()
    out = sec / 86400.0
    return out.round(1).where(a.notna() & b.notna())


def _perfis_texto(perfis: Any) -> str:
    if perfis is None or pd.isna(perfis):
        return ""
    return str(perfis).strip()


def _is_teleconsultor_perfis(perfis: Any) -> bool:
    return "Teleconsultor" in _perfis_texto(perfis)


def _is_conclusao_operacional_assessoria(perfis: Any) -> bool:
    """Conclusão operacional por Assessoria/Regulação (não teleconsultor assistencial)."""
    p = _perfis_texto(perfis)
    if _is_teleconsultor_perfis(p):
        return False
    return "Regulador" in p or "Assessoria Técnica" in p or "Assessoria Tecnica" in p


def _norm_especialidade(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "<na>"}:
        return None
    return s.lower()


def resolve_especialidade_atendimento(
    *,
    esp_cadastro: Any,
    perfis: Any,
    esp_solicitada: Any,
) -> tuple[Any, str]:
    """Determina especialidade_atendimento e origem conforme hierarquia gerencial."""
    if _is_teleconsultor_perfis(perfis) and pd.notna(esp_cadastro):
        return esp_cadastro, "PROFISSIONAL_ATENDIMENTO"
    if _is_conclusao_operacional_assessoria(perfis) and pd.notna(esp_solicitada):
        return esp_solicitada, "INFERIDA_ESPECIALIDADE_SOLICITADA"
    return pd.NA, "NAO_IDENTIFICADA"


def attach_marcos(
    fatos: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    gerado_em: datetime | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Acrescenta marcos reconstruídos do histórico. Não imputa datas."""
    gerado_em = gerado_em or datetime.now(timezone.utc)
    staff = staff_lookup(tables)
    staff_idx = staff.set_index("usuario_id") if not staff.empty and "usuario_id" in staff.columns else pd.DataFrame()
    h = _hist_prepared(tables["historico"])

    out = fatos.copy()
    if "id" in out.columns:
        out["id_solicitacao"] = out["id"].astype(str)
    elif "id_solicitacao" in out.columns:
        out["id_solicitacao"] = out["id_solicitacao"].astype(str)
    else:
        raise ValueError("fatos sem id / id_solicitacao")
    out = out.drop_duplicates("id_solicitacao", keep="first")

    out["status_backend"] = out["status"].astype(str).str.upper() if "status" in out.columns else None
    out["estado_atual"] = out["status_backend"].map(lambda x: frontend_status(x) if pd.notna(x) else None)
    out["especialidade_solicitada"] = out["especialidade_nome"] if "especialidade_nome" in out.columns else pd.NA
    out["data_solicitacao"] = pd.to_datetime(out["criado_em"], errors="coerce") if "criado_em" in out.columns else pd.NaT

    empty_ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out["data_regulacao_evento"] = empty_ts
    out["data_agendamento_evento"] = empty_ts.copy()
    out["data_realizacao_evento"] = empty_ts.copy()
    out["tipo_evento_regulacao"] = pd.NA
    out["regulador_evento_id"] = pd.NA
    out["teleconsultor_evento_id"] = pd.NA
    out["fluxo_em_regulacao_agendada"] = False
    out["skip_atribuicao_segura"] = False

    qualidade: list[dict[str, Any]] = []
    skip_audit: dict[str, Any] = {
        "n_skip_events": 0,
        "n_skip_sols": 0,
        "n_skip_atribuidos": 0,
        "n_skip_qualidade": 0,
        "motivos_qualidade": {},
    }

    if not h.empty:
        first_apr = (
            h[h["_st"].eq("APROVADA")]
            .sort_values("_ts")
            .drop_duplicates("solicitacao_id", keep="first")
        )
        first_ag = (
            h[h["_st"].eq("AGENDADA")]
            .sort_values("_ts")
            .drop_duplicates("solicitacao_id", keep="first")
        )
        first_real = (
            h[h["_st"].eq("REALIZADA")]
            .sort_values("_ts")
            .drop_duplicates("solicitacao_id", keep="first")
        )
        skip = h[h["_st"].eq("AGENDADA") & h["_prev"].eq("EM_REGULACAO")].copy()
        skip = skip.sort_values("_ts").drop_duplicates("solicitacao_id", keep="first")
        apr_ids = set(first_apr["solicitacao_id"].astype(str))
        skip = skip[~skip["solicitacao_id"].astype(str).isin(apr_ids)]
        skip_audit["n_skip_events"] = int(len(h[h["_st"].eq("AGENDADA") & h["_prev"].eq("EM_REGULACAO")]))
        skip_audit["n_skip_sols"] = int(len(skip))

        idx = out.set_index("id_solicitacao")

        for _, row in first_apr.iterrows():
            sid = str(row["solicitacao_id"])
            if sid not in idx.index:
                continue
            idx.at[sid, "data_regulacao_evento"] = pd.to_datetime(row["_ts"], utc=True, errors="coerce")
            idx.at[sid, "tipo_evento_regulacao"] = "APROVADA"
            idx.at[sid, "regulador_evento_id"] = row["usuario_id"]

        for _, row in skip.iterrows():
            sid = str(row["solicitacao_id"])
            uid = row["usuario_id"]
            ts = pd.to_datetime(row["_ts"], utc=True, errors="coerce")
            if sid not in idx.index:
                continue
            is_reg = False
            if uid and not staff_idx.empty and uid in staff_idx.index:
                is_reg = bool(staff_idx.at[uid, "is_regulador"]) if "is_regulador" in staff_idx.columns else False
            n_ag = int((h["solicitacao_id"].astype(str).eq(sid) & h["_st"].eq("AGENDADA")).sum())
            reasons: list[str] = []
            if not uid:
                reasons.append("AGENDADA sem usuario_id")
            if uid and not is_reg:
                reasons.append("usuario_id do AGENDADA sem perfil Regulador")
            if pd.isna(ts):
                reasons.append("AGENDADA sem timestamp")
            if n_ag != 1:
                reasons.append(f"quantidade de eventos AGENDADA != 1 ({n_ag})")
            campo_reg = (
                pd.to_datetime(idx.at[sid, "data_regulacao"], utc=True, errors="coerce")
                if "data_regulacao" in idx.columns
                else pd.NaT
            )
            if pd.notna(ts) and pd.notna(campo_reg):
                delta = abs((ts - campo_reg).total_seconds())
                if delta > SKIP_MAX_SECONDS:
                    reasons.append(
                        f"timestamp AGENDADA nao coincide com data_regulacao do cadastro ({delta:.3f}s)"
                    )
            if reasons:
                idx.at[sid, "fluxo_em_regulacao_agendada"] = True
                idx.at[sid, "skip_atribuicao_segura"] = True
                skip_audit["n_skip_qualidade"] += 1
                for rsn in reasons:
                    skip_audit["motivos_qualidade"][rsn] = skip_audit["motivos_qualidade"].get(rsn, 0) + 1
                qualidade.append(
                    {
                        "id_solicitacao": sid,
                        "tipo": "atalho_EM_REGULACAO_AGENDADA_nao_atribuido",
                        "detalhe": "; ".join(reasons),
                    }
                )
                continue
            idx.at[sid, "data_regulacao_evento"] = ts
            idx.at[sid, "data_agendamento_evento"] = ts
            idx.at[sid, "tipo_evento_regulacao"] = "EM_REGULACAO_AGENDADA"
            idx.at[sid, "regulador_evento_id"] = uid
            idx.at[sid, "fluxo_em_regulacao_agendada"] = True
            idx.at[sid, "skip_atribuicao_segura"] = False
            skip_audit["n_skip_atribuidos"] += 1

        for _, row in first_ag.iterrows():
            sid = str(row["solicitacao_id"])
            if sid not in idx.index:
                continue
            if pd.isna(idx.at[sid, "data_agendamento_evento"]):
                idx.at[sid, "data_agendamento_evento"] = pd.to_datetime(row["_ts"], utc=True, errors="coerce")

        unexpected_ag = h[
            h["_st"].eq("AGENDADA") & ~h["_prev"].isin(["APROVADA", "EM_REGULACAO"])
        ]
        for _, row in unexpected_ag.iterrows():
            qualidade.append(
                {
                    "id_solicitacao": str(row["solicitacao_id"]),
                    "tipo": "transicao_AGENDADA_fora_dos_fluxos_validados",
                    "detalhe": (
                        f"status_anterior={row['_prev']} (esperado APROVADA ou EM_REGULACAO). "
                        "Não usado como evento de regulação."
                    ),
                }
            )

        for _, row in first_real.iterrows():
            sid = str(row["solicitacao_id"])
            if sid not in idx.index:
                continue
            idx.at[sid, "data_realizacao_evento"] = pd.to_datetime(row["_ts"], utc=True, errors="coerce")
            idx.at[sid, "teleconsultor_evento_id"] = row["usuario_id"]
            if not row["usuario_id"]:
                qualidade.append(
                    {
                        "id_solicitacao": sid,
                        "tipo": "realizada_sem_usuario",
                        "detalhe": "Evento REALIZADA sem usuario_id",
                    }
                )

        out = idx.reset_index()
        for col in (
            "data_regulacao_evento",
            "data_agendamento_evento",
            "data_realizacao_evento",
        ):
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")

    # nomes
    def _nome(uid: Any) -> Any:
        if uid is None or (isinstance(uid, float) and pd.isna(uid)):
            return pd.NA
        key = str(uid)
        if staff_idx.empty or key not in staff_idx.index:
            return pd.NA
        val = staff_idx.at[key, "nome_profissional"]
        if isinstance(val, pd.Series):
            val = val.iloc[0]
        return val if pd.notna(val) else pd.NA

    def _esp(uid: Any) -> Any:
        if uid is None or (isinstance(uid, float) and pd.isna(uid)):
            return pd.NA
        key = str(uid)
        if staff_idx.empty or key not in staff_idx.index or "especialidade_cadastro" not in staff_idx.columns:
            return pd.NA
        val = staff_idx.at[key, "especialidade_cadastro"]
        if isinstance(val, pd.Series):
            val = val.iloc[0]
        return val if pd.notna(val) else pd.NA

    def _perfis(uid: Any) -> Any:
        if uid is None or (isinstance(uid, float) and pd.isna(uid)):
            return pd.NA
        key = str(uid)
        if staff_idx.empty or key not in staff_idx.index:
            return pd.NA
        val = staff_idx.at[key, "perfis"]
        if isinstance(val, pd.Series):
            val = val.iloc[0]
        return val if pd.notna(val) else pd.NA

    out["regulador_responsavel_regulacao"] = out["regulador_evento_id"].map(_nome)
    sol = tables.get("solicitacoes", pd.DataFrame())
    if not sol.empty and "id" in sol.columns and "regulador_id" in sol.columns:
        sa = sol[["id", "regulador_id"]].copy()
        sa["id"] = sa["id"].astype(str)
        sa["regulador_id"] = _norm_id(sa["regulador_id"])
        sa = sa.rename(columns={"id": "id_solicitacao", "regulador_id": "regulador_analise_id"})
        out = out.drop(columns=["regulador_analise_id"], errors="ignore")
        out = out.merge(sa, on="id_solicitacao", how="left")
    else:
        out["regulador_analise_id"] = pd.NA
    out["regulador_responsavel_analise"] = out["regulador_analise_id"].map(_nome)
    out["teleconsultor_responsavel"] = out["teleconsultor_evento_id"].map(_nome)
    out["teleconsultor_perfis"] = out["teleconsultor_evento_id"].map(_perfis)
    out["teleconsultor_tipo"] = out["teleconsultor_perfis"].map(_tipo_teleconsultor_de_perfis)
    out["especialidade_atendimento_cadastro"] = out["teleconsultor_evento_id"].map(_esp)
    out["conclusao_operacional_assessoria"] = out["teleconsultor_perfis"].map(_is_conclusao_operacional_assessoria)
    esp_resolvida: list[Any] = []
    origem_resolvida: list[str] = []
    for _, row in out.iterrows():
        esp, origem = resolve_especialidade_atendimento(
            esp_cadastro=row.get("especialidade_atendimento_cadastro"),
            perfis=row.get("teleconsultor_perfis"),
            esp_solicitada=row.get("especialidade_solicitada"),
        )
        esp_resolvida.append(esp)
        origem_resolvida.append(origem)
    out["especialidade_atendimento"] = esp_resolvida
    out["especialidade_atendimento_origem"] = origem_resolvida
    out["foi_regulada_evento"] = out["data_regulacao_evento"].notna()
    out["foi_agendada_evento"] = out["data_agendamento_evento"].notna()
    out["foi_realizada_evento"] = out["data_realizacao_evento"].notna() | (
        out["foi_concluida"].fillna(False) if "foi_concluida" in out.columns else False
    )
    out["avaliavel_troca_especialidade"] = (
        out["foi_realizada_evento"].fillna(False)
        & out["especialidade_atendimento_origem"].eq("PROFISSIONAL_ATENDIMENTO")
        & out["especialidade_solicitada"].notna()
        & out["especialidade_atendimento"].notna()
    )
    out["troca_especialidade_observada"] = out["avaliavel_troca_especialidade"] & (
        out["especialidade_solicitada"].map(_norm_especialidade)
        != out["especialidade_atendimento"].map(_norm_especialidade)
    )
    if "data_conclusao" in out.columns:
        conc = pd.to_datetime(out["data_conclusao"], utc=True, errors="coerce")
        ev = pd.to_datetime(out["data_realizacao_evento"], utc=True, errors="coerce")
        out["data_realizacao"] = ev.fillna(conc)
    else:
        out["data_realizacao"] = pd.to_datetime(out["data_realizacao_evento"], utc=True, errors="coerce")

    st = out["status_backend"]
    out["em_backlog"] = st.isin(BACKLOG_BACKEND)
    ds = pd.to_datetime(out["data_solicitacao"], utc=True, errors="coerce")
    ref = pd.Timestamp(gerado_em)
    if ref.tzinfo is None:
        ref = ref.tz_localize("UTC")
    else:
        ref = ref.tz_convert("UTC")
    idade = (ref - ds).dt.total_seconds() / 86400.0
    out["idade_backlog_dias"] = idade.round(1).where(out["em_backlog"])

    out["dias_solicitacao_regulacao"] = dias_entre(out["data_solicitacao"], out["data_regulacao_evento"])
    out["dias_regulacao_agendamento"] = dias_entre(
        out["data_regulacao_evento"], out["data_agendamento_evento"]
    )
    skip_ok = out["tipo_evento_regulacao"].eq("EM_REGULACAO_AGENDADA")
    out.loc[skip_ok, "dias_regulacao_agendamento"] = 0.0
    out["dias_solicitacao_agendamento"] = dias_entre(
        out["data_solicitacao"], out["data_agendamento_evento"]
    )
    out["dias_agendamento_realizacao"] = dias_entre(
        out["data_agendamento_evento"], out["data_realizacao"]
    )
    out["dias_solicitacao_realizacao"] = dias_entre(
        out["data_solicitacao"], out["data_realizacao"]
    )

    # qualidade adicional
    for _, r in out.iterrows():
        sid = r["id_solicitacao"]
        if bool(r["foi_regulada_evento"]) and (pd.isna(r["regulador_evento_id"]) or pd.isna(r["regulador_responsavel_regulacao"])):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "regulada_sem_regulador_identificavel",
                    "detalhe": "Evento de regulação sem usuário/nome",
                }
            )
        if bool(r["foi_realizada_evento"]) and (pd.isna(r["teleconsultor_evento_id"]) or pd.isna(r["teleconsultor_responsavel"])):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "realizada_sem_teleconsultor_identificavel",
                    "detalhe": "REALIZADA/desfecho sem profissional identificável",
                }
            )
        if bool(r["foi_realizada_evento"]) and _is_teleconsultor_perfis(r.get("teleconsultor_perfis")) and pd.isna(
            r.get("especialidade_atendimento_cadastro")
        ):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "teleconsultor_sem_especialidade_cadastro",
                    "detalhe": "Teleconsultor da REALIZADA sem especialidade cadastrada",
                }
            )
        if bool(r["foi_realizada_evento"]) and bool(r.get("conclusao_operacional_assessoria")):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "conclusao_operacional_assessoria_regulacao",
                    "detalhe": (
                        "Conclusão registrada operacionalmente por membro da Assessoria/Regulação; "
                        "teleconsultor e especialidade efetiva podem não refletir o atendimento assistencial."
                    ),
                }
            )
        if bool(r["foi_realizada_evento"]) and str(r.get("especialidade_atendimento_origem")) == "INFERIDA_ESPECIALIDADE_SOLICITADA":
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "especialidade_atendimento_inferida",
                    "detalhe": "Especialidade do atendimento inferida a partir da especialidade solicitada (fallback)",
                }
            )
        if bool(r["foi_realizada_evento"]) and str(r.get("especialidade_atendimento_origem")) == "NAO_IDENTIFICADA":
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "especialidade_atendimento_nao_identificada",
                    "detalhe": "Atendimento concluído sem especialidade efetiva observada nem inferível com segurança",
                }
            )
        if r["status_backend"] == "AGENDADA" and pd.isna(r["data_agendamento_evento"]):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "agendado_sem_timestamp",
                    "detalhe": "Estado atual Agendado sem evento AGENDADA no histórico",
                }
            )
        if r["status_backend"] == "REALIZADA" and pd.isna(r["data_realizacao"]):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "concluido_sem_timestamp",
                    "detalhe": "Estado atual Concluído sem data de realização",
                }
            )
        if r["status_backend"] == "APROVADA" and pd.isna(r["data_regulacao_evento"]):
            qualidade.append(
                {
                    "id_solicitacao": sid,
                    "tipo": "regulado_sem_evento",
                    "detalhe": "Estado atual Regulado sem primeira APROVADA no histórico",
                }
            )
        ds = pd.to_datetime(r["data_solicitacao"], utc=True, errors="coerce")
        dr = pd.to_datetime(r["data_regulacao_evento"], utc=True, errors="coerce")
        da = pd.to_datetime(r["data_agendamento_evento"], utc=True, errors="coerce")
        dz = pd.to_datetime(r["data_realizacao"], utc=True, errors="coerce")
        if pd.notna(ds) and pd.notna(dr) and dr < ds:
            qualidade.append({"id_solicitacao": sid, "tipo": "timestamp_incompativel", "detalhe": "regulação anterior à solicitação"})
        if pd.notna(dr) and pd.notna(da) and da < dr and not bool(r["tipo_evento_regulacao"] == "EM_REGULACAO_AGENDADA"):
            qualidade.append({"id_solicitacao": sid, "tipo": "timestamp_incompativel", "detalhe": "agendamento anterior à regulação"})
        if pd.notna(da) and pd.notna(dz) and dz < da:
            qualidade.append({"id_solicitacao": sid, "tipo": "timestamp_incompativel", "detalhe": "realização anterior ao agendamento"})

    qdf = pd.DataFrame(qualidade) if qualidade else pd.DataFrame(columns=["id_solicitacao", "tipo", "detalhe"])
    n = int(len(out))
    n_reg = int(out["foi_regulada_evento"].sum())
    n_real = int(out["foi_realizada_evento"].sum())
    real = out[out["foi_realizada_evento"].fillna(False)]
    n_obs = int((real["especialidade_atendimento_origem"] == "PROFISSIONAL_ATENDIMENTO").sum())
    n_inf = int((real["especialidade_atendimento_origem"] == "INFERIDA_ESPECIALIDADE_SOLICITADA").sum())
    n_nao = int((real["especialidade_atendimento_origem"] == "NAO_IDENTIFICADA").sum())
    n_aval_troca = int(real["avaliavel_troca_especialidade"].sum())
    n_troca = int(real["troca_especialidade_observada"].sum())
    meta = {
        "gerado_em": gerado_em.isoformat(),
        "skip_audit": skip_audit,
        "n": n,
        "n_reguladas": n_reg,
        "n_realizadas": n_real,
        "n_sem_especialidade_atendimento": n_nao,
        "cobertura": {
            "regulador_identificado": {
                "n": int(
                    out.loc[out["foi_regulada_evento"].fillna(False), "regulador_responsavel_regulacao"].notna().sum()
                ),
                "total": n_reg,
            },
            "teleconsultor_identificado": {
                "n": int(real["teleconsultor_responsavel"].notna().sum()),
                "total": n_real,
            },
            "especialidade_observada": {"n": n_obs, "total": n_real},
            "especialidade_inferida": {"n": n_inf, "total": n_real},
            "especialidade_nao_identificada": {"n": n_nao, "total": n_real},
            "troca_especialidade_avaliavel": {"n": n_aval_troca, "total": n_real},
            "troca_especialidade_observada": {"n": n_troca, "total": n_aval_troca},
        },
    }
    return out, qdf, meta
