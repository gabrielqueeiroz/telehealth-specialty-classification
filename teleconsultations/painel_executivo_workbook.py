"""Painel Executivo visual (formato institucional) - automatico a partir da plataforma.

Abas:
- Painel Executivo (KPIs + graficos sem sobrepor tabelas)
- Producao Mensal
- Por Especialidade (unica; inclui oferta/ocupacao automaticas)
- Oferta e Ocupacao
- Tempos de Espera
- Gestao da Equipe
- Demografia / Indigenas / Desfechos / Alertas / Instrucoes
- _DadosGraficos (fonte dos graficos; pode ocultar)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

FILA_STATUS = {
    "AGUARDANDO_REGULACAO",
    "PENDENTE_UNIDADE",
    "PENDENTE_CENTRAL",
    "APROVADA",
    "AGENDADA",
}

NAVY = "1F4E79"
LIGHT = "D6E3F0"
GREEN = "C6EFCE"
YELLOW = "FFEB9C"
RED = "FFC7CE"
WHITE = "FFFFFF"
FILL_NAVY = PatternFill("solid", fgColor=NAVY)
FILL_LIGHT = PatternFill("solid", fgColor=LIGHT)
FILL_GREEN = PatternFill("solid", fgColor=GREEN)
FILL_YELLOW = PatternFill("solid", fgColor=YELLOW)
FILL_RED = PatternFill("solid", fgColor=RED)
FONT_WHITE = Font(color=WHITE, bold=True, name="Calibri", size=11)
FONT_TITLE = Font(color=NAVY, bold=True, name="Calibri", size=18)
FONT_SUB = Font(color=NAVY, bold=True, name="Calibri", size=12)
FONT_KPI = Font(color=NAVY, bold=True, name="Calibri", size=16)
FONT_NORMAL = Font(name="Calibri", size=11)
THIN = Border(
    left=Side(style="thin", color="B0B0B0"),
    right=Side(style="thin", color="B0B0B0"),
    top=Side(style="thin", color="B0B0B0"),
    bottom=Side(style="thin", color="B0B0B0"),
)


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rate(s: pd.Series) -> float | None:
    s = s.dropna()
    if len(s) == 0:
        return None
    return round(float(s.astype(bool).mean() * 100), 1)


def _median(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else round(float(s.median()), 1)


def _mean(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else round(float(s.mean()), 1)


def _p95(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return None if s.empty else round(float(s.quantile(0.95)), 1)


def _perfil_indigena(raca: Any) -> str | None:
    if raca is None or (isinstance(raca, float) and pd.isna(raca)):
        return None
    s = str(raca).strip().upper()
    if s == "INDIGENA":
        return "Aldeado"
    if s == "INDIGENA_NAO_ALDEADO":
        return "Nao aldeado"
    if s in {"", "NAN", "NONE"}:
        return None
    return "Nao indigena"


def enrich_fatos(fatos: pd.DataFrame) -> pd.DataFrame:
    if fatos.empty:
        return fatos
    out = fatos.copy()
    if "raca" in out.columns:
        out["perfil_indigena"] = out["raca"].map(_perfil_indigena)
    for flag in [
        "foi_regulada",
        "foi_agendada",
        "foi_concluida",
        "foi_cancelada",
        "tem_prazo_limite",
        "regulado_apos_prazo",
    ]:
        if flag in out.columns:
            out[flag] = out[flag].fillna(False).astype(bool)
    if "status" in out.columns:
        st = out["status"].astype(str).str.upper()
        out["em_fila"] = st.isin(FILA_STATUS)
        out["realizada"] = st.eq("REALIZADA")
    return out


def _meses(fatos: pd.DataFrame) -> list[str]:
    if "ano_mes" not in fatos.columns or fatos.empty:
        return []
    return sorted(fatos["ano_mes"].dropna().astype(str).unique().tolist())


def _kpi(df: pd.DataFrame) -> dict[str, Any]:
    row = {
        "solicitacoes": int(len(df)),
        "municipios": int(df["municipio_nome"].nunique()) if "municipio_nome" in df.columns else 0,
        "especialidades": int(df["especialidade_nome"].nunique())
        if "especialidade_nome" in df.columns
        else 0,
        "em_fila": int(df["em_fila"].sum()) if "em_fila" in df.columns else 0,
        "realizadas": int(df["realizada"].sum()) if "realizada" in df.columns else 0,
        "canceladas": int(df["foi_cancelada"].sum()) if "foi_cancelada" in df.columns else 0,
        "pct_reguladas": _rate(df["foi_regulada"]) if "foi_regulada" in df.columns else None,
        "pct_concluidas": _rate(df["foi_concluida"]) if "foi_concluida" in df.columns else None,
        "med_reg": _median(df["dias_ate_regulacao"]) if "dias_ate_regulacao" in df.columns else None,
        "med_ag": _median(df["dias_ate_agendamento"]) if "dias_ate_agendamento" in df.columns else None,
        "med_at": _median(df["dias_ate_atendimento"]) if "dias_ate_atendimento" in df.columns else None,
        "pct_apos_prazo": None,
    }
    if (
        "regulado_apos_prazo" in df.columns
        and "tem_prazo_limite" in df.columns
        and "foi_regulada" in df.columns
    ):
        base = df[df["tem_prazo_limite"] & df["foi_regulada"]]
        row["pct_apos_prazo"] = _rate(base["regulado_apos_prazo"]) if len(base) else None
    return row


def _safe_read(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _load_support(base_dir: Path) -> dict[str, pd.DataFrame]:
    internal = Path(base_dir) / "internal"
    return {
        "calendarios": _safe_read(internal / "calendarios_internal.csv"),
        "especialidades": _safe_read(internal / "especialidades_internal.csv"),
        "historico": _safe_read(internal / "historico_status_solicitacoes_internal.csv"),
        "envolvidos": _safe_read(internal / "profissionais_envolvidos_solicitacao_internal.csv"),
        "usuarios": _safe_read(internal / "usuarios_internal.csv"),
        "pessoas": _safe_read(internal / "pessoas_internal.csv"),
        "perfis": _safe_read(internal / "perfis_internal.csv"),
        "usuarios_perfis": _safe_read(internal / "usuarios_perfis_internal.csv"),
        "solicitacoes": _safe_read(internal / "solicitacoes_consulta_internal.csv"),
    }


def _oferta_por_especialidade_mes(support: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Oferta = quantidade de slots de calendario por especialidade e mes."""
    cal = support["calendarios"]
    esp = support["especialidades"]
    if cal.empty or "data_inicio" not in cal.columns:
        return pd.DataFrame(columns=["Mes", "Especialidade", "Oferta (slots)"])
    out = cal.copy()
    out["Mes"] = pd.to_datetime(out["data_inicio"], errors="coerce").dt.strftime("%Y-%m")
    if not esp.empty and "especialidade_id" in out.columns:
        esp_s = esp.rename(columns={"id": "especialidade_id", "nome": "Especialidade"})
        out = out.merge(esp_s[["especialidade_id", "Especialidade"]], on="especialidade_id", how="left")
    else:
        out["Especialidade"] = "(sem especialidade)"
    g = (
        out.dropna(subset=["Mes"])
        .groupby(["Mes", "Especialidade"], dropna=False)
        .size()
        .reset_index(name="Oferta (slots)")
    )
    return g


def _producao_mensal(fatos: pd.DataFrame, oferta_mes: pd.DataFrame) -> pd.DataFrame:
    if fatos.empty or "ano_mes" not in fatos.columns:
        return pd.DataFrame()
    oferta_tot = (
        oferta_mes.groupby("Mes", dropna=False)["Oferta (slots)"].sum().to_dict()
        if not oferta_mes.empty
        else {}
    )
    rows = []
    for mes, sub in fatos.groupby(fatos["ano_mes"].astype(str), dropna=False):
        k = _kpi(sub)
        oferta = int(oferta_tot.get(mes, 0))
        real = k["realizadas"]
        ocup = round(100.0 * real / oferta, 1) if oferta else None
        rows.append(
            {
                "Mes": mes,
                "Demanda": k["solicitacoes"],
                "Realizado": real,
                "Canceladas": k["canceladas"],
                "Fila": k["em_fila"],
                "Oferta (slots)": oferta,
                "% Ocupacao (realizado/oferta)": ocup,
                "% Conclusao (realizado/demanda)": round(100.0 * real / max(k["solicitacoes"], 1), 1),
                "Espera regulacao (dias)": k["med_reg"],
                "Espera agendamento (dias)": k["med_ag"],
                "Espera atendimento (dias)": k["med_at"],
            }
        )
    return pd.DataFrame(rows).sort_values("Mes").reset_index(drop=True)


def _agg_esp(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "especialidade_nome" not in df.columns:
        return pd.DataFrame()
    g = df.groupby("especialidade_nome", dropna=False)
    out = g.size().reset_index(name="Demanda")
    if "em_fila" in df.columns:
        out = out.merge(g["em_fila"].sum().reset_index(name="Fila"), on="especialidade_nome", how="left")
    if "realizada" in df.columns:
        out = out.merge(g["realizada"].sum().reset_index(name="Realizado"), on="especialidade_nome", how="left")
    if "foi_cancelada" in df.columns:
        out = out.merge(
            g["foi_cancelada"].sum().reset_index(name="Canceladas"), on="especialidade_nome", how="left"
        )
    if "foi_concluida" in df.columns:
        taxa = g["foi_concluida"].mean().reset_index(name="% Concluidas")
        taxa["% Concluidas"] = (taxa["% Concluidas"] * 100).round(1)
        out = out.merge(taxa, on="especialidade_nome", how="left")
    for col, nome in [
        ("dias_ate_regulacao", "Espera regulacao (dias)"),
        ("dias_ate_agendamento", "Espera agendamento (dias)"),
        ("dias_ate_atendimento", "Espera atendimento (dias)"),
    ]:
        if col in df.columns:
            med = g[col].median().reset_index(name=nome)
            med[nome] = med[nome].round(1)
            out = out.merge(med, on="especialidade_nome", how="left")
    return out.rename(columns={"especialidade_nome": "Especialidade"}).sort_values(
        "Demanda", ascending=False
    )


def _situacao(row: pd.Series) -> str:
    msgs = []
    fila = float(row.get("Fila") or 0)
    dem = float(row.get("Demanda") or 0)
    esp = row.get("Espera regulacao (dias)")
    conc = row.get("% Concluidas")
    ocup = row.get("% Ocupacao")
    if fila >= 10:
        msgs.append("Fila elevada")
    elif dem >= 5 and fila >= max(3, 0.3 * dem):
        msgs.append("Fila relevante")
    if pd.notna(esp) and float(esp) >= 7:
        msgs.append("Espera longa")
    if pd.notna(conc) and float(conc) < 15 and dem >= 8:
        msgs.append("Baixa conclusao")
    if pd.notna(ocup) and float(ocup) >= 90:
        msgs.append("Oferta saturada")
    elif pd.notna(ocup) and float(ocup) < 30 and dem >= 5:
        msgs.append("Baixa ocupacao da oferta")
    return "; ".join(msgs) if msgs else "Ok"


def _semaforo(situacao: str) -> str:
    s = str(situacao)
    if s == "Ok":
        return "Verde"
    if "elevada" in s or "longa" in s or "saturada" in s:
        return "Vermelho"
    return "Amarelo"


def _especialidade_com_oferta(
    fatos: pd.DataFrame, oferta_mes: pd.DataFrame
) -> pd.DataFrame:
    parts = []
    # historico: soma oferta de todos os meses
    oferta_hist = (
        oferta_mes.groupby("Especialidade", dropna=False)["Oferta (slots)"].sum().reset_index()
        if not oferta_mes.empty
        else pd.DataFrame(columns=["Especialidade", "Oferta (slots)"])
    )
    hist = _agg_esp(fatos)
    if not hist.empty:
        hist = hist.merge(oferta_hist, on="Especialidade", how="left")
        hist["Oferta (slots)"] = hist["Oferta (slots)"].fillna(0).astype(int)
        hist["% Ocupacao"] = hist.apply(
            lambda r: round(100.0 * float(r["Realizado"]) / r["Oferta (slots)"], 1)
            if r["Oferta (slots)"]
            else None,
            axis=1,
        )
        hist.insert(0, "Periodo", "HISTORICO")
        hist["Situacao"] = hist.apply(_situacao, axis=1)
        hist["Semaforo"] = hist["Situacao"].map(_semaforo)
        parts.append(hist)
    for mes in _meses(fatos):
        part = _agg_esp(fatos[fatos["ano_mes"].astype(str) == mes])
        if part.empty:
            continue
        of_m = oferta_mes[oferta_mes["Mes"] == mes][["Especialidade", "Oferta (slots)"]]
        part = part.merge(of_m, on="Especialidade", how="left")
        part["Oferta (slots)"] = part["Oferta (slots)"].fillna(0).astype(int)
        part["% Ocupacao"] = part.apply(
            lambda r: round(100.0 * float(r.get("Realizado") or 0) / r["Oferta (slots)"], 1)
            if r["Oferta (slots)"]
            else None,
            axis=1,
        )
        part.insert(0, "Periodo", mes)
        part["Situacao"] = part.apply(_situacao, axis=1)
        part["Semaforo"] = part["Situacao"].map(_semaforo)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _oferta_ocupacao_sheet(prod: pd.DataFrame, esp: pd.DataFrame) -> pd.DataFrame:
    """Visao automatica de oferta (slots) x realizado - substitui metas manuais."""
    rows = []
    if not prod.empty:
        for _, r in prod.iterrows():
            rows.append(
                {
                    "Visao": "Por mes",
                    "Periodo": r["Mes"],
                    "Especialidade": "(todas)",
                    "Oferta (slots)": r["Oferta (slots)"],
                    "Demanda": r["Demanda"],
                    "Realizado": r["Realizado"],
                    "% Ocupacao": r["% Ocupacao (realizado/oferta)"],
                    "% Conclusao demanda": r["% Conclusao (realizado/demanda)"],
                    "Fila": r["Fila"],
                }
            )
    if not esp.empty:
        hist = esp[esp["Periodo"] == "HISTORICO"] if "Periodo" in esp.columns else esp
        for _, r in hist.iterrows():
            rows.append(
                {
                    "Visao": "Por especialidade (historico)",
                    "Periodo": "HISTORICO",
                    "Especialidade": r["Especialidade"],
                    "Oferta (slots)": r.get("Oferta (slots)"),
                    "Demanda": r.get("Demanda"),
                    "Realizado": r.get("Realizado"),
                    "% Ocupacao": r.get("% Ocupacao"),
                    "% Conclusao demanda": round(
                        100.0 * float(r.get("Realizado") or 0) / max(float(r.get("Demanda") or 1), 1),
                        1,
                    ),
                    "Fila": r.get("Fila"),
                }
            )
    return pd.DataFrame(rows)


def _staff_map(support: dict[str, pd.DataFrame]) -> pd.DataFrame:
    perfis = support["perfis"]
    up = support["usuarios_perfis"]
    usu = support["usuarios"]
    pes = support["pessoas"]
    if perfis.empty or up.empty or usu.empty:
        return pd.DataFrame()
    p = perfis.rename(columns={"id": "perfil_id", "nome": "perfil_nome"})[["perfil_id", "perfil_nome"]]
    u = usu.rename(columns={"id": "usuario_id"})[["usuario_id", "pessoa_id", "especialidade_id"]]
    m = up[["usuario_id", "perfil_id"]].merge(p, on="perfil_id", how="left").merge(u, on="usuario_id", how="left")
    if not pes.empty:
        pe = pes.rename(columns={"id": "pessoa_id"})[["pessoa_id", "nome_completo"]]
        m = m.merge(pe, on="pessoa_id", how="left")
    else:
        m["nome_completo"] = m["usuario_id"].astype(str).str[:8]
    m["papel"] = None
    m.loc[m["perfil_nome"].str.contains("Regulador", case=False, na=False), "papel"] = "Regulador"
    m.loc[m["perfil_nome"].str.contains("Teleconsultor", case=False, na=False), "papel"] = "Teleconsultor"
    return m


def _gestao_equipe(fatos: pd.DataFrame, support: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    staff = _staff_map(support)
    hist = support["historico"]
    env = support["envolvidos"]
    esp = support["especialidades"]
    empty = {"reguladores": pd.DataFrame({"aviso": ["Sem dados de reguladores."]}),
             "teleconsultores": pd.DataFrame({"aviso": ["Sem dados de teleconsultores."]})}
    if staff.empty:
        return empty

    regs = staff[staff["papel"] == "Regulador"][["usuario_id", "nome_completo", "perfil_nome"]].drop_duplicates(
        "usuario_id"
    )
    tels = staff[staff["papel"] == "Teleconsultor"][
        ["usuario_id", "nome_completo", "perfil_nome", "especialidade_id"]
    ].drop_duplicates("usuario_id")

    # Regulacoes = primeira APROVADA por solicitacao, contada no usuario regulador
    reg_tbl = pd.DataFrame()
    if not hist.empty and not regs.empty:
        h = hist.copy()
        h["_st"] = h["status_novo"].astype(str).str.upper()
        h["_ts"] = pd.to_datetime(h.get("criado_em"), errors="coerce")
        apr = h[h["_st"].eq("APROVADA") & h["usuario_id"].isin(regs["usuario_id"])].sort_values("_ts")
        apr = apr.drop_duplicates("solicitacao_id", keep="first")
        g = apr.groupby("usuario_id").size().reset_index(name="Solicitacoes reguladas")
        reg_tbl = regs.merge(g, on="usuario_id", how="left")
        reg_tbl["Solicitacoes reguladas"] = reg_tbl["Solicitacoes reguladas"].fillna(0).astype(int)
        reg_tbl = reg_tbl.rename(columns={"nome_completo": "Regulador", "perfil_nome": "Perfil"})
        reg_tbl = reg_tbl[["Regulador", "Perfil", "Solicitacoes reguladas"]].sort_values(
            "Solicitacoes reguladas", ascending=False
        )

    # Teleconsultores: envolvidos + especialidade da solicitacao
    tel_tbl = pd.DataFrame()
    if not tels.empty:
        sol = fatos[["id", "especialidade_nome"]].rename(columns={"id": "solicitacao_id"}) if "id" in fatos.columns else pd.DataFrame()
        if sol.empty and not support["solicitacoes"].empty:
            sol_raw = support["solicitacoes"]
            sol = sol_raw[["id", "especialidade_solicitada_id"]].rename(columns={"id": "solicitacao_id"})
            if not esp.empty:
                esp_s = esp.rename(columns={"id": "especialidade_solicitada_id", "nome": "especialidade_nome"})
                sol = sol.merge(esp_s[["especialidade_solicitada_id", "especialidade_nome"]], how="left")
        base = env[env["usuario_id"].isin(tels["usuario_id"])].copy() if not env.empty else pd.DataFrame()
        if base.empty and not hist.empty:
            # fallback: REALIZADA
            h = hist.copy()
            h["_st"] = h["status_novo"].astype(str).str.upper()
            base = h[h["_st"].eq("REALIZADA") & h["usuario_id"].isin(tels["usuario_id"])][
                ["solicitacao_id", "usuario_id"]
            ]
        if not base.empty and not sol.empty:
            base = base.merge(sol, on="solicitacao_id", how="left")
            base = base.merge(tels[["usuario_id", "nome_completo", "perfil_nome"]], on="usuario_id", how="left")
            g = (
                base.groupby(
                    ["nome_completo", "perfil_nome", "especialidade_nome"], dropna=False
                )
                .agg(Consultas=("solicitacao_id", "nunique"))
                .reset_index()
                .rename(
                    columns={
                        "nome_completo": "Teleconsultor",
                        "perfil_nome": "Perfil",
                        "especialidade_nome": "Especialidade",
                    }
                )
            )
            # tambem total por teleconsultor
            tot = (
                base.groupby(["nome_completo", "perfil_nome"], dropna=False)
                .agg(Consultas=("solicitacao_id", "nunique"))
                .reset_index()
                .rename(columns={"nome_completo": "Teleconsultor", "perfil_nome": "Perfil"})
            )
            tot["Especialidade"] = "(todas)"
            tot["Visao"] = "1. Total do profissional"
            g["Visao"] = "2. Por especialidade"
            tel_tbl = pd.concat([tot, g], ignore_index=True, sort=False)
            tel_tbl = tel_tbl[
                ["Visao", "Teleconsultor", "Perfil", "Especialidade", "Consultas"]
            ].sort_values(["Visao", "Consultas"], ascending=[True, False])

    return {
        "reguladores": reg_tbl if not reg_tbl.empty else empty["reguladores"],
        "teleconsultores": tel_tbl if not tel_tbl.empty else empty["teleconsultores"],
    }


def _demografia(fatos: pd.DataFrame) -> pd.DataFrame:
    parts = []
    dims = [("Raca/cor", "raca"), ("Sexo biologico", "sexo_biologico"), ("Faixa etaria", "paciente_faixa_etaria")]
    frames = [("HISTORICO", fatos)] + [(m, fatos[fatos["ano_mes"].astype(str) == m]) for m in _meses(fatos)]
    for periodo, df in frames:
        total = max(len(df), 1)
        for dim, col in dims:
            if col not in df.columns:
                continue
            for cat, n in df[col].fillna("(nao informado)").astype(str).value_counts().items():
                parts.append(
                    {
                        "Periodo": periodo,
                        "Dimensao": dim,
                        "Categoria": cat,
                        "Solicitacoes": int(n),
                        "%": round(100.0 * n / total, 1),
                    }
                )
    return pd.DataFrame(parts)


def _indigenas(fatos: pd.DataFrame) -> pd.DataFrame:
    ind = (
        fatos[fatos["perfil_indigena"].isin(["Aldeado", "Nao aldeado"])].copy()
        if "perfil_indigena" in fatos.columns
        else fatos.iloc[0:0].copy()
    )
    if ind.empty:
        return pd.DataFrame({"aviso": ["Sem solicitacoes indigenas no periodo."]})
    keys = [
        c
        for c in [
            "perfil_indigena",
            "paciente_dsei_nome",
            "paciente_polo_nome",
            "paciente_aldeia_nome",
            "paciente_etnia_nome",
        ]
        if c in ind.columns
    ]
    parts = []
    frames = [("HISTORICO", ind)] + [(m, ind[ind["ano_mes"].astype(str) == m]) for m in _meses(ind)]
    for periodo, df in frames:
        if df.empty:
            continue
        g = df.groupby(keys, dropna=False).size().reset_index(name="Solicitacoes")
        g.insert(0, "Periodo", periodo)
        g = g.rename(
            columns={
                "perfil_indigena": "Perfil",
                "paciente_dsei_nome": "DSEI",
                "paciente_polo_nome": "Polo",
                "paciente_aldeia_nome": "Aldeia",
                "paciente_etnia_nome": "Etnia",
            }
        )
        parts.append(g.sort_values("Solicitacoes", ascending=False))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _desfechos(fatos: pd.DataFrame) -> pd.DataFrame:
    concl = (
        fatos[fatos["foi_concluida"].fillna(False)].copy()
        if "foi_concluida" in fatos.columns
        else fatos.iloc[0:0].copy()
    )
    if concl.empty or "tipo_desfecho" not in concl.columns:
        return pd.DataFrame({"aviso": ["Sem desfechos registrados."]})
    parts = []
    frames = [("HISTORICO", concl)] + [
        (m, concl[concl["ano_mes"].astype(str) == m]) for m in _meses(concl)
    ]
    for periodo, df in frames:
        total = max(len(df), 1)
        for tipo, n in df["tipo_desfecho"].fillna("(nao informado)").value_counts().items():
            parts.append(
                {
                    "Periodo": periodo,
                    "Visao": "Por desfecho",
                    "Desfecho": tipo,
                    "Especialidade": "",
                    "Solicitacoes": int(n),
                    "% entre concluidas": round(100.0 * n / total, 1),
                }
            )
        if "especialidade_nome" in df.columns:
            g = (
                df.groupby(["especialidade_nome", "tipo_desfecho"], dropna=False)
                .size()
                .reset_index(name="Solicitacoes")
            )
            for _, r in g.iterrows():
                parts.append(
                    {
                        "Periodo": periodo,
                        "Visao": "Desfecho x especialidade",
                        "Desfecho": r["tipo_desfecho"],
                        "Especialidade": r["especialidade_nome"],
                        "Solicitacoes": int(r["Solicitacoes"]),
                        "% entre concluidas": "",
                    }
                )
    return pd.DataFrame(parts)


def _sla_amigavel(fatos: pd.DataFrame) -> pd.DataFrame:
    """Tabela legivel: uma etapa por linha."""
    rows = []
    frames = [("HISTORICO", fatos)] + [(m, fatos[fatos["ano_mes"].astype(str) == m]) for m in _meses(fatos)]
    etapas = [
        (
            "1. Ate a regulacao",
            "Criacao da solicitacao ate a regulacao",
            "dias_ate_regulacao",
        ),
        (
            "2. Ate o agendamento",
            "Aprovacao ate o agendamento da consulta",
            "dias_ate_agendamento",
        ),
        (
            "3. Ate o atendimento",
            "Horario marcado (slot) ate a consulta realizada",
            "dias_ate_atendimento",
        ),
    ]
    for periodo, df in frames:
        for nome, meaning, col in etapas:
            if col not in df.columns:
                continue
            s = pd.to_numeric(df[col], errors="coerce")
            rows.append(
                {
                    "Periodo": periodo,
                    "Etapa": nome,
                    "O que mede": meaning,
                    "Solicitacoes com o dado": int(s.notna().sum()),
                    "Mediana (dias)": _median(s),
                    "Media (dias)": _mean(s),
                    "p95 (dias)": _p95(s),
                    "Leitura rapida": (
                        f"Metade dos casos levou ate {_median(s)} dia(s); "
                        f"os 5% mais demorados passaram de {_p95(s)} dia(s)."
                        if _median(s) is not None
                        else "Sem dados suficientes."
                    ),
                }
            )
        # prazo
        if (
            "regulado_apos_prazo" in df.columns
            and "tem_prazo_limite" in df.columns
            and "foi_regulada" in df.columns
        ):
            base = df[df["tem_prazo_limite"] & df["foi_regulada"]]
            pct = _rate(base["regulado_apos_prazo"]) if len(base) else None
            rows.append(
                {
                    "Periodo": periodo,
                    "Etapa": "SLA de prazo",
                    "O que mede": "% das regulacoes (com prazo) feitas apos o prazo_limite",
                    "Solicitacoes com o dado": int(len(base)),
                    "Mediana (dias)": "",
                    "Media (dias)": "",
                    "p95 (dias)": "",
                    "Leitura rapida": f"{pct}% reguladas apos o prazo." if pct is not None else "Sem prazo preenchido.",
                }
            )
    return pd.DataFrame(rows)


def _write_df(ws, df: pd.DataFrame, start_row: int = 1, start_col: int = 1) -> int:
    if df is None or df.empty:
        ws.cell(start_row, start_col, value="(sem dados)")
        return start_row
    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=start_row):
        for c_idx, value in enumerate(row, start=start_col):
            cell = ws.cell(r_idx, c_idx, value=value if pd.notna(value) else None)
            cell.border = THIN
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            if r_idx == start_row:
                cell.fill = FILL_NAVY
                cell.font = FONT_WHITE
            else:
                cell.font = FONT_NORMAL
    for i, col in enumerate(df.columns, start=start_col):
        ws.column_dimensions[get_column_letter(i)].width = min(max(14, len(str(col)) + 2), 40)
    return start_row + len(df)


def _style_sheet(ws, df: pd.DataFrame, title: str, note: str | None = None) -> None:
    ws["A1"] = title
    ws["A1"].font = FONT_TITLE
    start = 3
    if note:
        ws["A2"] = note
        ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="666666")
    last = _write_df(ws, df, start_row=start, start_col=1)
    if "Semaforo" in df.columns:
        idx = list(df.columns).index("Semaforo") + 1
        for r in range(start + 1, last + 1):
            cell = ws.cell(r, idx)
            val = str(cell.value or "")
            cell.fill = {"Verde": FILL_GREEN, "Amarelo": FILL_YELLOW, "Vermelho": FILL_RED}.get(
                val, PatternFill()
            )
    ws.freeze_panes = f"A{start + 1}"
    if df.shape[0] > 0:
        ws.auto_filter.ref = f"A{start}:{get_column_letter(df.shape[1])}{last}"


def _kpi_box(ws, row: int, col: int, label: str, value: Any) -> None:
    c1 = ws.cell(row, col, value=label)
    c1.fill = FILL_NAVY
    c1.font = FONT_WHITE
    c1.alignment = Alignment(wrap_text=True, horizontal="center")
    c1.border = THIN
    c2 = ws.cell(row + 1, col, value="-" if value is None else value)
    c2.fill = FILL_LIGHT
    c2.font = FONT_KPI
    c2.alignment = Alignment(horizontal="center", vertical="center")
    c2.border = THIN
    ws.row_dimensions[row + 1].height = 28


def _add_line(ws, header_row: int, last_row: int, cats_col: int, data_cols: list[int], title: str, anchor: str):
    if last_row <= header_row:
        return
    chart = LineChart()
    chart.title = title
    chart.style = 10
    chart.height = 9
    chart.width = 16
    for col in data_cols:
        chart.add_data(Reference(ws, min_col=col, min_row=header_row, max_row=last_row), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=cats_col, min_row=header_row + 1, max_row=last_row))
    ws.add_chart(chart, anchor)


def _add_bar(ws, header_row: int, last_row: int, cats_col: int, data_cols: list[int], title: str, anchor: str):
    if last_row <= header_row:
        return
    chart = BarChart()
    chart.type = "col"
    chart.grouping = "clustered"
    chart.title = title
    chart.style = 10
    chart.height = 9
    chart.width = 16
    for col in data_cols:
        chart.add_data(Reference(ws, min_col=col, min_row=header_row, max_row=last_row), titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=cats_col, min_row=header_row + 1, max_row=last_row))
    ws.add_chart(chart, anchor)


def write_painel_executivo(
    fatos: pd.DataFrame,
    output_path: Path,
    base_dir: Path | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fatos = enrich_fatos(fatos)
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[1] / "data_pg"
    support = _load_support(base_dir)
    oferta_mes = _oferta_por_especialidade_mes(support)
    prod = _producao_mensal(fatos, oferta_mes)
    esp = _especialidade_com_oferta(fatos, oferta_mes)
    oferta_ocup = _oferta_ocupacao_sheet(prod, esp)
    equipe = _gestao_equipe(fatos, support)
    sla = _sla_amigavel(fatos)
    meses = _meses(fatos)
    mes_ref = meses[-1] if meses else "-"
    k_hist = _kpi(fatos)
    k_mes = _kpi(fatos[fatos["ano_mes"].astype(str) == mes_ref]) if mes_ref != "-" else k_hist

    wb = Workbook()

    # ---- dados graficos (oculto) ----
    ws_d = wb.active
    ws_d.title = "_DadosGraficos"
    # bloco A: producao mensal para graficos
    prod_chart = prod[["Mes", "Demanda", "Realizado", "Fila"]].copy() if not prod.empty else pd.DataFrame()
    last_prod = _write_df(ws_d, prod_chart, start_row=1, start_col=1)
    # bloco B: top especialidades
    top = (
        esp[esp["Periodo"] == "HISTORICO"][["Especialidade", "Demanda", "Fila", "Realizado"]].head(10)
        if not esp.empty and "Periodo" in esp.columns
        else pd.DataFrame()
    )
    header_top = last_prod + 3
    ws_d.cell(header_top - 1, 1, value="TOP_ESP")
    last_top = _write_df(ws_d, top, start_row=header_top, start_col=1)
    # bloco C: medianas SLA por periodo (somente etapas 1-3)
    sla_chart = (
        sla[sla["Etapa"].astype(str).str.startswith(("1.", "2.", "3."))]
        .pivot_table(index="Periodo", columns="Etapa", values="Mediana (dias)", aggfunc="first")
        .reset_index()
        if not sla.empty
        else pd.DataFrame()
    )
    header_sla = last_top + 3
    last_sla = _write_df(ws_d, sla_chart, start_row=header_sla, start_col=1)
    ws_d.sheet_state = "hidden"

    # ---- Painel Executivo (capa limpa) ----
    ws = wb.create_sheet("Painel Executivo", 0)
    ws["A1"] = "Painel Executivo - Telessaude UFAM"
    ws["A1"].font = FONT_TITLE
    ws.merge_cells("A1:J1")
    ws["A2"] = (
        f"Gerado {_now_utc_iso()[:10]} | Dados {meses[0] if meses else '-'} a {mes_ref} | "
        "Tudo automatico a partir da plataforma (oferta = slots do calendario)"
    )
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="666666")
    ws.merge_cells("A2:J2")

    ws["A4"] = "HISTORICO"
    ws["A4"].font = FONT_SUB
    for col, (lab, val) in enumerate(
        [
            ("Solicitacoes", k_hist["solicitacoes"]),
            ("Realizadas", k_hist["realizadas"]),
            ("Em fila", k_hist["em_fila"]),
            ("Canceladas", k_hist["canceladas"]),
            ("% Reguladas", k_hist["pct_reguladas"]),
            ("% Concluidas", k_hist["pct_concluidas"]),
            ("Espera regulacao (d)", k_hist["med_reg"]),
            ("Espera agenda (d)", k_hist["med_ag"]),
            ("Espera atendimento (d)", k_hist["med_at"]),
            ("% apos prazo", k_hist["pct_apos_prazo"]),
        ],
        start=1,
    ):
        _kpi_box(ws, 5, col, lab, val)

    ws["A8"] = f"MES MAIS RECENTE ({mes_ref})"
    ws["A8"].font = FONT_SUB
    for col, (lab, val) in enumerate(
        [
            ("Solicitacoes", k_mes["solicitacoes"]),
            ("Realizadas", k_mes["realizadas"]),
            ("Em fila", k_mes["em_fila"]),
            ("Canceladas", k_mes["canceladas"]),
            ("% Reguladas", k_mes["pct_reguladas"]),
            ("% Concluidas", k_mes["pct_concluidas"]),
            ("Espera regulacao (d)", k_mes["med_reg"]),
            ("Espera agenda (d)", k_mes["med_ag"]),
            ("Espera atendimento (d)", k_mes["med_at"]),
            ("Municipios", k_mes["municipios"]),
        ],
        start=1,
    ):
        _kpi_box(ws, 9, col, lab, val)

    ws["A12"] = "GRAFICOS (fonte oculta na aba _DadosGraficos)"
    ws["A12"].font = FONT_SUB
    # graficos ancorados em area limpa (sem tabelas abaixo)
    if not prod_chart.empty:
        chart1 = LineChart()
        chart1.title = "Demanda x Realizado (mensal)"
        chart1.style = 10
        chart1.height = 9
        chart1.width = 15
        chart1.add_data(Reference(ws_d, min_col=2, min_row=1, max_col=3, max_row=last_prod), titles_from_data=True)
        chart1.set_categories(Reference(ws_d, min_col=1, min_row=2, max_row=last_prod))
        ws.add_chart(chart1, "A14")

        chart2 = BarChart()
        chart2.type = "col"
        chart2.grouping = "clustered"
        chart2.title = "Demanda, Realizado e Fila"
        chart2.style = 10
        chart2.height = 9
        chart2.width = 15
        chart2.add_data(Reference(ws_d, min_col=2, min_row=1, max_col=4, max_row=last_prod), titles_from_data=True)
        chart2.set_categories(Reference(ws_d, min_col=1, min_row=2, max_row=last_prod))
        ws.add_chart(chart2, "I14")

    if not top.empty:
        chart3 = BarChart()
        chart3.type = "col"
        chart3.grouping = "clustered"
        chart3.title = "Top especialidades - Demanda e Fila"
        chart3.style = 10
        chart3.height = 9
        chart3.width = 18
        chart3.add_data(
            Reference(ws_d, min_col=2, min_row=header_top, max_col=3, max_row=last_top),
            titles_from_data=True,
        )
        chart3.set_categories(Reference(ws_d, min_col=1, min_row=header_top + 1, max_row=last_top))
        ws.add_chart(chart3, "A30")

    for i in range(1, 12):
        ws.column_dimensions[get_column_letter(i)].width = 13

    # ---- demais abas ----
    ws = wb.create_sheet("Producao Mensal")
    _style_sheet(
        ws,
        prod,
        "Producao Mensal",
        "Demanda = criadas no mes. Oferta = slots do calendario. Ocupacao = realizado/oferta (automatico).",
    )

    ws = wb.create_sheet("Por Especialidade")
    _style_sheet(
        ws,
        esp,
        "Por Especialidade",
        "Filtre Periodo=HISTORICO ou AAAA-MM. Oferta/ocupacao automaticas via calendario. Sem preenchimento manual.",
    )

    ws = wb.create_sheet("Oferta e Ocupacao")
    _style_sheet(
        ws,
        oferta_ocup,
        "Oferta e Ocupacao (automatico)",
        "Substitui o preenchimento manual de metas: oferta = quantidade de horarios cadastrados no calendario.",
    )

    ws = wb.create_sheet("Tempos de Espera")
    _style_sheet(
        ws,
        sla,
        "Tempos de Espera (SLA)",
        "Leia a coluna 'Leitura rapida'. Cada etapa do fluxo tem mediana, media e p95 em dias.",
    )
    # grafico de medianas ao lado, sem sobrepor: dados ja no _DadosGraficos
    if not sla_chart.empty and last_sla > header_sla:
        chart = LineChart()
        chart.title = "Medianas por etapa (dias)"
        chart.style = 10
        chart.height = 9
        chart.width = 14
        ncols = sla_chart.shape[1]
        chart.add_data(
            Reference(ws_d, min_col=2, min_row=header_sla, max_col=ncols, max_row=last_sla),
            titles_from_data=True,
        )
        chart.set_categories(Reference(ws_d, min_col=1, min_row=header_sla + 1, max_row=last_sla))
        ws.add_chart(chart, "J3")

    # Gestao da Equipe - duas tabelas
    ws = wb.create_sheet("Gestao da Equipe")
    ws["A1"] = "Gestao da Equipe"
    ws["A1"].font = FONT_TITLE
    ws["A2"] = (
        "Reguladores: contagem de solicitacoes com primeira aprovacao (APROVADA). "
        "Teleconsultores: consultas vinculadas (profissionais envolvidos), por especialidade."
    )
    ws["A2"].font = Font(name="Calibri", size=10, italic=True, color="666666")
    ws["A4"] = "1) Solicitacoes reguladas por regulador"
    ws["A4"].font = FONT_SUB
    last_r = _write_df(ws, equipe["reguladores"], start_row=5, start_col=1)
    ws.cell(last_r + 2, 1, value="2) Consultas por teleconsultor (por especialidade)").font = FONT_SUB
    _write_df(ws, equipe["teleconsultores"], start_row=last_r + 3, start_col=1)
    ws.freeze_panes = "A6"

    alertas = (
        esp[(esp["Periodo"] == "HISTORICO") & (esp["Situacao"] != "Ok")].copy()
        if not esp.empty and "Periodo" in esp.columns and "Situacao" in esp.columns
        else pd.DataFrame()
    )
    if alertas.empty:
        alertas = pd.DataFrame([{"Especialidade": "(nenhuma)", "Situacao": "Sem alertas", "Semaforo": "Verde"}])
    else:
        cols = [
            c
            for c in [
                "Especialidade",
                "Demanda",
                "Fila",
                "Realizado",
                "Oferta (slots)",
                "% Ocupacao",
                "Espera regulacao (dias)",
                "Situacao",
                "Semaforo",
            ]
            if c in alertas.columns
        ]
        alertas = alertas[cols].sort_values("Fila", ascending=False)

    ws = wb.create_sheet("Alertas")
    _style_sheet(ws, alertas, "Alertas", "Gerados automaticamente (fila, espera, ocupacao, conclusao).")

    ws = wb.create_sheet("Demografia")
    _style_sheet(ws, _demografia(fatos), "Demografia", "% sobre solicitacoes do periodo.")

    ws = wb.create_sheet("Indigenas")
    _style_sheet(
        ws,
        _indigenas(fatos),
        "Distribuicao Indigena",
        "Somente pacientes indigenas (aldeado / nao aldeado).",
    )

    ws = wb.create_sheet("Desfechos")
    _style_sheet(
        ws,
        _desfechos(fatos),
        "Desfechos",
        "Somente concluidas. Filtre Visao=Por desfecho para o resumo.",
    )

    instr = pd.DataFrame(
        [
            ("Painel Executivo", "Capa com KPIs e graficos. Detalhes nas abas seguintes."),
            ("Producao Mensal", "Serie mensal automatica. Oferta vem dos slots do calendario."),
            ("Por Especialidade", "Unica aba de especialidade (demanda, fila, oferta, ocupacao, espera, semaforo)."),
            ("Oferta e Ocupacao", "Substitui metas manuais: oferta=horarios cadastrados; ocupacao=realizado/oferta."),
            ("Tempos de Espera", "Tres etapas do fluxo + leitura em linguagem simples."),
            ("Gestao da Equipe", "Reguladores (aprovacoes) e teleconsultores (consultas x especialidade)."),
            ("Privacidade", "Sem CPF/nome de paciente. Nomes exibidos sao de profissionais da equipe."),
        ],
        columns=["Aba", "Orientacao"],
    )
    ws = wb.create_sheet("Instrucoes")
    _style_sheet(ws, instr, "Instrucoes", None)

    wb.save(output_path)
    return output_path


def build_painel_sheets(fatos: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compatibilidade minima."""
    fatos = enrich_fatos(fatos)
    return {"Producao Mensal": _producao_mensal(fatos, pd.DataFrame())}
