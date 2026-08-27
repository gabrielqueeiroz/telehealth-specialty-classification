"""Workbook Excel de gestão (macro) para a assessoria técnica.

Abas principais (2026-08):
- 00 Visao Gerencial (capa executiva: KPIs + evolução mensal + atenção)
- 00 Sinais (detalhe rastreável dos sinais)
- 01 Geral … 04 Envelhecimento
- 05 Regulacao
- 06 Teleconsultores
- 07a–07d Unidades (uma aba por visão, colunas só do recorte)
- 08 Demografia … 09 Indigenas
- 10 Troca especialidade
- 11 Desfechos
- 99 Dicionario

A antiga aba «Indicadores Especialidade» foi removida (era só cruzamento de Estoque/Envelhecimento/Tempos);
esses sinais continuam em 00 Sinais / capa.

Verificações de qualidade rodam internamente; limitações agregadas vão a 00 Sinais.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json

import pandas as pd
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# Abas executivas (capa + detalhe dos sinais)
SHEET_VISAO = "00 Visao Gerencial"
SHEET_SINAIS = "00 Sinais"

# Unidades: 4 abas estreitas (evita matriz esparsa com rolagem horizontal)
SHEET_UNID_UTIL = "07a Unid Utilizacao"
SHEET_UNID_FLUXO = "07b Unid Interacao"
SHEET_UNID_EVO = "07c Unid Evolucao"
SHEET_UNID_ESP = "07d Unid Especialidade"

# (aba Excel, valor de secao no DF interno, colunas do recorte)
UNIDADES_EXPORT_SPECS: list[tuple[str, str, list[str]]] = [
    (
        SHEET_UNID_UTIL,
        "Utilização da plataforma",
        [
            "secao",
            "periodo",
            "unidade",
            "municipio",
            "cnes",
            "total_historico",
            "em_aberto",
            "concluidas",
            "canceladas",
            "ultimos_30_dias",
            "ultimos_60_dias",
            "ultimos_90_dias",
            "primeira_solicitacao",
            "ultima_solicitacao",
            "dias_desde_ultima_solicitacao",
            "n_meses_com_solicitacao",
            "especialidade_mais_solicitada",
        ],
    ),
    (
        SHEET_UNID_FLUXO,
        "Interação com o fluxo",
        [
            "secao",
            "periodo",
            "unidade",
            "municipio",
            "cnes",
            "total_historico",
            "solicitacoes_com_pendencia",
            "pct_com_pendencia",
            "n_ciclos_pendencia",
            "media_ciclos_por_solicitacao",
            "n_ciclos_com_tempo_resposta",
            "media_dias_resposta_unidade",
            "mediana_dias_resposta_unidade",
        ],
    ),
    (
        SHEET_UNID_EVO,
        "Evolução mensal de utilização",
        [
            "secao",
            "periodo",
            "unidade",
            "municipio",
            "cnes",
            "solicitacoes_no_mes",
            "variacao_vs_mes_anterior",
        ],
    ),
    (
        SHEET_UNID_ESP,
        "Demanda por especialidade",
        [
            "secao",
            "periodo",
            "unidade",
            "municipio",
            "cnes",
            "especialidade",
            "quantidade",
            "pct_da_unidade",
        ],
    ),
]

SINAIS_COL_LABELS = {
    "secao": "Seção",
    "objeto": "Objeto",
    "sinal_observado": "O que observamos",
    "evidencia": "Evidência",
    "periodo": "Período",
    "investigar_na_geral": "Como filtrar na aba Geral",
    "aba_origem": "Aba de origem",
    "categoria": "Categoria",
    "valor": "Valor",
    "como_foi_selecionado": "Como foi selecionado",
}

RACA_ORDEM = [
    "BRANCA",
    "PRETA",
    "PARDA",
    "AMARELA",
    "INDIGENA",
    "INDIGENA_NAO_ALDEADO",
    "NAO_INFORMADO",
]

STATUS_ORDEM = [
    "AGUARDANDO_REGULACAO",
    "PENDENTE_UNIDADE",
    "PENDENTE_CENTRAL",
    "APROVADA",
    "AGENDADA",
    "REALIZADA",
    "CANCELADA",
]


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _perfil_indigena(raca: Any) -> str | None:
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


def _agg_volume(
    df: pd.DataFrame,
    keys: list[str],
    *,
    count_name: str = "n_solicitacoes",
) -> pd.DataFrame:
    keys_ok = [k for k in keys if k in df.columns]
    if not keys_ok or df.empty:
        return pd.DataFrame()
    g = df.groupby(keys_ok, dropna=False)
    out = g.size().reset_index(name=count_name)
    if "dias_ate_regulacao" in df.columns:
        med = g["dias_ate_regulacao"].median().reset_index(name="mediana_dias_ate_regulacao")
        out = out.merge(med, on=keys_ok, how="left")
        out["mediana_dias_ate_regulacao"] = out["mediana_dias_ate_regulacao"].round(1)
    if "foi_regulada" in df.columns:
        taxa = g["foi_regulada"].mean().reset_index(name="taxa_regulacao_pct")
        out = out.merge(taxa, on=keys_ok, how="left")
        out["taxa_regulacao_pct"] = (out["taxa_regulacao_pct"] * 100).round(1)
    sort_keys = [k for k in ["periodo", "ano_mes", count_name] if k in out.columns]
    if not sort_keys:
        return out.reset_index(drop=True)
    ascending = [True] * (len(sort_keys) - 1) + [False]
    return out.sort_values(sort_keys, ascending=ascending).reset_index(drop=True)


def _agg_historico_e_mensal(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    hist = _agg_volume(df, keys)
    if not hist.empty:
        hist = hist.copy()
        hist.insert(0, "periodo", "HISTORICO")
        parts.append(hist)
    if "ano_mes" in df.columns and not df.empty:
        mensal = _agg_volume(df, ["ano_mes", *keys])
        if not mensal.empty:
            mensal = mensal.rename(columns={"ano_mes": "periodo"})
            parts.append(mensal)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _pct_solicitacoes(df: pd.DataFrame, col: str = "n_solicitacoes") -> pd.DataFrame:
    if df.empty or col not in df.columns or "periodo" not in df.columns:
        return df
    out = df.copy()
    totais = out.groupby("periodo", dropna=False)[col].transform("sum")
    out["pct_solicitacoes"] = ((out[col] / totais) * 100).round(1).where(totais > 0, 0.0)
    return out


def _agg_desfechos_concluidas(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Agrega concluídas com medianas até agendamento e conclusão."""
    keys_ok = [k for k in keys if k in df.columns]
    if not keys_ok or df.empty:
        return pd.DataFrame()
    g = df.groupby(keys_ok, dropna=False)
    out = g.size().reset_index(name="quantidade")
    for src, dst in (
        ("dias_solicitacao_agendamento", "mediana_dias_ate_agendamento"),
        ("dias_solicitacao_realizacao", "mediana_dias_ate_conclusao"),
    ):
        if src in df.columns:
            med = g[src].median().reset_index(name=dst)
            out = out.merge(med, on=keys_ok, how="left")
            out[dst] = pd.to_numeric(out[dst], errors="coerce").round(1)
    sort_keys = [k for k in ["periodo", "quantidade"] if k in out.columns]
    if sort_keys:
        out = out.sort_values(sort_keys, ascending=[True, False][: len(sort_keys)])
    return out.reset_index(drop=True)


def _desfechos_por_periodo(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    hist = _agg_desfechos_concluidas(df, keys)
    if not hist.empty:
        hist = hist.copy()
        hist.insert(0, "periodo", "HISTORICO")
        parts.append(hist)
    if "mes_conclusao" in df.columns and not df.empty:
        mensal = _agg_desfechos_concluidas(df, ["mes_conclusao", *keys])
        if not mensal.empty:
            mensal = mensal.rename(columns={"mes_conclusao": "periodo"})
            parts.append(mensal)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _sheet_desfechos(enr: pd.DataFrame) -> pd.DataFrame:
    work = enr[
        enr["foi_realizada_evento"].fillna(False)
        | (enr["foi_concluida"].fillna(False) if "foi_concluida" in enr.columns else False)
    ].copy()
    if work.empty:
        return pd.DataFrame({"aviso": ["Sem solicitações concluídas."]})
    work["desfecho"] = work["tipo_desfecho"] if "tipo_desfecho" in work.columns else pd.NA
    work["especialidade"] = work.get("especialidade_solicitada", pd.NA)
    work["mes_conclusao"] = _mes(work["data_realizacao"]) if "data_realizacao" in work.columns else pd.NA
    parts: list[pd.DataFrame] = []
    por = _desfechos_por_periodo(work, ["desfecho"])
    if not por.empty:
        por = _pct_solicitacoes(por, col="quantidade")
        por.insert(0, "secao", "Por desfecho")
        parts.append(por)
    cruz = _desfechos_por_periodo(work, ["especialidade", "desfecho"])
    if not cruz.empty:
        cruz.insert(0, "secao", "Desfecho por especialidade")
        parts.append(cruz)
    if not parts:
        return pd.DataFrame({"aviso": ["Sem solicitações concluídas."]})
    preferred = [
        "secao",
        "periodo",
        "especialidade",
        "desfecho",
        "quantidade",
        "pct_solicitacoes",
        "mediana_dias_ate_agendamento",
        "mediana_dias_ate_conclusao",
    ]
    out = pd.concat(parts, ignore_index=True, sort=False)
    cols = [c for c in preferred if c in out.columns] + [c for c in out.columns if c not in preferred]
    return _add_filtro_periodo(out[cols])


def _limitacoes_interpretacao(qualidade: pd.DataFrame, meta: dict[str, Any]) -> list[dict[str, str]]:
    """Limitações agregadas que afetam a leitura gerencial (sem granularidade por solicitação)."""
    rows: list[dict[str, str]] = []
    q = qualidade.copy() if qualidade is not None and not qualidade.empty else pd.DataFrame()
    if not q.empty and "tipo" in q.columns:
        q = q[~q["tipo"].astype(str).str.startswith("_")].copy()
        cnt = q.groupby("tipo", dropna=False).size()
        for tipo, n in cnt.sort_values(ascending=False).items():
            if tipo not in QUALIDADE_IMPACTO:
                continue
            rows.append(
                {
                    "limitacao": QUALIDADE_SINAL.get(str(tipo), str(tipo)),
                    "quantidade": str(int(n)),
                    "impacto": QUALIDADE_IMPACTO[str(tipo)],
                    "abas_afetadas": _abas_afetadas_por_tipo(str(tipo)),
                }
            )
    cov = meta.get("cobertura") or {}
    n_real = int(meta.get("n_realizadas") or 0)
    n_obs = int((cov.get("especialidade_observada") or {}).get("n") or 0)
    n_inf = int((cov.get("especialidade_inferida") or {}).get("n") or 0)
    n_aval = int((cov.get("troca_especialidade_avaliavel") or {}).get("n") or 0)
    if n_real and n_inf:
        rows.append(
            {
                "limitacao": "Especialidade do atendimento inferida em parte das conclusões",
                "quantidade": f"{n_inf}/{n_real}",
                "impacto": (
                    "Registros inferidos a partir da especialidade solicitada não sustentam "
                    "conclusões sobre troca de especialidade."
                ),
                "abas_afetadas": "10 Troca especialidade, 06 Teleconsultores",
            }
        )
    if n_real and n_aval < n_real:
        rows.append(
            {
                "limitacao": "Cobertura parcial para taxa de troca de especialidade observada",
                "quantidade": f"{n_aval}/{n_real} avaliáveis",
                "impacto": (
                    f"A taxa principal usa somente {n_aval} atendimentos com especialidade "
                    "observada no profissional que concluiu."
                ),
                "abas_afetadas": "10 Troca especialidade, 00 Visao Gerencial",
            }
        )
    if n_real and n_obs < n_real:
        rows.append(
            {
                "limitacao": "Especialidade efetiva observada em parte dos atendimentos concluídos",
                "quantidade": f"{n_obs}/{n_real}",
                "impacto": "Produção por especialidade de atendimento depende de cadastro do teleconsultor.",
                "abas_afetadas": "06 Teleconsultores, 01 Geral",
            }
        )
    return rows


def _abas_afetadas_por_tipo(tipo: str) -> str:
    mapping = {
        "conclusao_operacional_assessoria_regulacao": "06 Teleconsultores, 10 Troca especialidade, 01 Geral",
        "especialidade_atendimento_inferida": "10 Troca especialidade, 06 Teleconsultores",
        "especialidade_atendimento_nao_identificada": "06 Teleconsultores, 11 Desfechos",
        "teleconsultor_sem_especialidade_cadastro": "06 Teleconsultores",
        "realizada_sem_teleconsultor_identificavel": "06 Teleconsultores",
        "regulada_sem_regulador_identificavel": "05 Regulacao",
        "agendado_sem_timestamp": "02 Tempos de espera, 11 Desfechos",
        "concluido_sem_timestamp": "11 Desfechos, 02 Tempos de espera",
        "regulado_sem_evento": "02 Tempos de espera, 05 Regulacao",
        "timestamp_incompativel": "02 Tempos de espera",
    }
    return mapping.get(tipo, "01 Geral")


_GESTAO_DROP_COLS = {
    "id_solicitacao",
    "usuario_id",
    "regulador_evento_id",
    "teleconsultor_evento_id",
    "visao",
    "tipo",
    "origem_especialidade_atendimento",
    "avaliavel_troca_especialidade",
    "como_foi_regulada",
    "como_foi_selecionado",
    "categoria",
    "valor",
    "aba_origem",
}


def _sanitize_gestao_sheet(df: pd.DataFrame, sheet_name: str) -> pd.DataFrame:
    """Remove campos técnicos do arquivo destinado à gestão."""
    if df is None or df.empty:
        return df
    out = df.copy()
    drop_always = {c for c in out.columns if c.endswith("_id") or c in {"id_solicitacao", "usuario_id"}}
    drop_by_sheet: set[str] = set()
    if sheet_name == "01 Geral":
        drop_by_sheet = {
            "origem_especialidade_atendimento",
            "avaliavel_troca_especialidade",
            "como_foi_regulada",
        }
    elif sheet_name in {"05 Regulacao", "06 Teleconsultores", "08 Demografia", "09 Indigenas", "11 Desfechos"}:
        drop_by_sheet = {"visao"}
    elif sheet_name not in {SHEET_VISAO, SHEET_SINAIS}:
        drop_by_sheet = _GESTAO_DROP_COLS & set(out.columns)
    out = out.drop(columns=list(drop_always | drop_by_sheet), errors="ignore")
    return out


def _rate(series: pd.Series) -> float | None:
    if series is None or len(series) == 0:
        return None
    s = series.dropna()
    if len(s) == 0:
        return None
    return round(float(s.astype(bool).mean() * 100), 1)


def _resumo_bloco(df: pd.DataFrame, rotulo_periodo: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "periodo": rotulo_periodo,
        "n_solicitacoes": int(len(df)),
        "n_municipios": int(df["municipio_nome"].nunique()) if "municipio_nome" in df.columns else None,
        "n_especialidades": int(df["especialidade_nome"].nunique())
        if "especialidade_nome" in df.columns
        else None,
        "n_unidades": int(df["unidade_origem_nome"].nunique())
        if "unidade_origem_nome" in df.columns
        else None,
        "taxa_regulacao_pct": _rate(df["foi_regulada"]) if "foi_regulada" in df.columns else None,
        "mediana_dias_ate_regulacao": round(float(df["dias_ate_regulacao"].median()), 1)
        if (not df.empty and "dias_ate_regulacao" in df.columns and df["dias_ate_regulacao"].notna().any())
        else None,
        "pct_regulado_apos_prazo": None,
        "taxa_conclusao_pct": _rate(df["foi_concluida"]) if "foi_concluida" in df.columns else None,
        "taxa_cancelamento_pct": _rate(df["foi_cancelada"]) if "foi_cancelada" in df.columns else None,
        "taxa_pendencia_pct": _rate(df["teve_pendencia"]) if "teve_pendencia" in df.columns else None,
    }
    if "regulado_apos_prazo" in df.columns and "tem_prazo_limite" in df.columns:
        base_prazo = df[df["tem_prazo_limite"].fillna(False) & df["foi_regulada"].fillna(False)]
        row["pct_regulado_apos_prazo"] = _rate(base_prazo["regulado_apos_prazo"]) if len(base_prazo) else None
        row["n_com_prazo_e_regulacao"] = int(len(base_prazo))
    if "status" in df.columns and not df.empty:
        for st in STATUS_ORDEM:
            row[f"n_status_{st.lower()}"] = int((df["status"].astype(str) == st).sum())
        extras = sorted(set(df["status"].dropna().astype(str)) - set(STATUS_ORDEM))
        for st in extras:
            row[f"n_status_{st.lower()}"] = int((df["status"].astype(str) == st).sum())
    counts: dict[str, int] = {}
    if "raca" in df.columns and not df.empty:
        for raca, n in df["raca"].value_counts(dropna=False).items():
            label = str(raca).strip().upper() if pd.notna(raca) else "NAO_INFORMADO"
            counts[label] = counts.get(label, 0) + int(n)
    for raca in RACA_ORDEM:
        row[f"n_{raca.lower()}"] = int(counts.pop(raca, 0))
    for raca, n in sorted(counts.items()):
        row[f"n_{raca.lower()}"] = int(n)
    return row


def enrich_fatos_demografia(fatos: pd.DataFrame) -> pd.DataFrame:
    if fatos.empty:
        return fatos
    out = fatos.copy()
    if "raca" in out.columns and "perfil_indigena" not in out.columns:
        out["perfil_indigena"] = out["raca"].map(_perfil_indigena)
    # flags derivadas se a exportação antiga não tiver
    if "foi_cancelada" not in out.columns and "status" in out.columns:
        out["foi_cancelada"] = out["status"].astype(str).str.upper().eq("CANCELADA")
    if "foi_concluida" not in out.columns and "tipo_desfecho" in out.columns:
        out["foi_concluida"] = out["tipo_desfecho"].notna()
    if "foi_regulada" in out.columns:
        out["foi_regulada"] = out["foi_regulada"].fillna(False).astype(bool)
    for flag in [
        "foi_cancelada",
        "foi_concluida",
        "teve_pendencia",
        "tem_motivo_recusa",
        "tem_prazo_limite",
        "regulado_apos_prazo",
    ]:
        if flag in out.columns:
            out[flag] = out[flag].fillna(False).astype(bool)
    return out


def _dicionario_dados() -> pd.DataFrame:
    rows = [
        ("aba", "campo", "significado"),
        # gerais
        (
            "todas",
            "periodo",
            "HISTORICO = todas as solicitações juntas (união, não média dos meses). "
            "AAAA-MM = mês de criação da solicitação. Use AutoFiltro.",
        ),
        (
            "todas",
            "n_solicitacoes",
            "Contagem de solicitações (não de pacientes únicos).",
        ),
        (
            "todas",
            "pct_solicitacoes",
            "% das solicitações do mesmo periodo (denominador = total do periodo naquela visão).",
        ),
        (
            "todas",
            "mediana_dias_ate_regulacao",
            "Mediana de dias entre criação e data_regulacao (só quem foi regulado entra no cálculo da mediana).",
        ),
        (
            "todas",
            "taxa_regulacao_pct",
            "% de solicitações com data de regulação preenchida.",
        ),
        (
            "todas",
            "bloco / visao",
            "Quando presente, separa tipos de linha na mesma aba "
            "(ex.: STATUS vs SLA; por_desfecho vs cruzamentos; resumo_flags vs canceladas_por_*).",
        ),
        # Resumo
        (
            "Resumo",
            "n_municipios / n_especialidades / n_unidades",
            "Quantidade de valores DISTINTOS com pelo menos 1 solicitação no periodo. "
            "Não é o tamanho do cadastro (ex.: catálogo pode ter mais especialidades/unidades).",
        ),
        (
            "Resumo",
            "n_unidades (detalhe)",
            "Conta unidade_origem da solicitação. Se um DSEI estiver cadastrado como unidade "
            "e for a origem, entra nesse número. DSEI do paciente é outra dimensão (aba Indigenas).",
        ),
        (
            "Resumo",
            "pct_regulado_apos_prazo",
            "% dos regulados que TÊM prazo_limite e cuja regulação ocorreu depois do prazo (SLA).",
        ),
        (
            "Resumo",
            "n_com_prazo_e_regulacao",
            "Denominador do SLA: solicitações reguladas e com prazo_limite no periodo.",
        ),
        (
            "Resumo",
            "taxa_conclusao_pct",
            "% com desfecho registrado (foi_concluida).",
        ),
        (
            "Resumo",
            "taxa_cancelamento_pct",
            "% com status atual CANCELADA.",
        ),
        (
            "Resumo",
            "taxa_pendencia_pct",
            "% que passaram por status PENDENTE_* em algum momento do histórico.",
        ),
        (
            "Resumo",
            "n_status_*",
            "Estoque: quantas solicitações estão em cada status no periodo.",
        ),
        (
            "Resumo",
            "n_branca / n_preta / n_parda / … / n_indigena / n_indigena_nao_aldeado",
            "Contagem de solicitações por raça/cor no periodo (não pacientes únicos).",
        ),
        # Funil-SLA
        (
            "Funil-SLA",
            "bloco=STATUS",
            "Distribuição por status atual + pct_solicitacoes + taxa/mediana de regulação por status.",
        ),
        (
            "Funil-SLA",
            "bloco=SLA",
            "Uma linha por periodo com taxas agregadas: regulação, mediana dias, "
            "pct_regulado_apos_prazo, conclusão, cancelamento, pendência.",
        ),
        # Demografia
        (
            "Demografia",
            "raca",
            "Raça/cor da solicitação (cadastro do paciente). Inclui INDIGENA e INDIGENA_NAO_ALDEADO.",
        ),
        # Indígenas
        (
            "Indigenas",
            "escopo",
            "Somente solicitações com perfil indígena (aldeado ou não aldeado).",
        ),
        (
            "Indigenas",
            "perfil_indigena",
            "INDIGENA_ALDEADO (= raça INDIGENA no cadastro) ou INDIGENA_NAO_ALDEADO.",
        ),
        (
            "Indigenas",
            "paciente_dsei_nome / paciente_polo_nome / paciente_aldeia_nome / paciente_etnia_nome",
            "Atributos do paciente (não da unidade de origem). Podem ficar vazios se não cadastrados.",
        ),
        # Operacional
        (
            "Operacional",
            "municipio_nome × especialidade_nome",
            "Volume por município da unidade de origem × especialidade solicitada.",
        ),
        # Desfechos
        (
            "Desfechos",
            "escopo",
            "Apenas solicitações concluídas (com desfecho). pct_solicitacoes na visão por_desfecho "
            "é % entre as concluídas do periodo.",
        ),
        (
            "Desfechos",
            "visao",
            "por_desfecho | desfecho_x_tipo_consulta | desfecho_x_risco | desfecho_x_especialidade.",
        ),
        (
            "Desfechos",
            "tipo_desfecho",
            "Desfecho registrado (sem texto clínico).",
        ),
        (
            "Desfechos",
            "tipo_consulta",
            "Tipo atual da solicitação (não há histórico de troca de tipo nesta exportação).",
        ),
        # Atrito
        (
            "Atrito",
            "visao=resumo_flags",
            "Por periodo: n_canceladas, taxa_cancelamento_pct, n_com_pendencia, taxa_pendencia_pct.",
        ),
        (
            "Atrito",
            "visao=canceladas_por_* / pendencias_por_*",
            "Recortes das canceladas ou das que tiveram pendência "
            "(especialidade, município, risco ou status). Motivos em texto livre NÃO são exportados.",
        ),
        # Risco
        (
            "Risco",
            "visao=por_risco",
            "Volume e % por classificacao_risco no periodo.",
        ),
        (
            "Risco",
            "visao=risco_x_status",
            "Cruzamento classificacao_risco × status atual.",
        ),
        (
            "Risco",
            "classificacao_risco",
            "ELETIVO / NAO_URGENTE / URGENTE / EMERGENCIA.",
        ),
        # Base
        (
            "Base",
            "id_solicitacao",
            "UUID da solicitação para rastreio na plataforma (sem CPF/nome).",
        ),
        (
            "Base",
            "dias_ate_regulacao",
            "Dias (criação → regulação) por solicitação; vazio se ainda não regulada.",
        ),
        (
            "Base",
            "foi_regulada / foi_concluida / foi_cancelada / teve_pendencia / regulado_apos_prazo",
            "Flags booleanas por solicitação (útil para filtros no Excel).",
        ),
        (
            "Base",
            "unidade_origem_nome",
            "Unidade de origem da solicitação (pode ser UBS, hospital, DSEI etc. conforme cadastro).",
        ),
        (
            "Base",
            "paciente_dsei_nome (e polo/aldeia/etnia)",
            "DSEI/polo/aldeia/etnia do paciente — distinto da unidade de origem.",
        ),
        (
            "Base",
            "tipo_desfecho / data_conclusao",
            "Preenchidos quando há conclusão; vazios caso contrário.",
        ),
        # privacidade
        (
            "privacidade",
            "textos clínicos / CPF / nome / motivos em texto",
            "Não exportados. Apenas macrodados e identificador técnico (UUID).",
        ),
    ]
    return pd.DataFrame(rows[1:], columns=list(rows[0]))


def _funil_sla(fatos: pd.DataFrame) -> pd.DataFrame:
    status_tbl = _pct_solicitacoes(_agg_historico_e_mensal(fatos, ["status"]))
    if status_tbl.empty:
        return status_tbl
    # SLA agregado por período
    parts = []
    blocks = [("HISTORICO", fatos)]
    if "ano_mes" in fatos.columns:
        for m in sorted(fatos["ano_mes"].dropna().unique()):
            blocks.append((m, fatos[fatos["ano_mes"] == m]))
    for periodo, df in blocks:
        row = {
            "periodo": periodo,
            "bloco": "SLA",
            "n_solicitacoes": int(len(df)),
            "taxa_regulacao_pct": _rate(df["foi_regulada"]) if "foi_regulada" in df.columns else None,
            "mediana_dias_ate_regulacao": round(float(df["dias_ate_regulacao"].median()), 1)
            if "dias_ate_regulacao" in df.columns and df["dias_ate_regulacao"].notna().any()
            else None,
            "pct_regulado_apos_prazo": None,
            "taxa_conclusao_pct": _rate(df["foi_concluida"]) if "foi_concluida" in df.columns else None,
            "taxa_cancelamento_pct": _rate(df["foi_cancelada"]) if "foi_cancelada" in df.columns else None,
            "taxa_pendencia_pct": _rate(df["teve_pendencia"]) if "teve_pendencia" in df.columns else None,
        }
        if "regulado_apos_prazo" in df.columns and "tem_prazo_limite" in df.columns:
            base = df[df["tem_prazo_limite"] & df["foi_regulada"]]
            row["pct_regulado_apos_prazo"] = _rate(base["regulado_apos_prazo"]) if len(base) else None
            row["n_com_prazo_e_regulacao"] = int(len(base))
        parts.append(row)
    sla = pd.DataFrame(parts)
    status_tbl = status_tbl.copy()
    status_tbl.insert(1, "bloco", "STATUS")
    # alinhar colunas
    for c in sla.columns:
        if c not in status_tbl.columns:
            status_tbl[c] = None
    for c in status_tbl.columns:
        if c not in sla.columns:
            sla[c] = None
    cols = ["periodo", "bloco", "status", "n_solicitacoes", "pct_solicitacoes"] + [
        c
        for c in [
            "taxa_regulacao_pct",
            "mediana_dias_ate_regulacao",
            "pct_regulado_apos_prazo",
            "n_com_prazo_e_regulacao",
            "taxa_conclusao_pct",
            "taxa_cancelamento_pct",
            "taxa_pendencia_pct",
        ]
        if c in status_tbl.columns or c in sla.columns
    ]
    out = pd.concat([status_tbl, sla], ignore_index=True, sort=False)
    return out[[c for c in cols if c in out.columns]]


def build_gestao_sheets(fatos: pd.DataFrame) -> dict[str, pd.DataFrame]:
    fatos = enrich_fatos_demografia(fatos)
    sheets: dict[str, pd.DataFrame] = {}

    meses = (
        sorted(fatos["ano_mes"].dropna().unique().tolist())
        if "ano_mes" in fatos.columns
        else []
    )
    mes_ref = meses[-1] if meses else None
    mes_min = meses[0] if meses else None

    sheets["0 Dicionario"] = _dicionario_dados()

    resumo_rows = [_resumo_bloco(fatos, "HISTORICO")]
    for m in meses:
        resumo_rows.append(_resumo_bloco(fatos[fatos["ano_mes"] == m], m))
    resumo = pd.DataFrame(resumo_rows)
    resumo.insert(
        0,
        "nota",
        [
            f"Gerado {_now_utc_iso()[:10]} | Histórico {mes_min or '—'}→{mes_ref or '—'} | "
            "Filtre periodo. Ver aba 0 Dicionario."
        ]
        + [""] * (len(resumo_rows) - 1),
    )
    sheets["1 Resumo"] = resumo

    sheets["2 Funil-SLA"] = _funil_sla(fatos)

    sheets["3 Demografia"] = _pct_solicitacoes(_agg_historico_e_mensal(fatos, ["raca"]))

    ind = (
        fatos[fatos["perfil_indigena"].isin(["INDIGENA_ALDEADO", "INDIGENA_NAO_ALDEADO"])].copy()
        if "perfil_indigena" in fatos.columns
        else fatos.iloc[0:0].copy()
    )
    sheets["4 Indigenas"] = _agg_historico_e_mensal(
        ind,
        [
            "perfil_indigena",
            "paciente_dsei_nome",
            "paciente_polo_nome",
            "paciente_aldeia_nome",
            "paciente_etnia_nome",
        ],
    )

    sheets["5 Operacional"] = _agg_historico_e_mensal(
        fatos, ["municipio_nome", "especialidade_nome"]
    )

    # Desfechos: só concluídas
    concl = (
        fatos[fatos["foi_concluida"].fillna(False)].copy()
        if "foi_concluida" in fatos.columns
        else (
            fatos[fatos["tipo_desfecho"].notna()].copy()
            if "tipo_desfecho" in fatos.columns
            else fatos.iloc[0:0].copy()
        )
    )
    desfecho_parts: list[pd.DataFrame] = []
    for label, keys in [
        ("por_desfecho", ["tipo_desfecho"]),
        ("desfecho_x_tipo_consulta", ["tipo_consulta", "tipo_desfecho"]),
        ("desfecho_x_risco", ["classificacao_risco", "tipo_desfecho"]),
        ("desfecho_x_especialidade", ["especialidade_nome", "tipo_desfecho"]),
    ]:
        part = _pct_solicitacoes(_agg_historico_e_mensal(concl, keys)) if label == "por_desfecho" else _agg_historico_e_mensal(concl, keys)
        if not part.empty:
            part = part.copy()
            part.insert(1, "visao", label)
            desfecho_parts.append(part)
    sheets["6 Desfechos"] = (
        pd.concat(desfecho_parts, ignore_index=True, sort=False)
        if desfecho_parts
        else pd.DataFrame({"aviso": ["Sem solicitações concluídas no período."]})
    )

    # Atrito
    cancel = fatos[fatos["foi_cancelada"].fillna(False)].copy() if "foi_cancelada" in fatos.columns else fatos.iloc[0:0]
    pend = fatos[fatos["teve_pendencia"].fillna(False)].copy() if "teve_pendencia" in fatos.columns else fatos.iloc[0:0]
    atrito_parts = []
    for label, subset, keys in [
        ("canceladas_por_especialidade", cancel, ["especialidade_nome"]),
        ("canceladas_por_municipio", cancel, ["municipio_nome"]),
        ("canceladas_por_risco", cancel, ["classificacao_risco"]),
        ("pendencias_por_especialidade", pend, ["especialidade_nome"]),
        ("pendencias_por_municipio", pend, ["municipio_nome"]),
        ("pendencias_por_status", fatos, ["status"] if "teve_pendencia" not in fatos.columns else ["status"]),
    ]:
        if label.startswith("pendencias_por_status"):
            subset = pend
            keys = ["status"]
        part = _agg_historico_e_mensal(subset, keys)
        if not part.empty:
            part = part.copy()
            part.insert(1, "visao", label)
            atrito_parts.append(part)
    # resumo flags por período
    flag_rows = []
    for periodo, df in [("HISTORICO", fatos)] + (
        [(m, fatos[fatos["ano_mes"] == m]) for m in meses] if meses else []
    ):
        flag_rows.append(
            {
                "periodo": periodo,
                "visao": "resumo_flags",
                "n_solicitacoes": int(len(df)),
                "n_canceladas": int(df["foi_cancelada"].sum()) if "foi_cancelada" in df.columns else 0,
                "taxa_cancelamento_pct": _rate(df["foi_cancelada"]) if "foi_cancelada" in df.columns else None,
                "n_com_pendencia": int(df["teve_pendencia"].sum()) if "teve_pendencia" in df.columns else 0,
                "taxa_pendencia_pct": _rate(df["teve_pendencia"]) if "teve_pendencia" in df.columns else None,
            }
        )
    atrito_parts.insert(0, pd.DataFrame(flag_rows))
    sheets["7 Atrito"] = pd.concat(atrito_parts, ignore_index=True, sort=False) if atrito_parts else pd.DataFrame()

    sheets["8 Risco"] = _pct_solicitacoes(
        _agg_historico_e_mensal(fatos, ["classificacao_risco"])
    )
    risco_x_status = _agg_historico_e_mensal(fatos, ["classificacao_risco", "status"])
    if not risco_x_status.empty:
        risco_x_status = risco_x_status.copy()
        risco_x_status.insert(1, "visao", "risco_x_status")
        risco_base = sheets["8 Risco"].copy()
        risco_base.insert(1, "visao", "por_risco")
        sheets["8 Risco"] = pd.concat([risco_base, risco_x_status], ignore_index=True, sort=False)

    base = fatos.copy()
    if "id" in base.columns:
        base = base.rename(columns={"id": "id_solicitacao"})
    base_cols = [
        c
        for c in [
            "id_solicitacao",
            "ano_mes",
            "status",
            "tipo_consulta",
            "classificacao_risco",
            "especialidade_nome",
            "unidade_origem_nome",
            "unidade_tipo",
            "municipio_nome",
            "municipio_estado",
            "sexo_biologico",
            "raca",
            "perfil_indigena",
            "paciente_faixa_etaria",
            "paciente_dsei_nome",
            "paciente_polo_nome",
            "paciente_aldeia_nome",
            "paciente_etnia_nome",
            "foi_regulada",
            "foi_concluida",
            "foi_cancelada",
            "teve_pendencia",
            "regulado_apos_prazo",
            "tipo_desfecho",
            "dias_ate_regulacao",
            "data_conclusao",
            "criado_em",
        ]
        if c in base.columns
    ]
    sheets["9 Base"] = base[base_cols] if base_cols else base

    return sheets


TIPO_ATENDIMENTO_LABEL = {
    "TELECONSULTA": "Teleinterconsulta",
    "TELECONSULTORIA_ASSINCRONA": "Teleconsultoria assíncrona",
    "TELECONSULTORIA_SINCRONA": "Teleconsultoria síncrona",
}

RACA_LABEL = {
    "BRANCA": "Branca",
    "PRETA": "Preta",
    "PARDA": "Parda",
    "AMARELA": "Amarela",
    "INDIGENA": "Indígena aldeado",
    "INDIGENA_NAO_ALDEADO": "Indígena não aldeado",
    "NAO_INFORMADO": "Não informado",
}

RISCO_LABEL = {
    "ELETIVO": "Eletivo",
    "NAO_URGENTE": "Não urgente",
    "URGENTE": "Urgente",
    "EMERGENCIA": "Emergência",
}

PERFIL_INDIGENA_LABEL = {
    "INDIGENA_ALDEADO": "Indígena aldeado",
    "INDIGENA_NAO_ALDEADO": "Indígena não aldeado",
    "NAO_INDIGENA": "Não indígena",
}

TERRITORIO_SEM_DSEI = "(sem DSEI)"
TERRITORIO_SEM_POLO = "(sem polo)"
TERRITORIO_SEM_ALDEIA = "(sem aldeia)"
TERRITORIO_SEM_ETNIA = "(sem etnia)"


def _label_map(value: Any, mapping: dict[str, str]) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    key = str(value).strip().upper()
    if key in {"", "NAN", "NONE"}:
        return pd.NA
    return mapping.get(key, str(value).replace("_", " ").capitalize())


def _mes(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.strftime("%Y-%m")


def _periodos_frames(df: pd.DataFrame, mes_col: str) -> list[tuple[str, pd.DataFrame]]:
    frames = [("HISTORICO", df)]
    if mes_col in df.columns:
        meses = sorted(
            m
            for m in df[mes_col].dropna().astype(str).unique()
            if m not in {"", "NaT", "nan", "None"}
        )
        for m in meses:
            frames.append((m, df[df[mes_col].astype(str) == m]))
    return frames


def _add_filtro_periodo(df: pd.DataFrame) -> pd.DataFrame:
    """Mantém apenas ``periodo`` (HISTORICO ou AAAA-MM). Remove ano/mes derivados, se existirem."""
    if df is None or df.empty:
        return df
    return df.drop(columns=["ano", "mes"], errors="ignore")


def _cat_territorio(series: pd.Series | None, vazio: str, *, index=None) -> pd.Series:
    if series is None:
        if index is None:
            return pd.Series(dtype="string")
        return pd.Series(vazio, index=index, dtype="string")
    s = series.astype("string").str.strip()
    return s.mask(s.isin(["", "<NA>", "nan", "None"]) | s.isna(), vazio)


def _territorio_pacientes(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Cadastro de pessoas (sem nome/CPF/CNS), com DSEI, polo e aldeia."""
    pac = tables.get("pacientes", pd.DataFrame())
    if pac.empty:
        return pd.DataFrame()
    keep = [
        c
        for c in ["id", "raca", "etnia_id", "dsei_id", "polo_id", "aldeia_nome", "criado_em"]
        if c in pac.columns
    ]
    out = pac[keep].copy()
    uni = tables.get("unidades", pd.DataFrame())
    polos = tables.get("polos", pd.DataFrame())
    etnias = tables.get("etnias", pd.DataFrame())
    if not etnias.empty and "etnia_id" in out.columns:
        etn = etnias.rename(columns={"id": "etnia_id", "nome": "etnia"})
        cols = [c for c in ["etnia_id", "etnia"] if c in etn.columns]
        out = out.merge(etn[cols], on="etnia_id", how="left")
    else:
        out["etnia"] = pd.NA
    if not polos.empty and "polo_id" in out.columns:
        pol = polos.rename(
            columns={"id": "polo_id", "nome": "polo", "unidade_saude_id": "polo_unidade_id"}
        )
        cols = [c for c in ["polo_id", "polo", "polo_unidade_id"] if c in pol.columns]
        out = out.merge(pol[cols], on="polo_id", how="left")
    else:
        out["polo"] = pd.NA
        out["polo_unidade_id"] = pd.NA
    if not uni.empty:
        dsei_src = uni.rename(columns={"id": "dsei_id", "nome": "dsei"})
        if "dsei_id" in out.columns:
            cols = [c for c in ["dsei_id", "dsei"] if c in dsei_src.columns]
            out = out.merge(dsei_src[cols], on="dsei_id", how="left")
        else:
            out["dsei"] = pd.NA
        if "polo_unidade_id" in out.columns:
            via_polo = uni.rename(columns={"id": "polo_unidade_id", "nome": "dsei_via_polo"})
            cols = [c for c in ["polo_unidade_id", "dsei_via_polo"] if c in via_polo.columns]
            out = out.merge(via_polo[cols], on="polo_unidade_id", how="left")
            if "dsei" in out.columns:
                out["dsei"] = out["dsei"].where(out["dsei"].notna(), out.get("dsei_via_polo"))
    else:
        out["dsei"] = pd.NA
    out["dsei"] = _cat_territorio(out.get("dsei"), TERRITORIO_SEM_DSEI)
    out["polo"] = _cat_territorio(out.get("polo"), TERRITORIO_SEM_POLO)
    out["aldeia"] = _cat_territorio(out.get("aldeia_nome"), TERRITORIO_SEM_ALDEIA)
    out["etnia"] = _cat_territorio(out.get("etnia"), TERRITORIO_SEM_ETNIA)
    out["mes_cadastro"] = _mes(out["criado_em"]) if "criado_em" in out.columns else pd.NA
    return out.drop(
        columns=[
            c
            for c in [
                "etnia_id",
                "dsei_id",
                "polo_id",
                "aldeia_nome",
                "polo_unidade_id",
                "dsei_via_polo",
            ]
            if c in out.columns
        ],
        errors="ignore",
    )


TEMPO_INDICADORES = [
    (
        "1. Solicitação → Regulação",
        "dias_solicitacao_regulacao",
        "Da data da solicitação até a regulação.",
    ),
    (
        "2. Regulação → Agendamento",
        "dias_regulacao_agendamento",
        "Da regulação até o agendamento. No atalho Em análise → Agendado vale 0,0 dia.",
    ),
    (
        "3. Solicitação → Agendamento",
        "dias_solicitacao_agendamento",
        "Da data da solicitação até o agendamento.",
    ),
    (
        "4. Agendamento → Conclusão",
        "dias_agendamento_realizacao",
        "Do agendamento até a conclusão do atendimento.",
    ),
    (
        "5. Solicitação → Conclusão",
        "dias_solicitacao_realizacao",
        "Da data da solicitação até a conclusão do atendimento.",
    ),
]


def _p90(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return None
    return round(float(s.quantile(0.90)), 1)


def _tempo_stats(s: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return {"N": 0, "media_dias": None, "mediana_dias": None, "p90_dias": None}
    return {
        "N": int(len(s)),
        "media_dias": round(float(s.mean()), 1),
        "mediana_dias": round(float(s.median()), 1),
        "p90_dias": _p90(s),
    }


def _dicionario_v2(meta: dict[str, Any]) -> pd.DataFrame:
    rows = [
        ("aba", "campo", "significado"),
        (
            "todas",
            "nomes de estado",
            "Nas abas de gestão usamos os nomes da interface: Solicitado, Em análise, "
            "Pendente Unidade, Pendente Central, Regulado, Agendado, Concluído, Cancelado. "
            "Os cálculos usam os valores de backend (AGUARDANDO_REGULACAO, EM_REGULACAO, etc.).",
        ),
        (
            "Geral",
            "granularidade",
            "Uma linha por solicitação concluída. Use AutoFiltro nas colunas mes_* e estado. "
            "Sem identificadores técnicos (UUID) no arquivo gerencial.",
        ),
        (
            "Geral",
            "tipo_atendimento",
            "Teleinterconsulta (antes TELECONSULTA), Teleconsultoria assíncrona e Teleconsultoria síncrona.",
        ),
        (
            "Geral",
            "dias_em_aberto",
            "Dias desde a solicitação até a geração desta planilha, só para o que ainda não foi "
            "concluído nem cancelado. Vazio quando já encerrou. Não há coluna 'em backlog'.",
        ),
        (
            "Geral",
            "data_solicitacao",
            "criado_em da solicitação. Não imputada.",
        ),
        (
            "Geral",
            "data_regulacao",
            "Timestamp do evento de regulação reconstruído no histórico: 1ª transição para "
            "APROVADA (Regulado). Se não houver APROVADA e existir atalho válido "
            "EM_REGULACAO→AGENDADA com regulador identificável, usa o timestamp desse AGENDADA. "
            "Não usa solicitacoes.data_regulacao como fonte principal.",
        ),
        (
            "Unidades",
            "abas 07a–07d",
            "Quatro abas (não uma matriz única): 07a Utilizacao, 07b Interacao, 07c Evolucao, "
            "07d Especialidade. Cada aba traz só as colunas daquela visão, com identificação "
            "(unidade/município/CNES) ao lado das métricas — sem rolagem horizontal por colunas vazias.",
        ),
        (
            "Unidades",
            "rastreio",
            "O nome em 'unidade' é o mesmo da aba Geral. Filtre Geral por unidade (e CNES, se houver) "
            "para ver as solicitações. Sem nomes de adesão ou 'unidade problemática'.",
        ),
        (
            "Unidades",
            "07a Utilizacao",
            "Uma linha por unidade. em_aberto = não concluída e não cancelada. "
            "concluidas = Concluído. canceladas entram no total e não entram em aberto nem em concluídas. "
            "30/60/90 dias = solicitações CRIADAS nesse intervalo até a geração desta planilha. "
            "dias_desde_ultima_solicitacao e n_meses_com_solicitacao são fatos; "
            "queda ou ausência isolada não é classificada como problema.",
        ),
        (
            "Unidades",
            "07c Evolucao",
            "Mês da SOLICITAÇÃO. Depois da primeira solicitação da unidade, meses sem movimento aparecem com quantidade 0 "
            "(para ver interrupção). variacao_vs_mes_anterior vazia no primeiro mês da unidade.",
        ),
        (
            "Unidades",
            "07d Especialidade",
            "Volume histórico e mensal da especialidade solicitada. pct_da_unidade no recorte (HISTORICO ou o mês).",
        ),
        (
            "Unidades",
            "07b Interacao (pendência)",
            "Só PENDENTE_UNIDADE no histórico (quando a unidade precisa complementar). "
            "Não conta Pendente Central. ciclo = cada entrada nesse estado. "
            "Tempo de resposta = da entrada até a saída (em geral para Pendente Central). "
            "Ciclos ainda abertos entram em n_ciclos e n_com_pendencia, mas não no tempo médio/mediano.",
        ),
        (
            "Geral",
            "data_agendamento / data_realizacao",
            "1º AGENDADA no histórico; 1º REALIZADA (preenchimento com data_conclusao do desfecho se o evento não tiver data).",
        ),
        (
            "Geral",
            "regulador_responsavel_regulacao",
            "Usuário do evento de regulação (produção da Regulação).",
        ),
        (
            "Geral",
            "regulador_responsavel_analise",
            "Nome associado a solicitacoes.regulador_id (quem entrou em análise), quando houver.",
        ),
        (
            "Geral",
            "teleconsultor_responsavel / especialidade_atendimento",
            "Usuário do evento REALIZADA. Especialidade conforme hierarquia em origem_especialidade_atendimento. "
            "Conclusões operacionais pela Assessoria/Regulação podem não refletir o teleconsultor assistencial.",
        ),
        (
            "Tempos",
            "periodo / especialidade",
            "HISTORICO = todas as solicitações. AAAA-MM = mês da SOLICITAÇÃO. "
            "Para um mês ou intervalo, filtre periodo no AutoFiltro. "
            "especialidade=(todas) é a visão consolidada.",
        ),
        (
            "Estoque",
            "escopo",
            "Estado ATUAL das solicitações por especialidade solicitada. "
            "Total em aberto exclui Concluído e Cancelado. Total histórico inclui todas.",
        ),
        (
            "Envelhecimento",
            "backlog",
            "Tempo em aberto das solicitações ainda não concluídas/canceladas, por especialidade. "
            "Faixas >7, >15 e >30 dias; idade a partir da data da solicitação até a geração desta planilha.",
        ),
        (
            "Regulacao",
            "leitura",
            "Seções: 1 total do período, 2 por regulador, 3 por regulador e especialidade. "
            "quantidade = solicitações com evento de regulação. Sem lista nominativa por solicitação "
            "(use a aba Geral filtrando regulador / mes_regulacao).",
        ),
        (
            "Teleconsultores",
            "leitura",
            "Produção assistencial: quantidade = atendimentos CONCLUÍDOS (REALIZADA) por teleconsultor. "
            "periodo=HISTORICO (geral) ou AAAA-MM (mês da conclusão). "
            "Conclusões de Assessoria/Regulação não entram.",
        ),
        (
            "Troca especialidade",
            "taxa principal",
            "Conta apenas registros com especialidade observada no profissional (origem PROFISSIONAL_ATENDIMENTO). "
            "Inferidos da especialidade solicitada não entram na taxa.",
        ),
        (
            "Geral",
            "origem_especialidade_atendimento",
            "PROFISSIONAL_ATENDIMENTO | INFERIDA_ESPECIALIDADE_SOLICITADA | NAO_IDENTIFICADA.",
        ),
        (
            "Visão Gerencial",
            "papel",
            "Capa executiva (aba 00): KPIs históricos, evolução mensal em tabela e até 10 sinais priorizados. "
            "Detalhe rastreável na aba 00 Sinais; casos na aba 01 Geral.",
        ),
        (
            "00 Sinais",
            "papel",
            "Detalhe rastreável dos sinais: cobertura, atenção e limitações. "
            "Use AutoFiltro em Seção/Categoria/Objeto. "
            "Investigar casos na aba 01 Geral via 'Como filtrar na aba Geral'.",
        ),
        (
            "Visão Gerencial",
            "regras aplicadas nesta geração",
            "Máximos da geração; padrões estruturais; ciclos de pendência; contagens de qualidade. "
            "Sem limiares de 'elevado' ou 'gargalo'. Lista completa em 00 Sinais.",
        ),
        (
            "Geral",
            "categoria_teleconsultor",
            "Tipo do profissional que registrou a REALIZADA: Médico / Cirurgião Dentista / Enfermeiro Teleconsultor "
            "ou '(não teleconsultor)' quando a conclusão foi operacional (Assessoria/Regulação).",
        ),
        (
            "Demografia",
            "raca_cor",
            "Raça/cor das solicitações (não pessoas únicas), com nomes amigáveis. "
            "Indígena aldeado = cadastro INDIGENA; Indígena não aldeado = INDIGENA_NAO_ALDEADO.",
        ),
        (
            "Indigenas",
            "cadastro vs demandas",
            "Visões 1–3: pessoas cadastradas na plataforma como indígena aldeado, por DSEI, polo e aldeia "
            "(sem nome/CPF). Mês = data do cadastro. Visão 4: solicitações desses usuários, mês da solicitação.",
        ),
        (
            "Desfechos",
            "escopo",
            "Solicitações concluídas. mediana_dias_ate_agendamento e mediana_dias_ate_conclusao "
            "referem-se ao tempo desde a solicitação até agendamento e conclusão, respectivamente.",
        ),
        (
            "Qualidade",
            "escopo",
            "Verificações executadas internamente na geração. Limitações que afetam indicadores "
            "aparecem agregadas em 00 Sinais (sem lista por solicitação).",
        ),
        (
            "privacidade",
            "pacientes",
            "Sem CPF, nome de paciente ou texto clínico. Nomes exibidos são de profissionais da equipe.",
        ),
        (
            "geracao",
            "snapshot",
            f"gerado_em={meta.get('gerado_em')} | n={meta.get('n')} | "
            f"n_reguladas={meta.get('n_reguladas')} | n_realizadas={meta.get('n_realizadas')}",
        ),
    ]
    return pd.DataFrame(rows[1:], columns=list(rows[0]))


def _sheet_tempos(enr: pd.DataFrame) -> pd.DataFrame:
    work = enr.copy()
    work["mes_solicitacao"] = work["ano_mes"] if "ano_mes" in work.columns else _mes(work["data_solicitacao"])
    rows = []
    for periodo, df_p in _periodos_frames(work, "mes_solicitacao"):
        recortes = [("(todas)", df_p)]
        if "especialidade_solicitada" in df_p.columns:
            for esp, sub in df_p.groupby("especialidade_solicitada", dropna=False):
                recortes.append(("(sem especialidade)" if pd.isna(esp) else str(esp), sub))
        for especialidade, df in recortes:
            for nome, col, meaning in TEMPO_INDICADORES:
                st = _tempo_stats(df[col] if col in df.columns else pd.Series(dtype=float))
                rows.append(
                    {
                        "periodo": periodo,
                        "especialidade": especialidade,
                        "indicador": nome,
                        "o_que_mede": meaning,
                        "quantidade_com_o_dado": st["N"],
                        "media_dias": st["media_dias"],
                        "mediana_dias": st["mediana_dias"],
                        "p90_dias": st["p90_dias"],
                    }
                )
    return _add_filtro_periodo(pd.DataFrame(rows))


def _sheet_estoque(enr: pd.DataFrame) -> pd.DataFrame:
    from teleconsultations.gestao_marcos import BACKLOG_BACKEND, STATUS_BACKEND_ORDER, STATUS_FRONTEND

    if enr.empty:
        return pd.DataFrame()
    open_backends = [s for s in STATUS_BACKEND_ORDER if s in BACKLOG_BACKEND]
    terminal = {"REALIZADA", "CANCELADA"}
    present_open = [s for s in open_backends if (enr["status_backend"] == s).any()]
    extras_open = sorted(
        set(enr.loc[enr["status_backend"].isin(BACKLOG_BACKEND), "status_backend"].dropna().astype(str))
        - set(open_backends)
    )
    cols_open = present_open + extras_open
    g = (
        enr.groupby(["especialidade_solicitada", "status_backend"], dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    rows: list[dict[str, Any]] = []
    for esp, _ in enr.groupby("especialidade_solicitada", dropna=False):
        label = "(sem especialidade)" if pd.isna(esp) else str(esp)
        sub = enr[enr["especialidade_solicitada"].eq(esp) if pd.notna(esp) else enr["especialidade_solicitada"].isna()]
        row: dict[str, Any] = {"Especialidade": label}
        total_aberto = 0
        for bk in cols_open:
            fe = STATUS_FRONTEND.get(bk, bk)
            n = int((sub["status_backend"] == bk).sum())
            row[fe] = n
            total_aberto += n
        row["Total em aberto"] = total_aberto
        row["Concluído"] = int((sub["status_backend"] == "REALIZADA").sum())
        row["Cancelado"] = int((sub["status_backend"] == "CANCELADA").sum())
        row["Total histórico"] = int(len(sub))
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values("Total em aberto", ascending=False)
    tot: dict[str, Any] = {"Especialidade": "TOTAL"}
    for c in out.columns:
        if c != "Especialidade":
            tot[c] = int(pd.to_numeric(out[c], errors="coerce").fillna(0).sum())
    return pd.concat([out, pd.DataFrame([tot])], ignore_index=True)


def _sheet_aging(enr: pd.DataFrame) -> pd.DataFrame:
    b = enr[enr["em_backlog"].fillna(False)].copy()
    if b.empty:
        return pd.DataFrame({"aviso": ["Sem solicitações em backlog."]})
    rows = []
    for esp, sub in b.groupby("especialidade_solicitada", dropna=False):
        idade = pd.to_numeric(sub["idade_backlog_dias"], errors="coerce")
        rows.append(
            {
                "Especialidade": "(sem especialidade)" if pd.isna(esp) else str(esp),
                "Solicitacoes em aberto": int(len(sub)),
                "> 7 dias": int((idade > 7).sum()),
                "> 15 dias": int((idade > 15).sum()),
                "> 30 dias": int((idade > 30).sum()),
                "idade media (dias)": round(float(idade.mean()), 1) if idade.notna().any() else None,
                "idade mediana (dias)": round(float(idade.median()), 1) if idade.notna().any() else None,
                "Solicitacao mais antiga": (
                    pd.to_datetime(sub["data_solicitacao"], utc=True, errors="coerce").min()
                ),
            }
        )
    out = pd.DataFrame(rows).sort_values("Solicitacoes em aberto", ascending=False)
    return out


def _sheet_indicadores_especialidade(enr: pd.DataFrame, estoque: pd.DataFrame, aging: pd.DataFrame) -> pd.DataFrame:
    """Cruzamento objetivo: estoque atual + aging + tempos. Sem semáforo."""
    from teleconsultations.gestao_marcos import STATUS_FRONTEND

    rows = []
    for esp, sub in enr.groupby("especialidade_solicitada", dropna=False):
        label = "(sem especialidade)" if pd.isna(esp) else str(esp)
        row: dict[str, Any] = {"Especialidade": label, "n": int(len(sub))}
        for bk, fe in STATUS_FRONTEND.items():
            row[f"estoque_{fe}"] = int((sub["status_backend"] == bk).sum())
        row["n_backlog"] = int(sub["em_backlog"].fillna(False).sum())
        idade = pd.to_numeric(sub.loc[sub["em_backlog"].fillna(False), "idade_backlog_dias"], errors="coerce")
        row["aging_mediana_dias"] = round(float(idade.median()), 1) if idade.notna().any() else None
        row["aging_n_gt_30"] = int((idade > 30).sum()) if len(idade) else 0
        for nome, col, _ in TEMPO_INDICADORES:
            st = _tempo_stats(sub[col] if col in sub.columns else pd.Series(dtype=float))
            row[f"{nome} N"] = st["N"]
            row[f"{nome} mediana"] = st["mediana_dias"]
            row[f"{nome} P90"] = st["p90_dias"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("n_backlog", ascending=False)


def _fmt_cobertura(n: int, total: int) -> str:
    if total <= 0:
        return "0/0 (—)"
    pct = round(100.0 * n / total, 1)
    return f"{n}/{total} ({pct}%)"


def _cobertura_dataframe(meta: dict[str, Any]) -> pd.DataFrame:
    cov = meta.get("cobertura") or {}
    labels = {
        "regulador_identificado": "Regulador identificado (solicitações reguladas)",
        "teleconsultor_identificado": "Teleconsultor identificado (atendimentos concluídos)",
        "especialidade_observada": "Especialidade efetiva observada (profissional do atendimento)",
        "especialidade_inferida": "Especialidade efetiva inferida (fallback da solicitada)",
        "especialidade_nao_identificada": "Especialidade efetiva não identificada",
        "troca_especialidade_avaliavel": "Solicitações avaliáveis para troca de especialidade",
    }
    rows = []
    for key, label in labels.items():
        item = cov.get(key) or {}
        n = int(item.get("n") or 0)
        total = int(item.get("total") or 0)
        rows.append(
            {
                "indicador": label,
                "n": n,
                "total": total,
                "cobertura": _fmt_cobertura(n, total),
            }
        )
    troca = cov.get("troca_especialidade_observada") or {}
    n_troca = int(troca.get("n") or 0)
    n_aval = int((cov.get("troca_especialidade_avaliavel") or {}).get("n") or 0)
    if n_aval:
        rows.append(
            {
                "indicador": "Taxa de troca de especialidade (somente observada)",
                "n": n_troca,
                "total": n_aval,
                "cobertura": _fmt_cobertura(n_troca, n_aval),
            }
        )
    return pd.DataFrame(rows)


def _sheet_troca_especialidade(enr: pd.DataFrame, meta: dict[str, Any]) -> pd.DataFrame:
    real = enr[enr["foi_realizada_evento"].fillna(False)].copy()
    if real.empty:
        return pd.DataFrame({"aviso": ["Nenhum atendimento concluído para análise de troca."]})
    cov = meta.get("cobertura") or {}
    n_aval = int((cov.get("troca_especialidade_avaliavel") or {}).get("n") or 0)
    n_real = int(len(real))
    n_troca = int((cov.get("troca_especialidade_observada") or {}).get("n") or 0)
    parts: list[pd.DataFrame] = []
    parts.append(
        pd.DataFrame(
            [
                {
                    "secao": "1. Resumo",
                    "periodo": "HISTORICO",
                    "especialidade_solicitada": "(todas)",
                    "especialidade_atendimento": "(todas)",
                    "quantidade": n_troca,
                    "pct_do_avaliavel": round(100.0 * n_troca / n_aval, 1) if n_aval else None,
                    "nota": (
                        f"Avaliáveis: {_fmt_cobertura(n_aval, n_real)}. "
                        "Matriz abaixo: só pares com troca. Filtre periodo (HISTORICO ou AAAA-MM = mês da conclusão)."
                    ),
                }
            ]
        )
    )
    aval = real[real["avaliavel_troca_especialidade"].fillna(False)].copy()
    if not aval.empty:
        aval["mes_conclusao"] = _mes(aval["data_realizacao"])
        for periodo, sub_aval in _periodos_frames(aval, "mes_conclusao"):
            if sub_aval.empty:
                continue
            n_m = int(len(sub_aval))
            trocas = sub_aval[sub_aval["troca_especialidade_observada"].fillna(False)].copy()
            n_t = int(len(trocas))
            parts.append(
                pd.DataFrame(
                    [
                        {
                            "secao": "2. Taxa de troca no período",
                            "periodo": periodo,
                            "especialidade_solicitada": "(todas)",
                            "especialidade_atendimento": "(todas)",
                            "quantidade": n_t,
                            "pct_do_avaliavel": round(100.0 * n_t / n_m, 1) if n_m else None,
                            "nota": f"Avaliáveis no período: {n_m}",
                        }
                    ]
                )
            )
            if trocas.empty:
                continue
            mat = (
                trocas.groupby(["especialidade_solicitada", "especialidade_atendimento"], dropna=False)
                .size()
                .reset_index(name="quantidade")
            )
            mat["pct_do_avaliavel"] = (mat["quantidade"] / n_m * 100).round(1) if n_m else 0.0
            mat["secao"] = "3. Pares com troca (solicitada → atendimento)"
            mat["periodo"] = periodo
            mat["nota"] = pd.NA
            mat = mat.sort_values("quantidade", ascending=False)
            parts.append(mat)
    cols = [
        "secao",
        "periodo",
        "especialidade_solicitada",
        "especialidade_atendimento",
        "quantidade",
        "pct_do_avaliavel",
        "nota",
    ]
    out = pd.concat(parts, ignore_index=True, sort=False)
    return _add_filtro_periodo(out[[c for c in cols if c in out.columns]])


def _kpi_evolucao_mensal(enr: pd.DataFrame, tables: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    work = enr.copy()
    if "ano_mes" in work.columns:
        work["mes_solicitacao"] = work["ano_mes"].astype("string")
    else:
        work["mes_solicitacao"] = _mes(work["data_solicitacao"])
    work["mes_conclusao"] = _mes(work["data_realizacao"]) if "data_realizacao" in work.columns else pd.NA
    meses = sorted(
        m
        for m in work["mes_solicitacao"].dropna().astype(str).unique()
        if m not in {"", "NaT", "nan", "None", "<NA>"}
    )
    ciclos = _ciclos_pendencia_unidade((tables or {}).get("historico", pd.DataFrame()))
    sol_com_pend = set(ciclos["id_solicitacao"].astype(str)) if not ciclos.empty else set()
    rows = []
    meses_conc = sorted(
        m
        for m in work["mes_conclusao"].dropna().astype(str).unique()
        if m not in {"", "NaT", "nan", "None", "<NA>"}
    )
    meses_all = sorted(set(meses) | set(meses_conc))
    for mes in meses_all:
        sub = work[work["mes_solicitacao"].astype(str) == mes]
        n_rec = int(len(sub))
        n_conc = int(work["mes_conclusao"].astype(str).eq(mes).sum())
        n_aberto = int(sub["em_backlog"].fillna(False).sum()) if "em_backlog" in sub.columns else 0
        n_canc = int(sub["foi_cancelada"].fillna(False).sum()) if "foi_cancelada" in sub.columns else int(
            (sub["status_backend"] == "CANCELADA").sum()
        )
        n_pend = int(sub["id_solicitacao"].astype(str).isin(sol_com_pend).sum())
        med_sr = _tempo_stats(sub["dias_solicitacao_regulacao"]) if "dias_solicitacao_regulacao" in sub.columns and n_rec else {}
        med_ra = _tempo_stats(sub["dias_regulacao_agendamento"]) if "dias_regulacao_agendamento" in sub.columns and n_rec else {}
        med_sc = _tempo_stats(sub["dias_solicitacao_realizacao"]) if "dias_solicitacao_realizacao" in sub.columns and n_rec else {}
        real_mes = work[work["mes_conclusao"].astype(str) == mes]
        n_aval_troca = int(real_mes["avaliavel_troca_especialidade"].fillna(False).sum()) if not real_mes.empty else 0
        n_troca = int(real_mes["troca_especialidade_observada"].fillna(False).sum()) if not real_mes.empty else 0
        rows.append(
            {
                "mes": mes,
                "solicitacoes_recebidas": n_rec,
                "solicitacoes_concluidas": n_conc,
                "solicitacoes_em_aberto": n_aberto,
                "mediana_solicitacao_regulacao_dias": med_sr.get("mediana_dias"),
                "mediana_regulacao_agendamento_dias": med_ra.get("mediana_dias"),
                "mediana_solicitacao_conclusao_dias": med_sc.get("mediana_dias"),
                "pct_com_pendencia_unidade": round(100.0 * n_pend / n_rec, 1) if n_rec else None,
                "pct_cancelamento": round(100.0 * n_canc / n_rec, 1) if n_rec else None,
                "pct_troca_especialidade_observada": round(100.0 * n_troca / n_aval_troca, 1) if n_aval_troca else None,
                "n_avaliaveis_troca": n_aval_troca,
            }
        )
    return pd.DataFrame(rows)


def _sheet_regulacao(enr: pd.DataFrame) -> pd.DataFrame:
    """Produção de regulação agregada (sem lista nominativa por solicitação)."""
    reg = enr[enr["foi_regulada_evento"].fillna(False)].copy()
    if reg.empty:
        return pd.DataFrame({"aviso": ["Nenhuma solicitação regulada pelo critério de evento."]})
    reg["mes_evento"] = _mes(reg["data_regulacao_evento"])
    parts: list[pd.DataFrame] = []
    for periodo, sub in _periodos_frames(reg, "mes_evento"):
        parts.append(
            pd.DataFrame(
                [
                    {
                        "secao": "1. Total regulado no período",
                        "periodo": periodo,
                        "regulador": "(todos)",
                        "especialidade": "(todas)",
                        "quantidade": int(len(sub)),
                    }
                ]
            )
        )
        tot = (
            sub.groupby(["regulador_responsavel_regulacao"], dropna=False)
            .size()
            .reset_index(name="quantidade")
            .rename(columns={"regulador_responsavel_regulacao": "regulador"})
        )
        tot["especialidade"] = "(todas)"
        tot["secao"] = "2. Por regulador"
        tot["periodo"] = periodo
        por = (
            sub.groupby(
                ["regulador_responsavel_regulacao", "especialidade_solicitada"],
                dropna=False,
            )
            .size()
            .reset_index(name="quantidade")
            .rename(
                columns={
                    "regulador_responsavel_regulacao": "regulador",
                    "especialidade_solicitada": "especialidade",
                }
            )
        )
        por["secao"] = "3. Por regulador e especialidade"
        por["periodo"] = periodo
        parts.extend([tot, por])
    out = pd.concat(parts, ignore_index=True, sort=False)
    out["quantidade"] = out["quantidade"].fillna(0).astype(int)
    cols = ["secao", "periodo", "regulador", "especialidade", "quantidade"]
    return _add_filtro_periodo(
        out[cols].sort_values(["periodo", "secao", "quantidade"], ascending=[True, True, False])
    )


def _sheet_teleconsultores(
    enr: pd.DataFrame,
    meta: dict[str, Any] | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Produção de atendimentos concluídos por teleconsultor (histórico + mensal)."""
    _ = meta, tables
    done = enr[enr["foi_realizada_evento"].fillna(False)].copy()
    if done.empty:
        return pd.DataFrame({"aviso": ["Nenhum atendimento concluído no snapshot."]})

    is_tel = done["teleconsultor_perfis"].astype(str).str.contains("Teleconsultor", case=False, na=False)
    assist = done[is_tel].copy()
    if assist.empty:
        return pd.DataFrame(
            {
                "aviso": [
                    "Há conclusões REALIZADA, mas nenhuma com perfil Teleconsultor "
                    "(ex.: conclusões operacionais de Assessoria/Regulação)."
                ]
            }
        )

    if "teleconsultor_tipo" not in assist.columns:
        from teleconsultations.gestao_marcos import _tipo_teleconsultor_de_perfis

        assist["teleconsultor_tipo"] = assist["teleconsultor_perfis"].map(_tipo_teleconsultor_de_perfis)
    assist["mes_evento"] = _mes(assist["data_realizacao"])

    parts: list[pd.DataFrame] = []
    for periodo, sub in _periodos_frames(assist, "mes_evento"):
        if sub.empty:
            continue
        tot = (
            sub.groupby(["teleconsultor_responsavel", "teleconsultor_tipo"], dropna=False)
            .size()
            .reset_index(name="quantidade")
            .rename(
                columns={
                    "teleconsultor_responsavel": "teleconsultor",
                    "teleconsultor_tipo": "categoria_profissional",
                }
            )
        )
        tot["periodo"] = periodo
        parts.append(tot)

    out = pd.concat(parts, ignore_index=True, sort=False)
    out["quantidade"] = pd.to_numeric(out["quantidade"], errors="coerce").fillna(0).astype(int)
    out = out[["periodo", "teleconsultor", "categoria_profissional", "quantidade"]]
    return _add_filtro_periodo(
        out.sort_values(["periodo", "quantidade", "teleconsultor"], ascending=[True, False, True])
    )


def _sheet_geral(enr: pd.DataFrame) -> pd.DataFrame:
    g = enr.copy()
    tipo_map = {
        "APROVADA": "Regulado",
        "EM_REGULACAO_AGENDADA": "Em análise → Agendado (mesmo momento)",
    }
    out = pd.DataFrame(
        {
            "id_solicitacao": g.get("id_solicitacao"),
            "mes_solicitacao": g.get("ano_mes"),
            "mes_regulacao": _mes(g["data_regulacao_evento"]) if "data_regulacao_evento" in g.columns else pd.NA,
            "mes_agendamento": _mes(g["data_agendamento_evento"]) if "data_agendamento_evento" in g.columns else pd.NA,
            "mes_conclusao": _mes(g["data_realizacao"]) if "data_realizacao" in g.columns else pd.NA,
            "estado": g.get("estado_atual"),
            "tipo_atendimento": g["tipo_consulta"].map(lambda v: _label_map(v, TIPO_ATENDIMENTO_LABEL))
            if "tipo_consulta" in g.columns
            else pd.NA,
            "especialidade_solicitada": g.get("especialidade_solicitada"),
            "especialidade_do_atendimento": g.get("especialidade_atendimento"),
            "origem_especialidade_atendimento": g.get("especialidade_atendimento_origem"),
            "troca_especialidade_observada": g["troca_especialidade_observada"].map({True: "Sim", False: "Não"})
            if "troca_especialidade_observada" in g.columns
            else pd.NA,
            "avaliavel_troca_especialidade": g["avaliavel_troca_especialidade"].map({True: "Sim", False: "Não"})
            if "avaliavel_troca_especialidade" in g.columns
            else pd.NA,
            "unidade": g.get("unidade_origem_nome"),
            "cnes": g.get("unidade_origem_cnes"),
            "municipio": g.get("municipio_nome"),
            "polo": g.get("paciente_polo_nome"),
            "dsei": g.get("paciente_dsei_nome"),
            "aldeia": g.get("paciente_aldeia_nome"),
            "data_solicitacao": g.get("data_solicitacao"),
            "data_regulacao": g.get("data_regulacao_evento"),
            "data_agendamento": g.get("data_agendamento_evento"),
            "data_conclusao": g.get("data_realizacao"),
            "como_foi_regulada": g["tipo_evento_regulacao"].map(tipo_map)
            if "tipo_evento_regulacao" in g.columns
            else pd.NA,
            "regulador": g.get("regulador_responsavel_regulacao"),
            "regulador_da_analise": g.get("regulador_responsavel_analise"),
            "teleconsultor": g.get("teleconsultor_responsavel"),
            "categoria_teleconsultor": g.get("teleconsultor_tipo"),
            "dias_solicitacao_regulacao": g.get("dias_solicitacao_regulacao"),
            "dias_regulacao_agendamento": g.get("dias_regulacao_agendamento"),
            "dias_solicitacao_agendamento": g.get("dias_solicitacao_agendamento"),
            "dias_agendamento_conclusao": g.get("dias_agendamento_realizacao"),
            "dias_solicitacao_conclusao": g.get("dias_solicitacao_realizacao"),
            "dias_em_aberto": g.get("idade_backlog_dias"),
            "classificacao_de_risco": g["classificacao_risco"].map(lambda v: _label_map(v, RISCO_LABEL))
            if "classificacao_risco" in g.columns
            else pd.NA,
            "sexo": g.get("sexo_biologico"),
            "raca_cor": g["raca"].map(lambda v: _label_map(v, RACA_LABEL)) if "raca" in g.columns else pd.NA,
            "perfil_indigena": g["perfil_indigena"].map(lambda v: _label_map(v, PERFIL_INDIGENA_LABEL))
            if "perfil_indigena" in g.columns
            else pd.NA,
            "faixa_etaria": g.get("paciente_faixa_etaria"),
            "desfecho": g.get("tipo_desfecho"),
        }
    )
    return out


def _sheet_demografia(fatos: pd.DataFrame) -> pd.DataFrame:
    work = fatos.copy()
    if work.empty:
        return pd.DataFrame({"aviso": ["Sem solicitações para demografia."]})
    if "ano_mes" not in work.columns:
        date_col = "data_solicitacao" if "data_solicitacao" in work.columns else "criado_em"
        if date_col in work.columns:
            work["ano_mes"] = _mes(work[date_col])
    work["raca_cor"] = (
        work["raca"].map(lambda v: _label_map(v, RACA_LABEL))
        if "raca" in work.columns
        else pd.NA
    )
    agg = _pct_solicitacoes(_agg_historico_e_mensal(work, ["raca_cor"]))
    if agg.empty:
        return pd.DataFrame({"aviso": ["Sem dados de raça/cor."]})
    agg = agg.copy()
    agg.insert(0, "visao", "1. Raça/cor das solicitações")
    agg = agg.rename(columns={"n_solicitacoes": "quantidade"})
    keep = [
        c
        for c in ["visao", "periodo", "raca_cor", "quantidade", "pct_solicitacoes"]
        if c in agg.columns
    ]
    return _add_filtro_periodo(agg[keep])


def _agg_territorio_periodos(
    df: pd.DataFrame,
    *,
    visao: str,
    keys: list[str],
    mes_col: str,
    unidade: str,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for periodo, sub in _periodos_frames(df, mes_col):
        use_keys = [k for k in keys if k in sub.columns]
        if not use_keys:
            g = pd.DataFrame({"quantidade": [int(len(sub))]})
        else:
            g = sub.groupby(use_keys, dropna=False).size().reset_index(name="quantidade")
        g["visao"] = visao
        g["periodo"] = periodo
        g["unidade"] = unidade
        parts.append(g)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True, sort=False)


def _sheet_indigenas(fatos: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pac = _territorio_pacientes(tables)
    parts: list[pd.DataFrame] = []
    if not pac.empty and "raca" in pac.columns:
        aldeados = pac[pac["raca"].astype(str).str.strip().str.upper().eq("INDIGENA")].copy()
    else:
        aldeados = pd.DataFrame()
    if aldeados.empty:
        parts.append(
            pd.DataFrame(
                {
                    "visao": ["1. Cadastro — por DSEI"],
                    "periodo": ["HISTORICO"],
                    "unidade": ["pessoas cadastradas"],
                    "dsei": [TERRITORIO_SEM_DSEI],
                    "quantidade": [0],
                    "aviso": ["Nenhum indígena aldeado cadastrado neste snapshot."],
                }
            )
        )
    else:
        for visao, keys in [
            ("1. Cadastro — por DSEI", ["dsei"]),
            ("2. Cadastro — por DSEI e polo", ["dsei", "polo"]),
            ("3. Cadastro — por DSEI, polo e aldeia", ["dsei", "polo", "aldeia"]),
        ]:
            parts.append(
                _agg_territorio_periodos(
                    aldeados,
                    visao=visao,
                    keys=keys,
                    mes_col="mes_cadastro",
                    unidade="pessoas cadastradas",
                )
            )

    dem = fatos.copy()
    if "perfil_indigena" in dem.columns:
        dem = dem[dem["perfil_indigena"].eq("INDIGENA_ALDEADO")].copy()
    else:
        dem = dem.iloc[0:0].copy()
    if not dem.empty:
        dem["dsei"] = _cat_territorio(dem.get("paciente_dsei_nome"), TERRITORIO_SEM_DSEI, index=dem.index)
        dem["polo"] = _cat_territorio(dem.get("paciente_polo_nome"), TERRITORIO_SEM_POLO, index=dem.index)
        dem["aldeia"] = _cat_territorio(dem.get("paciente_aldeia_nome"), TERRITORIO_SEM_ALDEIA, index=dem.index)
        if "ano_mes" in dem.columns:
            dem["mes_solicitacao"] = dem["ano_mes"]
        elif "data_solicitacao" in dem.columns:
            dem["mes_solicitacao"] = _mes(dem["data_solicitacao"])
        else:
            dem["mes_solicitacao"] = pd.NA
        parts.append(
            _agg_territorio_periodos(
                dem,
                visao="4. Demandas — solicitações de indígenas aldeados",
                keys=["dsei", "polo", "aldeia"],
                mes_col="mes_solicitacao",
                unidade="solicitações",
            )
        )

    out = pd.concat(parts, ignore_index=True, sort=False)
    preferred = [
        "visao",
        "periodo",
        "unidade",
        "dsei",
        "polo",
        "aldeia",
        "quantidade",
        "aviso",
    ]
    cols = [c for c in preferred if c in out.columns] + [
        c for c in out.columns if c not in preferred
    ]
    return _add_filtro_periodo(out[cols])


UNIDADE_SEM_NOME = "(sem unidade)"
STATUS_PENDENTE_UNIDADE = "PENDENTE_UNIDADE"


def _ref_utc(gerado_em: datetime | None) -> pd.Timestamp:
    ref = pd.Timestamp(gerado_em or datetime.now(timezone.utc))
    if ref.tzinfo is None:
        return ref.tz_localize("UTC")
    return ref.tz_convert("UTC")


def _cnes_texto(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    try:
        f = float(value)
        if pd.isna(f):
            return pd.NA
        if f.is_integer():
            return str(int(f))
    except (TypeError, ValueError):
        pass
    texto = str(value).strip()
    if not texto or texto.lower() in {"nan", "none", "<na>"}:
        return pd.NA
    return texto


def _rotulo_mais_frequente(series: pd.Series) -> Any:
    s = series.dropna().astype(str).str.strip()
    s = s[~s.isin(["", "nan", "None", "<NA>"])]
    if s.empty:
        return pd.NA
    vc = s.value_counts()
    tops = sorted(vc[vc == vc.iloc[0]].index)
    return " | ".join(tops)


def _ciclos_pendencia_unidade(hist: pd.DataFrame) -> pd.DataFrame:
    """Um ciclo = entrada em PENDENTE_UNIDADE. Tempo = até a saída desse estado."""
    cols = ["id_solicitacao", "ts_inicio", "ts_fim", "dias_resposta"]
    if hist is None or hist.empty or "solicitacao_id" not in hist.columns:
        return pd.DataFrame(columns=cols)
    h = hist.copy()
    h["id_solicitacao"] = h["solicitacao_id"].astype(str)
    h["ts"] = pd.to_datetime(h.get("criado_em"), utc=True, errors="coerce")
    h["novo"] = h["status_novo"].astype(str).str.upper() if "status_novo" in h.columns else ""
    h["ant"] = h["status_anterior"].astype(str).str.upper() if "status_anterior" in h.columns else ""
    sort_cols = [c for c in ["id_solicitacao", "ts", "id"] if c in h.columns]
    h = h.sort_values(sort_cols, kind="mergesort")
    rows: list[dict[str, Any]] = []
    for sid, sub in h.groupby("id_solicitacao", sort=False):
        aberto: pd.Timestamp | None = None
        for rec in sub[["novo", "ant", "ts"]].itertuples(index=False, name="Ev"):
            novo = rec.novo
            ant = rec.ant
            ts = rec.ts
            if novo == STATUS_PENDENTE_UNIDADE:
                if aberto is not None:
                    rows.append(
                        {
                            "id_solicitacao": sid,
                            "ts_inicio": aberto,
                            "ts_fim": pd.NaT,
                            "dias_resposta": pd.NA,
                        }
                    )
                aberto = ts if pd.notna(ts) else aberto
            elif ant == STATUS_PENDENTE_UNIDADE:
                if aberto is not None and pd.notna(ts):
                    dias = round(float((ts - aberto).total_seconds() / 86400.0), 1)
                    rows.append(
                        {
                            "id_solicitacao": sid,
                            "ts_inicio": aberto,
                            "ts_fim": ts,
                            "dias_resposta": dias if dias >= 0 else pd.NA,
                        }
                    )
                    aberto = None
                elif aberto is not None:
                    rows.append(
                        {
                            "id_solicitacao": sid,
                            "ts_inicio": aberto,
                            "ts_fim": pd.NaT,
                            "dias_resposta": pd.NA,
                        }
                    )
                    aberto = None
        if aberto is not None:
            rows.append(
                {
                    "id_solicitacao": sid,
                    "ts_inicio": aberto,
                    "ts_fim": pd.NaT,
                    "dias_resposta": pd.NA,
                }
            )
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)


def _sheet_unidades(
    enr: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    gerado_em: datetime | None,
) -> pd.DataFrame:
    if enr.empty:
        return pd.DataFrame({"aviso": ["Sem solicitações para unidades."]})
    work = enr.copy()
    work["unidade"] = _cat_territorio(work.get("unidade_origem_nome"), UNIDADE_SEM_NOME, index=work.index)
    work["municipio"] = work["municipio_nome"] if "municipio_nome" in work.columns else pd.NA
    work["cnes"] = (
        work["unidade_origem_cnes"].map(_cnes_texto)
        if "unidade_origem_cnes" in work.columns
        else pd.NA
    )
    work["especialidade"] = _cat_territorio(
        work.get("especialidade_solicitada"), "(sem especialidade)", index=work.index
    )
    if "ano_mes" in work.columns:
        work["mes_solicitacao"] = work["ano_mes"].astype("string")
    else:
        work["mes_solicitacao"] = _mes(work["data_solicitacao"]) if "data_solicitacao" in work.columns else pd.NA
    ds = pd.to_datetime(work["data_solicitacao"], utc=True, errors="coerce")
    work["_ds"] = ds
    ref = _ref_utc(gerado_em)
    idade = (ref - ds).dt.total_seconds() / 86400.0
    work["_ult_30"] = idade.le(30) & ds.notna()
    work["_ult_60"] = idade.le(60) & ds.notna()
    work["_ult_90"] = idade.le(90) & ds.notna()
    work["_aberta"] = work["em_backlog"].fillna(False) if "em_backlog" in work.columns else False
    work["_concluida"] = (
        work["foi_realizada_evento"].fillna(False)
        if "foi_realizada_evento" in work.columns
        else False
    )
    work["_cancelada"] = work["foi_cancelada"].fillna(False) if "foi_cancelada" in work.columns else False

    ciclos = _ciclos_pendencia_unidade(tables.get("historico", pd.DataFrame()))
    if ciclos.empty:
        por_sol = pd.DataFrame(
            {
                "id_solicitacao": pd.Series(dtype=str),
                "n_ciclos_pendencia": pd.Series(dtype=int),
            }
        )
        tempos = pd.DataFrame(columns=["id_solicitacao", "dias_resposta"])
    else:
        por_sol = (
            ciclos.groupby("id_solicitacao", dropna=False)
            .size()
            .reset_index(name="n_ciclos_pendencia")
        )
        tempos = ciclos.loc[ciclos["dias_resposta"].notna(), ["id_solicitacao", "dias_resposta"]].copy()
        tempos["dias_resposta"] = pd.to_numeric(tempos["dias_resposta"], errors="coerce")
        tempos = tempos.dropna(subset=["dias_resposta"])
    work["id_solicitacao"] = work["id_solicitacao"].astype(str)
    work = work.merge(por_sol, on="id_solicitacao", how="left")
    work["n_ciclos_pendencia"] = pd.to_numeric(work["n_ciclos_pendencia"], errors="coerce").fillna(0).astype(int)
    work["_teve_pend_unidade"] = work["n_ciclos_pendencia"].gt(0)

    tempos_u = work[["id_solicitacao", "unidade"]].drop_duplicates().merge(tempos, on="id_solicitacao", how="inner")
    tempo_agg = (
        tempos_u.groupby("unidade", dropna=False)["dias_resposta"]
        .agg(
            n_ciclos_com_tempo_resposta="count",
            media_dias_resposta_unidade="mean",
            mediana_dias_resposta_unidade="median",
        )
        .reset_index()
        if not tempos_u.empty
        else pd.DataFrame(
            columns=[
                "unidade",
                "n_ciclos_com_tempo_resposta",
                "media_dias_resposta_unidade",
                "mediana_dias_resposta_unidade",
            ]
        )
    )
    if not tempo_agg.empty:
        tempo_agg["media_dias_resposta_unidade"] = pd.to_numeric(
            tempo_agg["media_dias_resposta_unidade"], errors="coerce"
        ).round(1)
        tempo_agg["mediana_dias_resposta_unidade"] = pd.to_numeric(
            tempo_agg["mediana_dias_resposta_unidade"], errors="coerce"
        ).round(1)

    meses_globais = [
        m
        for m in sorted(work["mes_solicitacao"].dropna().astype(str).unique())
        if m not in {"", "NaT", "nan", "None", "<NA>"}
    ]

    cons_rows: list[dict[str, Any]] = []
    evo_rows: list[dict[str, Any]] = []
    for unidade, sub in work.groupby("unidade", dropna=False):
        n = int(len(sub))
        n_aberta = int(sub["_aberta"].sum())
        n_conc = int(sub["_concluida"].sum())
        n_canc = int(sub["_cancelada"].sum())
        n_pend = int(sub["_teve_pend_unidade"].sum())
        ds_sub = sub["_ds"]
        primeira = ds_sub.min() if ds_sub.notna().any() else pd.NaT
        ultima = ds_sub.max() if ds_sub.notna().any() else pd.NaT
        dias_desde = (
            round(float((ref - ultima).total_seconds() / 86400.0), 1) if pd.notna(ultima) else pd.NA
        )
        meses_uni = [
            m
            for m in sorted(sub["mes_solicitacao"].dropna().astype(str).unique())
            if m not in {"", "NaT", "nan", "None", "<NA>"}
        ]
        cons_rows.append(
            {
                "secao": "Utilização da plataforma",
                "periodo": "HISTORICO",
                "unidade": unidade,
                "municipio": _rotulo_mais_frequente(sub["municipio"]),
                "cnes": _rotulo_mais_frequente(sub["cnes"]),
                "total_historico": n,
                "em_aberto": n_aberta,
                "concluidas": n_conc,
                "canceladas": n_canc,
                "ultimos_30_dias": int(sub["_ult_30"].sum()),
                "ultimos_60_dias": int(sub["_ult_60"].sum()),
                "ultimos_90_dias": int(sub["_ult_90"].sum()),
                "primeira_solicitacao": primeira,
                "ultima_solicitacao": ultima,
                "dias_desde_ultima_solicitacao": dias_desde,
                "n_meses_com_solicitacao": int(len(meses_uni)),
                "especialidade_mais_solicitada": _rotulo_mais_frequente(sub["especialidade"]),
            }
        )
        cons_rows.append(
            {
                "secao": "Interação com o fluxo",
                "periodo": "HISTORICO",
                "unidade": unidade,
                "municipio": _rotulo_mais_frequente(sub["municipio"]),
                "cnes": _rotulo_mais_frequente(sub["cnes"]),
                "total_historico": n,
                "solicitacoes_com_pendencia": n_pend,
                "pct_com_pendencia": round(100.0 * n_pend / n, 1) if n else None,
                "n_ciclos_pendencia": int(sub["n_ciclos_pendencia"].sum()),
                "media_ciclos_por_solicitacao": round(float(sub["n_ciclos_pendencia"].mean()), 2) if n else None,
            }
        )
        primeiro_mes = meses_uni[0] if meses_uni else None
        span = [m for m in meses_globais if primeiro_mes is not None and m >= primeiro_mes]
        por_mes = sub.groupby(sub["mes_solicitacao"].astype(str)).size()
        prev = None
        for mes in span:
            qtd = int(por_mes.get(mes, 0))
            evo_rows.append(
                {
                    "secao": "Evolução mensal de utilização",
                    "periodo": mes,
                    "unidade": unidade,
                    "municipio": _rotulo_mais_frequente(sub["municipio"]),
                    "cnes": _rotulo_mais_frequente(sub["cnes"]),
                    "solicitacoes_no_mes": qtd,
                    "variacao_vs_mes_anterior": (qtd - prev) if prev is not None else pd.NA,
                }
            )
            prev = qtd

    cons = pd.DataFrame(cons_rows)
    if not tempo_agg.empty:
        cons = cons.merge(tempo_agg, on="unidade", how="left", suffixes=("", "_tempo"))
        mask_fluxo = cons["secao"].eq("Interação com o fluxo")
        for col in ["n_ciclos_com_tempo_resposta", "media_dias_resposta_unidade", "mediana_dias_resposta_unidade"]:
            if col in cons.columns:
                cons.loc[~mask_fluxo, col] = pd.NA
    cons = cons.sort_values(["secao", "total_historico"], ascending=[True, False], na_position="last")

    evo = pd.DataFrame(evo_rows)
    if not evo.empty:
        evo = evo.sort_values(["unidade", "periodo"])

    esp_parts: list[pd.DataFrame] = []
    for periodo, sub in _periodos_frames(work, "mes_solicitacao"):
        g = (
            sub.groupby(["unidade", "especialidade"], dropna=False)
            .size()
            .reset_index(name="n_solicitacoes")
        )
        tot = g.groupby("unidade")["n_solicitacoes"].transform("sum")
        g["pct_da_unidade"] = (g["n_solicitacoes"] / tot * 100).round(1).where(tot > 0, 0.0)
        mun = (
            sub.groupby("unidade", dropna=False)["municipio"]
            .agg(_rotulo_mais_frequente)
            .reset_index()
        )
        cnes = (
            sub.groupby("unidade", dropna=False)["cnes"]
            .agg(_rotulo_mais_frequente)
            .reset_index()
        )
        g = g.merge(mun, on="unidade", how="left").merge(cnes, on="unidade", how="left")
        g["secao"] = "Demanda por especialidade"
        g["periodo"] = periodo
        g = g.rename(columns={"n_solicitacoes": "quantidade"})
        esp_parts.append(g)
    esp = pd.concat(esp_parts, ignore_index=True, sort=False) if esp_parts else pd.DataFrame()
    if not esp.empty:
        esp = esp.sort_values(
            ["periodo", "unidade", "quantidade"],
            ascending=[True, True, False],
        )

    out = pd.concat([cons, evo, esp], ignore_index=True, sort=False)
    preferred = [
        "secao",
        "periodo",
        "unidade",
        "municipio",
        "cnes",
        "especialidade",
        "total_historico",
        "em_aberto",
        "concluidas",
        "canceladas",
        "ultimos_30_dias",
        "ultimos_60_dias",
        "ultimos_90_dias",
        "primeira_solicitacao",
        "ultima_solicitacao",
        "dias_desde_ultima_solicitacao",
        "n_meses_com_solicitacao",
        "solicitacoes_no_mes",
        "variacao_vs_mes_anterior",
        "solicitacoes_com_pendencia",
        "pct_com_pendencia",
        "n_ciclos_pendencia",
        "media_ciclos_por_solicitacao",
        "n_ciclos_com_tempo_resposta",
        "media_dias_resposta_unidade",
        "mediana_dias_resposta_unidade",
        "quantidade",
        "pct_da_unidade",
        "especialidade_mais_solicitada",
    ]
    cols = [c for c in preferred if c in out.columns] + [
        c for c in out.columns if c not in preferred
    ]
    return _add_filtro_periodo(out[cols])


def _unidades_export_sheets(unidades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Uma aba por seção, só com colunas do recorte (evita matriz esparsa)."""
    if unidades is None or unidades.empty:
        empty = pd.DataFrame({"aviso": ["Sem solicitações para unidades."]})
        return {SHEET_UNID_UTIL: empty}
    if "secao" not in unidades.columns:
        return {SHEET_UNID_UTIL: unidades}

    sec = unidades["secao"].astype(str)
    out: dict[str, pd.DataFrame] = {}
    for sheet_name, secao_nome, cols in UNIDADES_EXPORT_SPECS:
        part = unidades.loc[sec.eq(secao_nome)].copy()
        keep = [c for c in cols if c in part.columns]
        extra = [c for c in part.columns if c not in keep and not part[c].isna().all()]
        # extras só se ainda tiverem valor no recorte (ex.: colunas futuras)
        part = part[keep + extra] if keep else part
        part = part.dropna(axis=1, how="all")
        if part.empty:
            part = pd.DataFrame({"aviso": [f"Sem linhas para: {secao_nome}"]})
        out[sheet_name] = part
    return out


QUALIDADE_SINAL = {
    "teleconsultor_sem_especialidade_cadastro": "Teleconsultor sem especialidade cadastrada",
    "conclusao_operacional_assessoria_regulacao": "Conclusão operacional por Assessoria/Regulação",
    "especialidade_atendimento_inferida": "Especialidade do atendimento inferida (fallback)",
    "especialidade_atendimento_nao_identificada": "Atendimento sem especialidade efetiva identificável",
    "realizada_sem_teleconsultor_identificavel": "Atendimentos concluídos sem teleconsultor identificável",
    "regulada_sem_regulador_identificavel": "Solicitações reguladas sem regulador identificável",
    "agendado_sem_timestamp": "Estado Agendado sem data de agendamento no histórico",
    "concluido_sem_timestamp": "Estado Concluído sem data de realização",
    "regulado_sem_evento": "Estado Regulado sem evento de regulação no histórico",
    "timestamp_incompativel": "Timestamps de etapa em ordem incompatível",
}

QUALIDADE_IMPACTO = {
    "teleconsultor_sem_especialidade_cadastro": "Limita identificação da especialidade efetiva e da produção assistencial",
    "conclusao_operacional_assessoria_regulacao": "Teleconsultor e especialidade podem não refletir quem realizou o atendimento",
    "especialidade_atendimento_inferida": "Não fornece evidência para taxa de troca de especialidade",
    "especialidade_atendimento_nao_identificada": "Exclui o registro de análises por especialidade de atendimento",
    "realizada_sem_teleconsultor_identificavel": "Impossibilita atribuição de produção ao teleconsultor",
    "regulada_sem_regulador_identificavel": "Impossibilita atribuição de produção regulatória",
    "agendado_sem_timestamp": "Afeta cálculos de tempo Regulação → Agendamento",
    "concluido_sem_timestamp": "Afeta cálculos de tempo até conclusão",
    "regulado_sem_evento": "Afeta reconstrução do funil e tempos de regulação",
    "timestamp_incompativel": "Pode distorcer medianas de tempo da solicitação",
}

N_MIN_MEDIANA = 5


def _analise_row(
    *,
    categoria: str,
    objeto: str,
    sinal: str,
    evidencia: str,
    valor: Any,
    periodo: str,
    aba_origem: str,
    como_foi_selecionado: str,
    investigar_na_geral: str = "",
    secao: str = "Sinais que merecem atenção",
) -> dict[str, Any]:
    return {
        "secao": secao,
        "objeto": objeto,
        "sinal_observado": sinal,
        "evidencia": evidencia,
        "periodo": periodo,
        "investigar_na_geral": investigar_na_geral,
        "aba_origem": aba_origem,
        "categoria": categoria,
        "valor": valor,
        "como_foi_selecionado": como_foi_selecionado,
    }


def _linhas_maximo(
    df: pd.DataFrame,
    *,
    col: str,
    objeto_col: str,
    categoria: str,
    sinal: str,
    evidencia_fn,
    periodo: str,
    aba_origem: str,
    como: str,
    min_valor: float | None = None,
    investigar_na_geral: str = "",
) -> list[dict[str, Any]]:
    if df.empty or col not in df.columns or objeto_col not in df.columns:
        return []
    work = df.copy()
    work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(subset=[col])
    if min_valor is not None:
        work = work[work[col] >= min_valor]
    if work.empty:
        return []
    mx = float(work[col].max())
    out = []
    for _, r in work[work[col] == mx].iterrows():
        obj = r[objeto_col]
        val = r[col]
        valor: Any = int(val) if float(val).is_integer() else round(float(val), 1)
        obj_str = "(sem nome)" if pd.isna(obj) else str(obj)
        filtro = investigar_na_geral.format(obj=obj_str) if investigar_na_geral else ""
        out.append(
            _analise_row(
                categoria=categoria,
                objeto=obj_str,
                sinal=sinal,
                evidencia=evidencia_fn(r),
                valor=valor,
                periodo=periodo,
                aba_origem=aba_origem,
                como_foi_selecionado=como,
                investigar_na_geral=filtro,
            )
        )
    return out


def _meses_completos_e_corrente(enr: pd.DataFrame, gerado_em: Any) -> tuple[list[str], str | None, str]:
    if gerado_em is None:
        ref = _ref_utc(None)
    elif isinstance(gerado_em, datetime):
        ref = _ref_utc(gerado_em)
    else:
        ts = pd.Timestamp(gerado_em)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        ref = ts
    mes_corrente = ref.strftime("%Y-%m")
    if "ano_mes" in enr.columns:
        meses = sorted(
            m
            for m in enr["ano_mes"].dropna().astype(str).unique()
            if m not in {"", "NaT", "nan", "None"}
        )
    elif "data_solicitacao" in enr.columns:
        meses = sorted(
            m
            for m in _mes(enr["data_solicitacao"]).dropna().astype(str).unique()
            if m not in {"", "NaT", "nan", "None"}
        )
    else:
        meses = []
    completos = [m for m in meses if m != mes_corrente]
    return completos, (completos[-1] if completos else None), mes_corrente


def _sheet_qualidade(qualidade: pd.DataFrame, meta: dict[str, Any]) -> pd.DataFrame:
    q = qualidade.copy() if qualidade is not None and not qualidade.empty else pd.DataFrame()
    if q.empty or "tipo" not in q.columns:
        return pd.DataFrame({"aviso": ["Nenhuma inconsistência sinalizada nesta geração."]})
    tecnico = q.copy()
    tecnico["secao"] = "Detalhe técnico por solicitação"
    q_audit = q[~q["tipo"].astype(str).str.startswith("_")].copy()
    resumo_rows: list[dict[str, Any]] = []
    if not q_audit.empty:
        cnt = q_audit.groupby("tipo", dropna=False).size().reset_index(name="quantidade")
        for _, r in cnt.sort_values("quantidade", ascending=False).iterrows():
            tipo = str(r["tipo"])
            resumo_rows.append(
                {
                    "secao": "Resumo gerencial",
                    "problema": QUALIDADE_SINAL.get(tipo, tipo.replace("_", " ")),
                    "quantidade": int(r["quantidade"]),
                    "impacto_potencial": QUALIDADE_IMPACTO.get(tipo, "Ver detalhe técnico"),
                    "tipo": tipo,
                }
            )
    n_assessoria = int(
        q_audit[q_audit["tipo"].eq("conclusao_operacional_assessoria_regulacao")]["id_solicitacao"].nunique()
        if not q_audit.empty
        else 0
    )
    if n_assessoria:
        resumo_rows.append(
            {
                "secao": "Resumo gerencial",
                "problema": "Boas práticas operacionais",
                "quantidade": n_assessoria,
                "impacto_potencial": (
                    "Conclusões pela Assessoria/Regulação comprometem teleconsultor e especialidade efetiva. "
                    "Recomenda-se que o teleconsultor responsável conclua a solicitação quando possível."
                ),
                "tipo": "nota_operacional",
            }
        )
    resumo = pd.DataFrame(resumo_rows) if resumo_rows else pd.DataFrame()
    meta_rows = q[q["tipo"].astype(str).str.startswith("_")].copy()
    if not meta_rows.empty:
        meta_rows["secao"] = "Metadados técnicos"
    det = tecnico[~tecnico["tipo"].astype(str).str.startswith("_")]
    parts = [p for p in [resumo, det, meta_rows] if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame({"aviso": ["Nenhuma inconsistência sinalizada nesta geração."]})
    return pd.concat(parts, ignore_index=True, sort=False)


def _sheet_visao_gerencial(
    enr: pd.DataFrame,
    indicadores_esp: pd.DataFrame,
    unidades: pd.DataFrame,
    qualidade: pd.DataFrame,
    meta: dict[str, Any],
    tables: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    gerado = meta.get("gerado_em")
    periodo_hist = "HISTORICO"
    como_max = "Máximo desta geração (empates incluídos). Não é classificação de problema."
    como_suf = f"Máximo entre recortes com pelo menos {N_MIN_MEDIANA} casos com o dado."
    como_estrutural = "Padrão estrutural (zero no recorte após movimento anterior). Mês corrente pode estar incompleto."
    como_ciclos = "Definição: a mesma solicitação entrou 2 ou mais vezes em Pendente Unidade."
    como_fato = "Contagem factual da aba Qualidade. Sem limiar."

    # Cobertura de categorias não médicas (cadastro × demanda)
    if "especialidade_solicitada" in enr.columns:
        n_odonto = int(
            enr["especialidade_solicitada"].astype(str).str.contains("odont", case=False, na=False).sum()
        )
        if n_odonto:
            real_odonto = enr[
                enr["foi_realizada_evento"].fillna(False)
                & enr["especialidade_solicitada"].astype(str).str.contains("odont", case=False, na=False)
            ]
            n_odonto_conc = int(len(real_odonto))
            n_odonto_por_dent = 0
            if "teleconsultor_tipo" in real_odonto.columns and not real_odonto.empty:
                n_odonto_por_dent = int(
                    real_odonto["teleconsultor_tipo"]
                    .astype(str)
                    .str.contains("Dentista", case=False, na=False)
                    .sum()
                )
            rows.append(
                _analise_row(
                    categoria="Especialidades",
                    objeto="Odontologia",
                    sinal="Demanda de Odontologia com pouca ou nenhuma conclusão por Cirurgião Dentista Teleconsultor",
                    evidencia=(
                        f"{n_odonto} solicitações de Odontologia no histórico; "
                        f"{n_odonto_conc} concluídas; {n_odonto_por_dent} concluídas por Cirurgião Dentista Teleconsultor. "
                        "Demais conclusões podem ter sido operacionais (Assessoria/Regulação). "
                        "Produção por teleconsultor (conclusões) está na aba 06 Teleconsultores; "
                        "detalhe das solicitações na aba 01 Geral."
                    ),
                    valor=n_odonto,
                    periodo=periodo_hist,
                    aba_origem="06 Teleconsultores / 01 Geral / 03 Estoque",
                    como_foi_selecionado=como_fato,
                    investigar_na_geral="Especialidade = Odontologia",
                )
            )
    rows.append(
        _analise_row(
            categoria="Limitações de interpretação",
            objeto="Enfermeiro Teleconsultor",
            sinal="Nenhum usuário com perfil Enfermeiro Teleconsultor neste snapshot",
            evidencia=(
                "O perfil existe no sistema, mas nenhum profissional está vinculado. "
                "Conclusões por Enfermeiro Regulador não são produção assistencial de teleconsultor."
            ),
            valor=0,
            periodo=periodo_hist,
            aba_origem="06 Teleconsultores",
            como_foi_selecionado=como_fato,
            secao="Limitações de interpretação",
        )
    )

    g = indicadores_esp.copy() if indicadores_esp is not None and not indicadores_esp.empty else pd.DataFrame()
    if not g.empty and "Especialidade" in g.columns:
        g = g[g["Especialidade"].astype(str).str.upper() != "TOTAL"].copy()
        n_back_total = pd.to_numeric(g.get("n_backlog"), errors="coerce").fillna(0).sum()
        col_reg = "estoque_Regulado"
        if "n_backlog" in g.columns and n_back_total > 0:
            g = g.copy()
            g["_pct_backlog"] = (pd.to_numeric(g["n_backlog"], errors="coerce") / n_back_total * 100).round(1)

            def _ev_backlog(r: pd.Series) -> str:
                n = int(r["n_backlog"])
                pct = r.get("_pct_backlog")
                return (
                    f"{n} solicitações em aberto nesta especialidade "
                    f"({pct}% do backlog total desta geração, n_backlog={int(n_back_total)})."
                )

            rows.extend(
                _linhas_maximo(
                    g,
                    col="n_backlog",
                    objeto_col="Especialidade",
                    categoria="Especialidades",
                    sinal="Maior volume de solicitações em aberto nesta geração",
                    evidencia_fn=_ev_backlog,
                    periodo="estoque atual",
                    aba_origem="03 Estoque",
                    como=como_max,
                    min_valor=1,
                    investigar_na_geral="Especialidade = {obj}; Estado = qualquer aberto",
                )
            )
        if col_reg in g.columns:
            med_col = "2. Regulação → Agendamento mediana"

            def _ev_reg(r: pd.Series) -> str:
                nreg = int(pd.to_numeric(r[col_reg], errors="coerce") or 0)
                med = r[med_col] if med_col in r.index else None
                extra = (
                    f" mediana Regulação → Agendamento = {med} dias."
                    if pd.notna(med)
                    else ""
                )
                return f"{nreg} solicitações no estado Regulado (aguardando agendamento).{extra}"

            rows.extend(
                _linhas_maximo(
                    g,
                    col=col_reg,
                    objeto_col="Especialidade",
                    categoria="Especialidades",
                    sinal="Maior estoque após regulação (aguardando agendamento) nesta geração",
                    evidencia_fn=_ev_reg,
                    periodo="estoque atual",
                    aba_origem="03 Estoque",
                    como=como_max,
                    min_valor=1,
                    investigar_na_geral="Especialidade = {obj}; Estado = Regulado",
                )
            )
        if "aging_n_gt_30" in g.columns:
            def _ev_age(r: pd.Series) -> str:
                n30 = int(pd.to_numeric(r["aging_n_gt_30"], errors="coerce") or 0)
                med = r["aging_mediana_dias"] if "aging_mediana_dias" in r.index else None
                extra = f" idade mediana do aberto = {med} dias." if pd.notna(med) else ""
                return (
                    f"{n30} solicitações em aberto há mais de 30 dias "
                    f"(faixa já exibida na aba Envelhecimento, não usada como 'aging elevado').{extra}"
                )

            rows.extend(
                _linhas_maximo(
                    g,
                    col="aging_n_gt_30",
                    objeto_col="Especialidade",
                    categoria="Especialidades",
                    sinal="Maior número de abertos na faixa > 30 dias (aba Envelhecimento)",
                    evidencia_fn=_ev_age,
                    periodo="estoque atual",
                    aba_origem="04 Envelhecimento",
                    como=como_max,
                    min_valor=1,
                )
            )
        tempo_sinais = [
            ("1. Solicitação → Regulação mediana", "1. Solicitação → Regulação N", "Maior mediana Solicitação → Regulação nesta geração"),
            ("2. Regulação → Agendamento mediana", "2. Regulação → Agendamento N", "Maior mediana Regulação → Agendamento nesta geração"),
            ("4. Agendamento → Conclusão mediana", "4. Agendamento → Conclusão N", "Maior mediana Agendamento → Conclusão nesta geração"),
        ]
        for med_c, n_c, sinal in tempo_sinais:
            if med_c not in g.columns:
                continue
            sub = g.copy()
            sub["_n_et"] = pd.to_numeric(sub[n_c], errors="coerce") if n_c in sub.columns else 0
            sub = sub[sub["_n_et"] >= N_MIN_MEDIANA]
            if sub.empty:
                continue

            def _ev_t(r: pd.Series, med_c=med_c, n_c=n_c) -> str:
                return (
                    f"mediana = {r[med_c]} dias "
                    f"(N={int(r[n_c])} solicitações com os dois marcos da etapa)."
                )

            rows.extend(
                _linhas_maximo(
                    sub,
                    col=med_c,
                    objeto_col="Especialidade",
                    categoria="Especialidades",
                    sinal=sinal,
                    evidencia_fn=_ev_t,
                    periodo=periodo_hist,
                    aba_origem="02 Tempos de espera",
                    como=como_suf,
                )
            )

    completos, mes_ref, mes_corrente = _meses_completos_e_corrente(enr, gerado)
    mes_ant = completos[-2] if len(completos) >= 2 else None
    if "especialidade_solicitada" in enr.columns and "ano_mes" in enr.columns and mes_ant and mes_ref:
        vol = (
            enr.groupby(["especialidade_solicitada", "ano_mes"], dropna=False)
            .size()
            .reset_index(name="n")
        )
        a = vol[vol["ano_mes"].astype(str) == mes_ant][["especialidade_solicitada", "n"]].rename(columns={"n": "n_ant"})
        b = vol[vol["ano_mes"].astype(str) == mes_ref][["especialidade_solicitada", "n"]].rename(columns={"n": "n_ref"})
        cmp_ = a.merge(b, on="especialidade_solicitada", how="outer").fillna(0)
        cmp_["delta"] = cmp_["n_ref"] - cmp_["n_ant"]
        periodo_cmp = f"{mes_ant} → {mes_ref} (meses completos)"
        if not cmp_.empty:
            sobe = cmp_[cmp_["n_ref"] >= N_MIN_MEDIANA]
            desce = cmp_[cmp_["n_ant"] >= N_MIN_MEDIANA]
            if not sobe.empty and float(sobe["delta"].max()) > 0:
                mx = float(sobe["delta"].max())
                for _, r in sobe[sobe["delta"] == mx].iterrows():
                    esp = r["especialidade_solicitada"]
                    rows.append(
                        _analise_row(
                            categoria="Tendências",
                            objeto="(sem especialidade)" if pd.isna(esp) else str(esp),
                            sinal="Maior aumento de solicitações entre os dois últimos meses completos",
                            evidencia=(
                                f"{int(r['n_ant'])} solicitações em {mes_ant} → {int(r['n_ref'])} em {mes_ref} "
                                f"(variação {int(r['delta'])}). Sem interpretação de causa."
                            ),
                            valor=int(r["delta"]),
                            periodo=periodo_cmp,
                            aba_origem="01 Geral",
                            como_foi_selecionado=como_suf,
                        )
                    )
            if not desce.empty and float(desce["delta"].min()) < 0:
                mn = float(desce["delta"].min())
                for _, r in desce[desce["delta"] == mn].iterrows():
                    esp = r["especialidade_solicitada"]
                    rows.append(
                        _analise_row(
                            categoria="Tendências",
                            objeto="(sem especialidade)" if pd.isna(esp) else str(esp),
                            sinal="Maior redução de solicitações entre os dois últimos meses completos",
                            evidencia=(
                                f"{int(r['n_ant'])} solicitações em {mes_ant} → {int(r['n_ref'])} em {mes_ref} "
                                f"(variação {int(r['delta'])}). Sem interpretação de causa. "
                                "Redução isolada não é evidência de problema operacional."
                            ),
                            valor=int(r["delta"]),
                            periodo=periodo_cmp,
                            aba_origem="01 Geral",
                            como_foi_selecionado=como_suf,
                        )
                    )

    u_util = pd.DataFrame()
    u_fluxo = pd.DataFrame()
    u_evo = pd.DataFrame()
    if unidades is not None and not unidades.empty and "secao" in unidades.columns:
        sec = unidades["secao"].astype(str)
        u_util = unidades[sec.eq("Utilização da plataforma")].copy()
        u_fluxo = unidades[sec.eq("Interação com o fluxo")].copy()
        u_evo = unidades[sec.eq("Evolução mensal de utilização")].copy()
    if not u_fluxo.empty:
        def _ev_pend(r: pd.Series) -> str:
            n = int(pd.to_numeric(r.get("total_historico"), errors="coerce") or 0)
            npd = int(pd.to_numeric(r.get("solicitacoes_com_pendencia"), errors="coerce") or 0)
            pct = r.get("pct_com_pendencia")
            cic = r.get("n_ciclos_pendencia")
            return (
                f"{npd} de {n} solicitações passaram por Pendente Unidade ({pct}%). "
                f"ciclos no total da unidade = {cic}."
            )

        u1n = u_fluxo[pd.to_numeric(u_fluxo.get("total_historico"), errors="coerce").fillna(0) >= N_MIN_MEDIANA]
        rows.extend(
            _linhas_maximo(
                u1n,
                col="pct_com_pendencia",
                objeto_col="unidade",
                categoria="Unidades de Saúde",
                sinal="Maior percentual de solicitações com Pendente Unidade nesta geração",
                evidencia_fn=_ev_pend,
                periodo=periodo_hist,
                aba_origem=SHEET_UNID_FLUXO,
                como=como_suf,
                min_valor=0.1,
                investigar_na_geral="Unidade = {obj}; filtrar solicitações com histórico Pendente Unidade",
            )
        )

        def _ev_tempo(r: pd.Series) -> str:
            n = int(pd.to_numeric(r.get("n_ciclos_com_tempo_resposta"), errors="coerce") or 0)
            med = r.get("mediana_dias_resposta_unidade")
            media = r.get("media_dias_resposta_unidade")
            return (
                f"mediana de resposta da unidade = {med} dias; média = {media} dias "
                f"(N={n} ciclos com saída de Pendente Unidade)."
            )

        u1t = u_fluxo.copy()
        u1t["_nt"] = pd.to_numeric(u1t.get("n_ciclos_com_tempo_resposta"), errors="coerce").fillna(0)
        u1t = u1t[u1t["_nt"] >= N_MIN_MEDIANA]
        rows.extend(
            _linhas_maximo(
                u1t,
                col="mediana_dias_resposta_unidade",
                objeto_col="unidade",
                categoria="Unidades de Saúde",
                sinal="Maior mediana de tempo de resposta a Pendente Unidade nesta geração",
                evidencia_fn=_ev_tempo,
                periodo=periodo_hist,
                aba_origem=SHEET_UNID_FLUXO,
                como=como_suf,
            )
        )

        if "n_ciclos_pendencia" in u_fluxo.columns and "solicitacoes_com_pendencia" in u_fluxo.columns:
            multi = u_fluxo.copy()
            multi["_cic"] = pd.to_numeric(multi["n_ciclos_pendencia"], errors="coerce").fillna(0)
            multi["_np"] = pd.to_numeric(multi["solicitacoes_com_pendencia"], errors="coerce").fillna(0)
            multi = multi[multi["_cic"] > multi["_np"]]
            for _, r in multi.iterrows():
                extra = int(r["_cic"] - r["_np"])
                rows.append(
                    _analise_row(
                        categoria="Unidades de Saúde",
                        objeto=str(r.get("unidade")),
                        sinal="Há solicitações com mais de um ciclo de Pendente Unidade",
                        evidencia=(
                            f"{int(r['_np'])} solicitações com pendência da unidade e "
                            f"{int(r['_cic'])} ciclos no total ({extra} ciclo(s) além da primeira entrada). "
                            "Isso indica reentrada em Pendente Unidade, não 'má qualidade'."
                        ),
                        valor=int(r["_cic"]),
                        periodo=periodo_hist,
                        aba_origem=SHEET_UNID_FLUXO,
                        como_foi_selecionado=como_ciclos,
                    )
                )

    if not u_util.empty and "dias_desde_ultima_solicitacao" in u_util.columns:
        u1d = u_util[pd.to_numeric(u_util.get("total_historico"), errors="coerce").fillna(0) >= 1].copy()

        def _ev_dias(r: pd.Series) -> str:
            ult = r.get("ultima_solicitacao")
            n = int(pd.to_numeric(r.get("total_historico"), errors="coerce") or 0)
            return (
                f"{n} solicitações no histórico; última em {ult}; "
                f"{r.get('dias_desde_ultima_solicitacao')} dias até a geração desta planilha. "
                "Intervalo sem novas solicitações, isoladamente, não indica problema operacional."
            )

        rows.extend(
            _linhas_maximo(
                u1d,
                col="dias_desde_ultima_solicitacao",
                objeto_col="unidade",
                categoria="Unidades de Saúde",
                sinal="Maior intervalo desde a última solicitação nesta geração",
                evidencia_fn=_ev_dias,
                periodo=f"até {gerado}" if gerado else periodo_hist,
                aba_origem=SHEET_UNID_UTIL,
                como=como_max,
                min_valor=0.1,
            )
        )

    if not u_evo.empty and "periodo" in u_evo.columns and mes_corrente:
        cur = u_evo[u_evo["periodo"].astype(str) == mes_corrente]
        if mes_ref:
            prev = u_evo[u_evo["periodo"].astype(str) == mes_ref][["unidade", "solicitacoes_no_mes"]].rename(
                columns={"solicitacoes_no_mes": "n_mes_completo"}
            )
            cur2 = cur[["unidade", "solicitacoes_no_mes"]].rename(columns={"solicitacoes_no_mes": "n_mes_corrente"})
            j = prev.merge(cur2, on="unidade", how="left")
            j["n_mes_corrente"] = pd.to_numeric(j["n_mes_corrente"], errors="coerce").fillna(0)
            j["n_mes_completo"] = pd.to_numeric(j["n_mes_completo"], errors="coerce").fillna(0)
            paradas = j[(j["n_mes_completo"] >= N_MIN_MEDIANA) & (j["n_mes_corrente"] == 0)]
            for _, r in paradas.iterrows():
                rows.append(
                    _analise_row(
                        categoria="Unidades de Saúde",
                        objeto=str(r["unidade"]),
                        sinal="Ainda sem solicitações no mês corrente após ter movimento no último mês completo",
                        evidencia=(
                            f"{int(r['n_mes_completo'])} solicitações em {mes_ref}; "
                            f"0 em {mes_corrente} até a geração da planilha. "
                            f"{mes_corrente} está incompleto. Não interpretar como abandono da plataforma."
                        ),
                        valor=0,
                        periodo=f"{mes_corrente} (incompleto) vs {mes_ref}",
                        aba_origem=SHEET_UNID_EVO,
                        como_foi_selecionado=como_estrutural,
                    )
                )
            if mes_ant:
                a = u_evo[u_evo["periodo"].astype(str) == mes_ant][["unidade", "solicitacoes_no_mes"]].rename(
                    columns={"solicitacoes_no_mes": "n_ant"}
                )
                b = u_evo[u_evo["periodo"].astype(str) == mes_ref][["unidade", "solicitacoes_no_mes"]].rename(
                    columns={"solicitacoes_no_mes": "n_ref"}
                )
                cmpu = a.merge(b, on="unidade", how="outer").fillna(0)
                cmpu["delta"] = pd.to_numeric(cmpu["n_ref"], errors="coerce") - pd.to_numeric(
                    cmpu["n_ant"], errors="coerce"
                )
                periodo_cmp = f"{mes_ant} → {mes_ref} (meses completos)"
                if not cmpu.empty:
                    sobe = cmpu[pd.to_numeric(cmpu["n_ref"], errors="coerce").fillna(0) >= N_MIN_MEDIANA]
                    desce = cmpu[pd.to_numeric(cmpu["n_ant"], errors="coerce").fillna(0) >= N_MIN_MEDIANA]
                    if not sobe.empty and float(sobe["delta"].max()) > 0:
                        mx = float(sobe["delta"].max())
                        for _, r in sobe[sobe["delta"] == mx].iterrows():
                            rows.append(
                                _analise_row(
                                    categoria="Tendências",
                                    objeto=str(r["unidade"]),
                                    sinal="Maior aumento de solicitações da unidade entre os dois últimos meses completos",
                                    evidencia=(
                                        f"{int(r['n_ant'])} em {mes_ant} → {int(r['n_ref'])} em {mes_ref} "
                                        f"(variação {int(r['delta'])}). Sem interpretação de causa."
                                    ),
                                    valor=int(r["delta"]),
                                    periodo=periodo_cmp,
                                    aba_origem=SHEET_UNID_EVO,
                                    como_foi_selecionado=como_suf,
                                )
                            )
                    if not desce.empty and float(desce["delta"].min()) < 0:
                        mn = float(desce["delta"].min())
                        for _, r in desce[desce["delta"] == mn].iterrows():
                            rows.append(
                                _analise_row(
                                    categoria="Tendências",
                                    objeto=str(r["unidade"]),
                                    sinal="Maior redução de solicitações da unidade entre os dois últimos meses completos",
                                    evidencia=(
                                        f"{int(r['n_ant'])} em {mes_ant} → {int(r['n_ref'])} em {mes_ref} "
                                        f"(variação {int(r['delta'])}). Redução isolada não indica problema operacional."
                                    ),
                                    valor=int(r["delta"]),
                                    periodo=periodo_cmp,
                                    aba_origem=SHEET_UNID_EVO,
                                    como_foi_selecionado=como_suf,
                                )
                            )

    q = qualidade.copy() if qualidade is not None and not qualidade.empty else pd.DataFrame()
    limitacoes = _limitacoes_interpretacao(q, meta)
    for lim in limitacoes:
        rows.append(
            _analise_row(
                categoria="Limitações de interpretação",
                objeto=lim["limitacao"],
                sinal=f"{lim['quantidade']} registro(s) ou recorte afetado",
                evidencia=lim["impacto"],
                valor=lim["quantidade"],
                periodo=periodo_hist,
                aba_origem=lim["abas_afetadas"],
                como_foi_selecionado="Verificação interna agregada (sem lista por solicitação).",
                secao="Limitações de interpretação",
            )
        )

    if not rows:
        sinais = pd.DataFrame()
    else:
        sinais = pd.DataFrame(rows)
        ordem_cat = {
            "Especialidades": 1,
            "Unidades de Saúde": 2,
            "Tendências": 3,
            "Qualidade dos dados": 4,
            "Limitações de interpretação": 4,
        }
        sinais["_ord"] = sinais["categoria"].map(ordem_cat).fillna(9)
        sinais = sinais.sort_values(["_ord", "categoria", "objeto"]).drop(columns=["_ord"])

    # Capa executiva (KPIs / evolução mensal) fica em «00 Visao Gerencial».
    # Esta aba guarda o log rastreável: cobertura, sinais, limitações e regras.
    header_rows = [
        {
            "secao": "Orientação",
            "objeto": "Leitura desta aba",
            "sinal_observado": "Log detalhado dos sinais (complemento da capa 00 Visao Gerencial)",
            "evidencia": (
                "Use a aba 01 Geral com AutoFiltro. Colunas mes_solicitacao, mes_regulacao, mes_conclusao "
                "e estado permitem reproduzir recortes. Veja 'Como filtrar na aba Geral' nos sinais abaixo. "
                "KPIs e evolução mensal estão na capa 00 Visao Gerencial."
            ),
            "periodo": periodo_hist,
            "investigar_na_geral": "Aba 01 Geral — filtros por especialidade, unidade, estado, mês",
            "aba_origem": "00 Visao Gerencial",
            "categoria": pd.NA,
            "valor": pd.NA,
            "como_foi_selecionado": pd.NA,
        }
    ]
    cov_df = _cobertura_dataframe(meta)
    for _, r in cov_df.iterrows():
        header_rows.append(
            {
                "secao": "Cobertura dos indicadores",
                "objeto": str(r.get("indicador")),
                "sinal_observado": str(r.get("cobertura")),
                "evidencia": f"n={r.get('n')} de total={r.get('total')}",
                "periodo": periodo_hist,
                "investigar_na_geral": "Ver cobertura nesta aba e limitações de interpretação",
                "aba_origem": "00 Sinais",
                "categoria": pd.NA,
                "valor": r.get("n"),
                "como_foi_selecionado": "Completude dos dados nesta geração.",
            }
        )
    parts = [pd.DataFrame(header_rows)]
    if not sinais.empty:
        parts.append(sinais)
    out = pd.concat(parts, ignore_index=True, sort=False)
    preferred = [
        "secao",
        "objeto",
        "sinal_observado",
        "evidencia",
        "periodo",
        "investigar_na_geral",
        "aba_origem",
        "categoria",
        "valor",
        "como_foi_selecionado",
    ]
    return _add_filtro_periodo(out[[c for c in preferred if c in out.columns]])


def build_gestao_sheets_v2(
    fatos: pd.DataFrame,
    *,
    base_dir: Path,
    capa_ctx: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    from teleconsultations.gestao_marcos import attach_marcos, load_internal

    fatos = enrich_fatos_demografia(fatos)
    tables = load_internal(base_dir)
    enr, qualidade_raw, meta = attach_marcos(fatos, tables)
    estoque = _sheet_estoque(enr)
    aging = _sheet_aging(enr)
    indicadores_esp = _sheet_indicadores_especialidade(enr, estoque, aging)
    q_base = qualidade_raw if not qualidade_raw.empty else pd.DataFrame(columns=["id_solicitacao", "tipo", "detalhe"])
    unidades = _sheet_unidades(enr, tables, gerado_em=meta.get("gerado_em"))
    kpi = _kpi_evolucao_mensal(enr, tables)
    sinais = _sheet_visao_gerencial(
        enr,
        indicadores_esp,
        unidades,
        q_base,
        meta,
        tables=tables,
    )
    sheets: dict[str, pd.DataFrame] = {
        SHEET_SINAIS: sinais,
        "01 Geral": _sheet_geral(enr),
        "02 Tempos de espera": _sheet_tempos(enr),
        "03 Estoque": estoque,
        "04 Envelhecimento": aging,
        "05 Regulacao": _sheet_regulacao(enr),
        "06 Teleconsultores": _sheet_teleconsultores(enr, meta, tables),
        "08 Demografia": _sheet_demografia(enr if "raca" in enr.columns else fatos),
        "09 Indigenas": _sheet_indigenas(enr if "perfil_indigena" in enr.columns else fatos, tables),
        "10 Troca especialidade": _sheet_troca_especialidade(enr, meta),
        "11 Desfechos": _sheet_desfechos(enr),
    }
    sheets.update(_unidades_export_sheets(unidades))
    sheets["99 Dicionario"] = _dicionario_v2(meta)
    if capa_ctx is not None:
        capa_ctx["kpi"] = kpi
        capa_ctx["meta"] = meta
        capa_ctx["enr"] = enr
        capa_ctx["sinais"] = sinais
    return sheets


_NAVY = "1F4E79"
_LIGHT = "D6E3F0"
_WHITE = "FFFFFF"
_AMBER = "C65911"
_AMBER_LIGHT = "FCE4D6"
_YELLOW = "FFF2CC"
_PINK = "F8CBAD"
_GREEN_LIGHT = "E2EFDA"
_GRAY = "F2F2F2"
_FILL_NAVY = PatternFill("solid", fgColor=_NAVY)
_FILL_LIGHT = PatternFill("solid", fgColor=_LIGHT)
_FILL_ROW = PatternFill("solid", fgColor="F5F8FC")
_FILL_AMBER = PatternFill("solid", fgColor=_AMBER)
_FILL_AMBER_LIGHT = PatternFill("solid", fgColor=_AMBER_LIGHT)
_FILL_YELLOW = PatternFill("solid", fgColor=_YELLOW)
_FILL_PINK = PatternFill("solid", fgColor=_PINK)
_FILL_GREEN = PatternFill("solid", fgColor=_GREEN_LIGHT)
_FILL_GRAY = PatternFill("solid", fgColor=_GRAY)
_FONT_TITLE = Font(color=_NAVY, bold=True, name="Calibri", size=18)
_FONT_SECTION = Font(color=_NAVY, bold=True, name="Calibri", size=12)
_FONT_KPI_VAL = Font(color=_NAVY, bold=True, name="Calibri", size=16)
_FONT_KPI_LAB = Font(name="Calibri", size=9, color="555555")
_FONT_NORMAL = Font(name="Calibri", size=11)
_FONT_MUTED = Font(name="Calibri", size=10, italic=True, color="666666")
_FONT_WHITE_BOLD = Font(color=_WHITE, bold=True, name="Calibri", size=11)
_THIN = Border(
    left=Side(style="thin", color="B0B0B0"),
    right=Side(style="thin", color="B0B0B0"),
    top=Side(style="thin", color="B0B0B0"),
    bottom=Side(style="thin", color="B0B0B0"),
)

_SECAO_FILL = {
    "Orientação": _FILL_GRAY,
    "Cobertura dos indicadores": _FILL_LIGHT,
    "Sinais que merecem atenção": _FILL_YELLOW,
    "Limitações de interpretação": _FILL_PINK,
}


def _kpi_historico_capa(enr: pd.DataFrame) -> dict[str, Any]:
    n = int(len(enr))
    n_real = int(enr["foi_realizada_evento"].fillna(False).sum()) if "foi_realizada_evento" in enr.columns else 0
    n_fila = int(enr["em_backlog"].fillna(False).sum()) if "em_backlog" in enr.columns else 0
    if "foi_cancelada" in enr.columns:
        n_canc = int(enr["foi_cancelada"].fillna(False).sum())
    else:
        n_canc = int((enr.get("status_backend") == "CANCELADA").sum()) if "status_backend" in enr.columns else 0
    pct_reg = _rate(enr["foi_regulada"]) if "foi_regulada" in enr.columns else None
    pct_conc = round(100.0 * n_real / n, 1) if n else None
    med_reg = None
    med_ag = None
    if "dias_solicitacao_regulacao" in enr.columns:
        s = pd.to_numeric(enr["dias_solicitacao_regulacao"], errors="coerce").dropna()
        med_reg = round(float(s.median()), 1) if not s.empty else None
    if "dias_regulacao_agendamento" in enr.columns:
        s = pd.to_numeric(enr["dias_regulacao_agendamento"], errors="coerce").dropna()
        med_ag = round(float(s.median()), 1) if not s.empty else None
    n_mun = int(enr["municipio_nome"].nunique()) if "municipio_nome" in enr.columns else (
        int(enr["municipio"].nunique()) if "municipio" in enr.columns else None
    )
    return {
        "solicitacoes": n,
        "realizadas": n_real,
        "em_fila": n_fila,
        "canceladas": n_canc,
        "pct_reguladas": pct_reg,
        "pct_concluidas": pct_conc,
        "med_reg": med_reg,
        "med_ag": med_ag,
        "municipios": n_mun,
    }


def _sinais_capa_resumo(sinais: pd.DataFrame, *, max_rows: int = 10) -> pd.DataFrame:
    """Seleciona poucos sinais para a capa (especialidades primeiro; unidades limitadas)."""
    if sinais is None or sinais.empty:
        return pd.DataFrame(columns=["categoria", "objeto", "o_que_observamos", "onde_ver"])
    work = sinais.copy()
    if "secao" in work.columns:
        work = work[work["secao"].astype(str).eq("Sinais que merecem atenção")]
    if work.empty:
        return pd.DataFrame(columns=["categoria", "objeto", "o_que_observamos", "onde_ver"])

    # Evita repetir dezenas de unidades com o mesmo tipo de sinal
    ciclo_mask = work["sinal_observado"].astype(str).str.contains(
        "mais de um ciclo de Pendente Unidade", case=False, na=False
    )
    ciclo = work[ciclo_mask].copy()
    outros = work[~ciclo_mask].copy()

    preferred_cat = {"Especialidades": 0, "Tendências": 1, "Unidades de Saúde": 2}
    outros["_ord"] = outros["categoria"].map(preferred_cat).fillna(5)
    outros = outros.sort_values(["_ord", "objeto"]).drop(columns=["_ord"])

    picks: list[pd.Series] = []
    for _, r in outros.iterrows():
        picks.append(r)
        if len(picks) >= max_rows:
            break

    if len(picks) < max_rows and not ciclo.empty:
        n_uni = int(ciclo["objeto"].nunique())
        total_ciclos = pd.to_numeric(ciclo["valor"], errors="coerce").sum()
        evid = (
            f"{n_uni} unidade(s) com reentrada em Pendente Unidade "
            f"(soma de ciclos adicionais/marcadores ≈ {int(total_ciclos) if pd.notna(total_ciclos) else '—'}). "
            "Detalhe nominativo na aba 00 Sinais."
        )
        picks.append(
            pd.Series(
                {
                    "categoria": "Unidades de Saúde",
                    "objeto": f"{n_uni} unidades (resumo)",
                    "sinal_observado": "Reentrada em Pendente Unidade (várias unidades)",
                    "evidencia": evid,
                    "aba_origem": f"{SHEET_UNID_FLUXO} / {SHEET_SINAIS}",
                }
            )
        )

    rows = []
    for r in picks[:max_rows]:
        ev = str(r.get("evidencia") or "")
        if len(ev) > 160:
            ev = ev[:157] + "..."
        rows.append(
            {
                "categoria": r.get("categoria"),
                "objeto": r.get("objeto"),
                "o_que_observamos": r.get("sinal_observado"),
                "resumo": ev,
                "onde_ver": r.get("aba_origem"),
            }
        )
    return pd.DataFrame(rows)


def _write_kpi_box(ws, row: int, col: int, label: str, value: Any) -> None:
    lab = ws.cell(row, col, value=label)
    lab.font = _FONT_KPI_LAB
    lab.fill = _FILL_LIGHT
    lab.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
    lab.border = _THIN
    val = ws.cell(row + 1, col, value=("—" if value is None or (isinstance(value, float) and pd.isna(value)) else value))
    val.font = _FONT_KPI_VAL
    val.alignment = Alignment(horizontal="center", vertical="center")
    val.border = _THIN


def _n_sinais_atencao(sinais: pd.DataFrame) -> int:
    return _sinais_contagens(sinais)["atencao"]


def _sinais_contagens(sinais: pd.DataFrame) -> dict[str, int]:
    """Contagens alinhadas às seções da aba 00 Sinais."""
    empty = {"atencao": 0, "cobertura": 0, "limitacoes": 0, "orientacao": 0, "total": 0}
    if sinais is None or sinais.empty or "secao" not in sinais.columns:
        return empty
    sec = sinais["secao"].astype(str)
    atencao = int(sec.eq("Sinais que merecem atenção").sum())
    cobertura = int(sec.eq("Cobertura dos indicadores").sum())
    limitacoes = int(sec.eq("Limitações de interpretação").sum())
    orientacao = int(sec.eq("Orientação").sum())
    total = int(len(sinais))
    return {
        "atencao": atencao,
        "cobertura": cobertura,
        "limitacoes": limitacoes,
        "orientacao": orientacao,
        "total": total,
    }


def _sinais_legenda_contagem(sinais: pd.DataFrame) -> str:
    """Texto curto com totais iguais aos da aba 00 Sinais."""
    c = _sinais_contagens(sinais)
    partes = [
        f"{c['atencao']} atenção",
        f"{c['cobertura']} cobertura",
        f"{c['limitacoes']} limitações",
    ]
    if c["orientacao"]:
        partes.append(f"{c['orientacao']} orientação")
    return f"{c['total']} linha(s) na aba {SHEET_SINAIS} ({' · '.join(partes)})"


def _autosize_columns(ws, *, min_width: int = 10, max_width: int = 42) -> None:
    for col_cells in ws.columns:
        letter = get_column_letter(col_cells[0].column)
        longest = 0
        for cell in col_cells[:80]:
            if cell.value is None:
                continue
            longest = max(longest, min(len(str(cell.value)), 60))
        ws.column_dimensions[letter].width = max(min_width, min(max_width, longest + 2))


def _style_data_sheet(ws, *, sheet_name: str) -> None:
    """Formatação uniforme para abas tabulares (leitura pela gestão)."""
    if ws.max_row < 1 or ws.max_column < 1:
        return
    n_cols = ws.max_column
    for c in range(1, n_cols + 1):
        cell = ws.cell(1, c)
        cell.font = _FONT_WHITE_BOLD
        cell.fill = _FILL_NAVY
        cell.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        cell.border = _THIN
    ws.row_dimensions[1].height = 28

    secao_col = None
    for c in range(1, n_cols + 1):
        if str(ws.cell(1, c).value or "").strip().lower() in {"secao", "seção", "secao "}:
            secao_col = c
            break

    for r in range(2, ws.max_row + 1):
        fill = None
        if secao_col is not None:
            fill = _SECAO_FILL.get(str(ws.cell(r, secao_col).value or ""))
        for c in range(1, n_cols + 1):
            cell = ws.cell(r, c)
            cell.border = _THIN
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if fill is not None:
                cell.fill = fill
            elif r % 2 == 0:
                cell.fill = _FILL_ROW
        if ws.row_dimensions[r].height is None or ws.row_dimensions[r].height < 18:
            ws.row_dimensions[r].height = 18

    _autosize_columns(ws)
    # Congela identificação (unidade/município/CNES) nas abas de unidades
    freeze = "A2"
    if str(sheet_name).startswith("07"):
        headers = {
            str(ws.cell(1, c).value or "").strip().lower(): c for c in range(1, n_cols + 1)
        }
        last_id = 1
        for key in ("secao", "periodo", "unidade", "municipio", "cnes"):
            if key in headers:
                last_id = max(last_id, headers[key])
        freeze = f"{get_column_letter(min(last_id + 1, n_cols))}2"
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions


def _format_sinais_sheet(ws, *, meta: dict[str, Any], sinais: pd.DataFrame) -> None:
    """Cabeçalho explicativo + tabela legível (sem cor de aba especial)."""
    n_cols = ws.max_column
    if ws.max_row < 1 or n_cols < 1:
        return

    ws.insert_rows(1, 2)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=min(n_cols, 8))
    title = ws.cell(1, 1, value="Sinais — detalhe para gestão")
    title.font = _FONT_TITLE
    title.alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 26

    gerado = str(meta.get("gerado_em") or _now_utc_iso())[:10]
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=min(n_cols, 8))
    sub = ws.cell(
        2,
        1,
        value=(
            f"Gerado {gerado} | {_sinais_legenda_contagem(sinais)} | "
            f"Filtre por Seção/Categoria/Objeto | Casos na aba 01 Geral | Resumo na aba {SHEET_VISAO}"
        ),
    )
    sub.font = _FONT_MUTED

    header_row = 3
    for c in range(1, n_cols + 1):
        cell = ws.cell(header_row, c)
        cell.font = _FONT_WHITE_BOLD
        cell.fill = _FILL_NAVY
        cell.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        cell.border = _THIN
    ws.row_dimensions[header_row].height = 30

    # Coluna A = Seção após rename
    for r in range(header_row + 1, ws.max_row + 1):
        secao = str(ws.cell(r, 1).value or "")
        fill = _SECAO_FILL.get(secao)
        for c in range(1, n_cols + 1):
            cell = ws.cell(r, c)
            cell.border = _THIN
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if fill is not None:
                cell.fill = fill
            elif r % 2 == 0:
                cell.fill = _FILL_ROW
        ws.row_dimensions[r].height = 30

    widths = {
        "A": 26,
        "B": 30,
        "C": 42,
        "D": 52,
        "E": 14,
        "F": 34,
        "G": 24,
        "H": 16,
        "I": 10,
        "J": 28,
    }
    for col, w in widths.items():
        ws.column_dimensions[col].width = w

    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(n_cols)}{ws.max_row}"


def _write_visao_capa_sheet(
    wb,
    *,
    enr: pd.DataFrame,
    kpi: pd.DataFrame,
    sinais: pd.DataFrame,
    meta: dict[str, Any],
) -> None:
    """Capa executiva legível — primeira aba do workbook."""
    if SHEET_VISAO in wb.sheetnames:
        del wb[SHEET_VISAO]
    ws = wb.create_sheet(SHEET_VISAO, 0)

    gerado = str(meta.get("gerado_em") or _now_utc_iso())[:10]
    meses = []
    if not kpi.empty and "mes" in kpi.columns:
        meses = [str(m) for m in kpi["mes"].tolist()]
    periodo = f"{meses[0]} a {meses[-1]}" if meses else "HISTORICO"

    ws["A1"] = "Visão Gerencial — Telessaúde UFAM"
    ws["A1"].font = _FONT_TITLE
    ws.merge_cells("A1:H1")
    ws["A2"] = (
        f"Gerado {gerado} | Período {periodo} | {_sinais_legenda_contagem(sinais)} | "
        f"Casos na aba 01 Geral"
    )
    ws["A2"].font = _FONT_MUTED
    ws.merge_cells("A2:H2")

    hist = _kpi_historico_capa(enr)
    ws["A4"] = "1. Panorama do histórico"
    ws["A4"].font = _FONT_SECTION
    ws.merge_cells("A4:H4")
    kpis = [
        ("Solicitações", hist["solicitacoes"]),
        ("Realizadas", hist["realizadas"]),
        ("Em fila", hist["em_fila"]),
        ("Canceladas", hist["canceladas"]),
        ("% Reguladas", hist["pct_reguladas"]),
        ("% Concluídas", hist["pct_concluidas"]),
        ("Mediana Sol→Reg (d)", hist["med_reg"]),
        ("Mediana Reg→Agenda (d)", hist["med_ag"]),
    ]
    for i, (lab, val) in enumerate(kpis, start=1):
        _write_kpi_box(ws, 5, i, lab, val)
    ws.row_dimensions[5].height = 28
    ws.row_dimensions[6].height = 28

    r = 8
    ws.cell(r, 1, value="2. Evolução mensal").font = _FONT_SECTION
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
    r += 1
    headers = [
        "Mês",
        "Recebidas",
        "Concluídas",
        "Em aberto (coorte)",
        "Mediana Sol→Reg (d)",
        "Mediana Reg→Agenda (d)",
        "% pendência unidade",
        "% cancelamento",
    ]
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(r, c, value=h)
        cell.font = Font(color=_WHITE, bold=True, name="Calibri", size=10)
        cell.fill = _FILL_NAVY
        cell.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        cell.border = _THIN
    ws.row_dimensions[r].height = 32
    r += 1
    if kpi is not None and not kpi.empty:
        for _, row in kpi.iterrows():
            vals = [
                row.get("mes"),
                int(row.get("solicitacoes_recebidas") or 0),
                int(row.get("solicitacoes_concluidas") or 0),
                int(row.get("solicitacoes_em_aberto") or 0),
                row.get("mediana_solicitacao_regulacao_dias"),
                row.get("mediana_regulacao_agendamento_dias"),
                row.get("pct_com_pendencia_unidade"),
                row.get("pct_cancelamento"),
            ]
            for c, v in enumerate(vals, start=1):
                cell = ws.cell(r, c, value=("—" if v is None or (isinstance(v, float) and pd.isna(v)) else v))
                cell.font = _FONT_NORMAL
                cell.border = _THIN
                cell.alignment = Alignment(horizontal="center" if c > 1 else "left")
                if (r % 2) == 0:
                    cell.fill = _FILL_ROW
            r += 1
    else:
        ws.cell(r, 1, value="Sem dados mensais nesta geração.")
        r += 1

    r += 1
    ws.cell(r, 1, value="3. O que merece atenção agora").font = _FONT_SECTION
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
    r += 1
    attn_headers = ["Categoria", "Objeto", "O que observamos", "Resumo", "Onde ver"]
    for c, h in enumerate(attn_headers, start=1):
        cell = ws.cell(r, c, value=h)
        cell.font = Font(color=_WHITE, bold=True, name="Calibri", size=10)
        cell.fill = _FILL_NAVY
        cell.border = _THIN
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    r += 1
    attn = _sinais_capa_resumo(sinais, max_rows=10)
    if attn.empty:
        ws.cell(r, 1, value="Nenhum sinal de atenção nesta geração.")
        r += 1
    else:
        for _, row in attn.iterrows():
            for c, key in enumerate(
                ["categoria", "objeto", "o_que_observamos", "resumo", "onde_ver"], start=1
            ):
                cell = ws.cell(r, c, value=row.get(key))
                cell.font = _FONT_NORMAL
                cell.border = _THIN
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if (r % 2) == 0:
                    cell.fill = _FILL_ROW
            ws.row_dimensions[r].height = 36
            r += 1

    r += 1
    ws.cell(r, 1, value="4. Como usar esta planilha").font = _FONT_SECTION
    r += 1
    tips = [
        "Comece por esta capa (números + principais sinais).",
        f"Detalhe e rastreio: aba {SHEET_SINAIS} (filtro por Seção/Categoria/Objeto).",
        "Caso a caso: aba 01 Geral com AutoFiltro (mês, especialidade, unidade, estado).",
        "Tempos, estoque e envelhecimento: abas 02–04. Equipe: 05–06. Unidades: 07a–07d (uma visão por aba).",
        f"Limitações de interpretação e cobertura dos indicadores estão em {SHEET_SINAIS}.",
    ]
    for tip in tips:
        ws.cell(r, 1, value=f"• {tip}").font = _FONT_NORMAL
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=8)
        r += 1

    widths = [16, 28, 14, 18, 16, 16, 16, 14]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.column_dimensions["C"].width = 42
    ws.column_dimensions["D"].width = 48
    ws.freeze_panes = "A4"


def _excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            s = pd.to_datetime(out[c], utc=True, errors="coerce")
            out[c] = s.dt.tz_localize(None)
            continue
        if out[c].dtype == object and len(out[c]):
            sample = out[c].dropna()
            if not sample.empty and hasattr(sample.iloc[0], "tzinfo"):
                s = pd.to_datetime(out[c], utc=True, errors="coerce")
                out[c] = s.dt.tz_localize(None)
    return out


def _prepare_sheet_df(df: pd.DataFrame, sheet_name: str) -> pd.DataFrame:
    export_df = _sanitize_gestao_sheet(_excel_safe(df), sheet_name)
    if sheet_name == SHEET_SINAIS and not export_df.empty:
        # Remove regras propostas se ainda existirem em snapshots antigos
        if "secao" in export_df.columns:
            export_df = export_df[
                ~export_df["secao"].astype(str).str.startswith("Regras propostas")
            ].copy()
        rename = {k: v for k, v in SINAIS_COL_LABELS.items() if k in export_df.columns}
        export_df = export_df.rename(columns=rename)
        # Ordem preferencial de colunas amigáveis
        preferred = [SINAIS_COL_LABELS[k] for k in SINAIS_COL_LABELS if SINAIS_COL_LABELS[k] in export_df.columns]
        rest = [c for c in export_df.columns if c not in preferred]
        export_df = export_df[preferred + rest]
    return export_df


def write_gestao_workbook(
    fatos: pd.DataFrame,
    output_path: Path,
    base_dir: Path | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if base_dir is None:
        base_dir = Path(__file__).resolve().parents[1] / "data_pg"
    capa_ctx: dict[str, Any] = {}
    sheets = build_gestao_sheets_v2(fatos, base_dir=base_dir, capa_ctx=capa_ctx)
    legado = build_gestao_sheets(fatos)
    rename_legado = {
        "0 Dicionario": None,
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
        if new and old in legado:
            sheets[new] = legado[old]

    sheet_order = [
        SHEET_SINAIS,
        "01 Geral",
        "02 Tempos de espera",
        "03 Estoque",
        "04 Envelhecimento",
        "05 Regulacao",
        "06 Teleconsultores",
        SHEET_UNID_UTIL,
        SHEET_UNID_FLUXO,
        SHEET_UNID_EVO,
        SHEET_UNID_ESP,
        "08 Demografia",
        "09 Indigenas",
        "10 Troca especialidade",
        "11 Desfechos",
        "99 Dicionario",
    ]
    ordered: dict[str, pd.DataFrame] = {}
    for name in sheet_order:
        if name in sheets:
            ordered[name] = sheets[name]
    for name, df in sheets.items():
        if name not in ordered:
            ordered[name] = df
    sheets = ordered

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            safe = name[:31]
            export_df = _prepare_sheet_df(df if df is not None else pd.DataFrame(), name)
            export_df.to_excel(writer, sheet_name=safe, index=False)
            ws = writer.sheets[safe]
            if name.startswith("L"):
                ws.sheet_state = "hidden"
                continue
            if name == SHEET_SINAIS:
                _format_sinais_sheet(ws, meta=capa_ctx.get("meta") or {}, sinais=df)
            else:
                _style_data_sheet(ws, sheet_name=name)
        if capa_ctx:
            _write_visao_capa_sheet(
                writer.book,
                enr=capa_ctx["enr"],
                kpi=capa_ctx["kpi"],
                sinais=capa_ctx["sinais"],
                meta=capa_ctx["meta"],
            )

    return output_path
