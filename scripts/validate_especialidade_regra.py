"""Valida regra proposta de especialidade_atendimento no snapshot atual."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd

from teleconsultations.gestao_marcos import attach_marcos, load_internal, staff_lookup
from teleconsultations.gestao_workbook import enrich_fatos_demografia


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def main() -> None:
    fatos = pd.read_csv(REPO / "data_pg/analytics/latest/fatos_solicitacoes.csv", low_memory=False)
    fatos = enrich_fatos_demografia(fatos)
    tables = load_internal(REPO / "data_pg")
    enr, _, meta = attach_marcos(fatos, tables)
    staff = staff_lookup(tables)
    real = enr[enr["foi_realizada_evento"].fillna(False)].copy()
    n_real = len(real)

    st = staff.set_index("usuario_id") if not staff.empty else pd.DataFrame()
    real = real.copy()
    real["teleconsultor_evento_id"] = real["teleconsultor_evento_id"].astype(str).replace({"None": None, "nan": None})

    def perfis(uid):
        if uid is None or pd.isna(uid) or st.empty or uid not in st.index:
            return ""
        v = st.at[uid, "perfis"]
        return str(v) if pd.notna(v) else ""

    def esp_cad(uid):
        if uid is None or pd.isna(uid) or st.empty or uid not in st.index:
            return pd.NA
        v = st.at[uid, "especialidade_cadastro"]
        return v if pd.notna(v) else pd.NA

    real["perfis_realizada"] = real["teleconsultor_evento_id"].map(perfis)
    is_tel = real["perfis_realizada"].str.contains("Teleconsultor", case=False, na=False)
    is_reg = real["perfis_realizada"].str.contains("Regulador", case=False, na=False)
    assessoria = is_reg & ~is_tel
    assessoria_ampla = real["perfis_realizada"].str.contains("Assessoria", case=False, na=False) & ~is_tel

    origem = real["especialidade_atendimento_origem"].astype(str)
    n_obs = int((origem == "PROFISSIONAL_ATENDIMENTO").sum())
    n_inf = int((origem == "INFERIDA_ESPECIALIDADE_SOLICITADA").sum())
    n_nao = int((origem == "NAO_IDENTIFICADA").sum())
    n_aval = int(real["avaliavel_troca_especialidade"].fillna(False).sum())
    n_troca = int(real["troca_especialidade_observada"].fillna(False).sum())
    pct = round(100 * n_troca / n_aval, 1) if n_aval else 0.0

    print("=== VALIDACAO ESPECIALIDADE EFETIVA (pos-implementacao) ===")
    print(f"1. Atendimentos realizados: {n_real}")
    print(f"2. Especialidade observada (PROFISSIONAL_ATENDIMENTO): {n_obs} ({100*n_obs/n_real:.1f}%)")
    print(f"3. Conclusoes por Regulador sem perfil Teleconsultor: {int(assessoria.sum())}")
    print(f"   Conclusoes por Assessoria (perfil amplo, sem Teleconsultor): {int(assessoria_ampla.sum())}")
    print(f"   Por nome (Regulador sem Tel): {real.loc[assessoria, 'teleconsultor_responsavel'].value_counts().head(6).to_dict()}")
    print(f"4. Inferidas (INFERIDA_ESPECIALIDADE_SOLICITADA): {n_inf}")
    print(f"5. Permanecem sem especialidade (NAO_IDENTIFICADA): {n_nao}")
    print(f"6. Cobertura observada: {n_obs}/{n_real} ({100*n_obs/n_real:.1f}%)")
    print(f"7. Cobertura observada+inferida: {n_obs+n_inf}/{n_real} ({100*(n_obs+n_inf)/n_real:.1f}%)")
    print(f"8. Avaliaveis troca (so observada): {n_aval}/{n_real}")
    print(f"9. Com troca observada: {n_troca}/{n_aval}")
    print(f"10. Taxa de troca observada: {pct}%")

    rest = real[origem == "NAO_IDENTIFICADA"]
    if not rest.empty:
        print("Restantes - perfis:", rest["perfis_realizada"].value_counts().head(8).to_dict())

    cov = meta.get("cobertura") or {}
    print("\nMeta cobertura:", cov)


if __name__ == "__main__":
    main()
