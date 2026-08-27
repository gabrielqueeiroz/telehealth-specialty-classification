"""Cadastro dentista/enfermeiro teleconsultor e demanda Odontologia."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd

from teleconsultations.gestao_marcos import load_internal, staff_lookup


def main() -> None:
    t = load_internal(REPO / "data_pg")
    print("Perfis no sistema:")
    print(t["perfis"][["nome"]].to_string(index=False))
    st = staff_lookup(t)
    print("\nStaff com Dentista/Enfermeiro/Teleconsultor:")
    m = st["perfis"].astype(str).str.contains("Dentista|Enfermeiro|Teleconsultor", case=False, na=False)
    print(st.loc[m, ["nome_completo", "perfis", "especialidade_cadastro"]].sort_values("perfis").to_string())

    fatos = pd.read_csv(REPO / "data_pg/analytics/latest/fatos_solicitacoes.csv", low_memory=False)
    odonto = fatos[fatos["especialidade_nome"].astype(str).str.contains("Odont", case=False, na=False)]
    print(f"\nOdontologia solicitacoes: {len(odonto)}")
    print(odonto[["status", "unidade_origem_nome", "especialidade_nome"]].head(20).to_string())

    # historico REALIZADA por dentistas
    hist = t["historico"]
    h = hist[hist["status_novo"].astype(str).str.upper().eq("REALIZADA")].copy()
    h["usuario_id"] = h["usuario_id"].astype(str)
    dent_ids = set(
        st.loc[st["perfis"].astype(str).str.contains("Dentista Teleconsultor", case=False, na=False), "usuario_id"].astype(str)
    )
    enf_ids = set(
        st.loc[st["perfis"].astype(str).str.contains("Enfermeiro Teleconsultor", case=False, na=False), "usuario_id"].astype(str)
    )
    print(f"\nDentista tel IDs: {len(dent_ids)} | Enfermeiro tel IDs: {len(enf_ids)}")
    print(f"REALIZADA por dentista: {int(h['usuario_id'].isin(dent_ids).sum())}")
    print(f"REALIZADA por enfermeiro tel: {int(h['usuario_id'].isin(enf_ids).sum())}")


if __name__ == "__main__":
    main()
