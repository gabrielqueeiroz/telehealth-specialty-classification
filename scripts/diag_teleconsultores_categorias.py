"""Diagnostico: dentistas e enfermeiros teleconsultores na base e na planilha."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd

from teleconsultations.gestao_marcos import attach_marcos, load_internal, staff_lookup
from teleconsultations.gestao_workbook import enrich_fatos_demografia


def main() -> None:
    tables = load_internal(REPO / "data_pg")
    st = staff_lookup(tables)
    tel = st[st["perfis"].astype(str).str.contains("Teleconsultor", case=False, na=False)].copy()
    print("=== CADASTRO: teleconsultores ===")
    print("N:", len(tel))
    print("\nPerfis:")
    print(tel["perfis"].value_counts().to_string())
    print("\nEspecialidade cadastro:")
    print(tel["especialidade_cadastro"].value_counts(dropna=False).head(30).to_string())

    for label, pat in [
        ("Dentista", "Dentista"),
        ("Enfermeiro", "Enfermeiro"),
        ("Medico", "Médico|Medico"),
    ]:
        m = tel["perfis"].astype(str).str.contains(pat, case=False, na=False, regex=True)
        print(f"\n--- {label} teleconsultor: {int(m.sum())} ---")
        if m.any():
            sub = tel[m][["nome_completo", "perfis", "especialidade_cadastro"]].head(20)
            print(sub.to_string(index=False))

    fatos = pd.read_csv(REPO / "data_pg/analytics/latest/fatos_solicitacoes.csv", low_memory=False)
    enr, _, _ = attach_marcos(enrich_fatos_demografia(fatos), tables)
    real = enr[enr["foi_realizada_evento"].fillna(False)].copy()
    print("\n=== REALIZADAS: perfis do responsavel ===")
    print(real["teleconsultor_perfis"].value_counts(dropna=False).to_string())
    print("\nEspecialidade atendimento:")
    print(real["especialidade_atendimento"].value_counts(dropna=False).head(25).to_string())
    print("\nEspecialidade solicitada (todas):")
    print(enr["especialidade_solicitada"].value_counts(dropna=False).head(40).to_string())

    # odonto / enfermagem na solicitacao
    esp = enr["especialidade_solicitada"].astype(str)
    print("\nSolicitacoes com odonto/dentista no nome:")
    print(esp[esp.str.contains("odont|dent", case=False, na=False)].value_counts().to_string())
    print("\nSolicitacoes com enferm no nome:")
    print(esp[esp.str.contains("enferm", case=False, na=False)].value_counts().to_string())

    # quem concluiu com perfil dentista/enfermeiro
    perf = real["teleconsultor_perfis"].astype(str)
    for label, pat in [("Dentista", "Dentista"), ("Enfermeiro", "Enfermeiro")]:
        m = perf.str.contains(pat, case=False, na=False)
        print(f"\nRealizadas por {label}: {int(m.sum())}")
        if m.any():
            print(
                real.loc[m, ["teleconsultor_responsavel", "teleconsultor_perfis", "especialidade_solicitada", "especialidade_atendimento", "especialidade_atendimento_origem"]]
                .head(15)
                .to_string(index=False)
            )


if __name__ == "__main__":
    main()
