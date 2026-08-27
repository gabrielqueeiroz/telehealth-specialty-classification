"""Explica a métrica 18/70 de troca de especialidade observada."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd

from teleconsultations.gestao_marcos import attach_marcos, load_internal
from teleconsultations.gestao_workbook import enrich_fatos_demografia


def main() -> None:
    fatos = pd.read_csv(REPO / "data_pg/analytics/latest/fatos_solicitacoes.csv", low_memory=False)
    enr, _, _ = attach_marcos(enrich_fatos_demografia(fatos), load_internal(REPO / "data_pg"))
    real = enr[enr["foi_realizada_evento"].fillna(False)].copy()
    aval = real[real["avaliavel_troca_especialidade"].fillna(False)].copy()
    troca = aval[aval["troca_especialidade_observada"].fillna(False)].copy()
    mesma = aval[~aval["troca_especialidade_observada"].fillna(False)].copy()

    print("=== POR QUE 18/70 ===")
    print(f"Total realizadas: {len(real)}")
    print(f"Avaliaveis (origem PROFISSIONAL_ATENDIMENTO): {len(aval)}")
    print(f"Com troca observada: {len(troca)}")
    print(f"Mesma especialidade observada: {len(mesma)}")
    print()
    print("Origem dos 178 realizadas:")
    print(real["especialidade_atendimento_origem"].value_counts().to_string())
    print()
    print("--- 18 trocas: solicitada -> atendimento ---")
    if not troca.empty:
        mat = (
            troca.groupby(["especialidade_solicitada", "especialidade_atendimento"], dropna=False)
            .size()
            .reset_index(name="n")
            .sort_values("n", ascending=False)
        )
        for _, r in mat.iterrows():
            print(f"  {int(r['n']):2d}x  {r['especialidade_solicitada']}  ->  {r['especialidade_atendimento']}")
    print()
    print("--- Excluidos da taxa (108 casos) ---")
    excl = real[~real["avaliavel_troca_especialidade"].fillna(False)]
    print(excl["especialidade_atendimento_origem"].value_counts().to_string())
    print()
    print("Teleconsultores nos 70 avaliaveis (top):")
    print(aval["teleconsultor_responsavel"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
