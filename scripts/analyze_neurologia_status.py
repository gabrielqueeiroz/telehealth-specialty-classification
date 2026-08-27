"""Neurologia: volume por status e conclusão vs outras especialidades."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from teleconsultations.dataset import (  # noqa: E402
    _clean_label,
    _normalize_specialty_label,
    build_classification_table,
    load_internal,
)

CSV = REPO / "teleconsultations/internal/teleconsultations_internal.csv"
OUT = REPO / "teleconsultations/processed/eda_v2/neurologia_status_audit"


def _status(s: pd.Series) -> pd.Series:
    if "status_normalized" in s.index or True:
        pass
    return s


def main() -> None:
    raw = load_internal(path=CSV)
    st_col = "status_normalized" if "status_normalized" in raw.columns else "status"
    raw["_status"] = raw[st_col].astype(str).str.strip().str.lower()

    spec_raw = raw["medicalspecialty_first"].astype(str)
    mask_neuro_raw = spec_raw.str.contains("eurolog", case=False, na=False)
    neuro_raw = raw[mask_neuro_raw].copy()

    # Rótulo pós-normalização pipeline
    norm = (
        raw["medicalspecialty_first"]
        .map(lambda x: _normalize_specialty_label(_clean_label(str(x) if pd.notna(x) else "")))
    )
    neuro_labels = {
        "Neurologia",
        "Neurologia Adulto",
        "Neurologia Pediátrica",
        "Neurocirurgia",
    }
    mask_neuro_norm = norm.isin(neuro_labels)
    neuro_norm = raw[mask_neuro_norm].copy()
    neuro_norm["_spec_norm"] = norm[mask_neuro_norm]

    # Coorte modelagem (completed, k>=5) para comparar com experimentos
    cohort = build_classification_table(
        raw,
        status="completed",
        min_label_count=5,
        with_code_dict=False,
        normalize_specialties=True,
        split_unspecified_neurology=True,
    )
    cohort_neuro = cohort[
        cohort["specialty_label"].astype(str).str.contains("eurolog", case=False)
    ]

    OUT.mkdir(parents=True, exist_ok=True)

    def _summarize(df: pd.DataFrame, label: str) -> pd.DataFrame:
        rows = []
        for status, g in df.groupby("_status", dropna=False):
            rows.append({"grupo": label, "status": status, "n": len(g)})
        total = len(df)
        comp = int((df["_status"] == "completed").sum())
        rows.append(
            {
                "grupo": label,
                "status": "_TOTAL",
                "n": total,
                "pct_completed": round(100 * comp / total, 2) if total else 0,
            }
        )
        return pd.DataFrame(rows)

    tables = [
        _summarize(neuro_raw, "neurologia_rotulo_bruto"),
        _summarize(neuro_norm, "neurologia_pos_normalizacao_mapa"),
    ]

    # Por subtipo normalizado
    by_spec_status = (
        neuro_norm.groupby(["_spec_norm", "_status"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["_spec_norm", "n"], ascending=[True, False])
    )

    # Taxa completed: neurologia vs resto
    all_with_spec = raw[norm.notna() & (norm.astype(str).str.strip() != "")].copy()
    all_with_spec["_neuro"] = mask_neuro_norm[all_with_spec.index]
    comp_rate = (
        all_with_spec.groupby("_neuro")["_status"]
        .apply(lambda s: (s == "completed").mean())
        .reset_index(name="taxa_completed")
    )
    comp_rate["_neuro"] = comp_rate["_neuro"].map({True: "neurologia", False: "demais"})

    # Mensal: solicitadas (qualquer status) vs concluídas
    neuro_raw["month"] = pd.to_datetime(
        neuro_raw["registration_datetime"], errors="coerce", utc=True
    ).dt.to_period("M").astype(str)
    monthly = (
        neuro_raw.groupby("month")
        .agg(
            total=("doc_id", "count") if "doc_id" in neuro_raw.columns else ("_status", "count"),
            completed=("_status", lambda s: (s == "completed").sum()),
            inprogress=("_status", lambda s: (s == "inprogress").sum()),
            canceled=("_status", lambda s: s.isin({"canceled", "cancelled"}).sum()),
            followup=("_status", lambda s: (s == "followup").sum()),
        )
        .reset_index()
    )
    monthly["pct_completed"] = (100 * monthly["completed"] / monthly["total"]).round(1)

    pd.concat(tables, ignore_index=True).to_csv(
        OUT / "neurologia_por_status.csv", index=False, encoding="utf-8"
    )
    by_spec_status.to_csv(OUT / "neurologia_subtipo_status.csv", index=False, encoding="utf-8")
    comp_rate.to_csv(OUT / "taxa_completed_neuro_vs_demais.csv", index=False, encoding="utf-8")
    monthly.to_csv(OUT / "neurologia_mensal_total_vs_completed.csv", index=False, encoding="utf-8")

    cohort_dist = (
        cohort["specialty_label"].value_counts().reset_index()
        if "specialty_label" in cohort.columns
        else pd.DataFrame()
    )
    cohort_dist.columns = ["specialty_label", "n"]
    cohort_dist[cohort_dist["specialty_label"].str.contains("eurolog", case=False, na=False)].to_csv(
        OUT / "neurologia_coorte_completed_k5.csv", index=False, encoding="utf-8"
    )

    print("=== Neurologia no export (rotulo bruto contem 'eurolog') ===")
    print(f"Total export: {len(raw)}")
    print(f"Solicitacoes neurologia (bruto): {len(neuro_raw)}")
    print(neuro_raw["_status"].value_counts().to_string())
    print(f"\nTaxa completed neurologia: {100*(neuro_raw['_status']=='completed').mean():.1f}%")
    print(f"Taxa completed demais especialidades: {100*(all_with_spec[~all_with_spec['_neuro']]['_status']=='completed').mean():.1f}%")
    print("\n=== Por subtipo (pos mapa normalizacao, qualquer status) ===")
    print(by_spec_status.to_string(index=False))
    print("\n=== Coorte completed k>=5 (experimento) ===")
    print(cohort_neuro["specialty_label"].value_counts().to_string())
    print(f"\nArtefatos: {OUT}")


if __name__ == "__main__":
    main()
