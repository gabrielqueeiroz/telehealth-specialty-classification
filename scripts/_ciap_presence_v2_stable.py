"""Quantifica CIAP explícito em primary_text — coorte v2_stable."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from teleconsultations.preprocessing.codes import extract_text_codes
from scripts.run_slm_benchmark_v2_stable import load_v2_stable_cohort

COHORT_CFG = {
    "registration_start": "2025-01-01",
    "status": "completed",
    "min_label_count": 5,
    "target_mode": "single",
}


def main() -> None:
    df = load_v2_stable_cohort(csv_path=None, cohort_cfg=COHORT_CFG)
    n_total = len(df)

    ciap_sets = df["primary_text"].map(lambda t: extract_text_codes(str(t)).ciap)
    has_ciap = ciap_sets.map(len) > 0
    n_with = int(has_ciap.sum())
    pct = 100.0 * n_with / n_total if n_total else 0.0

    code_counter: Counter[str] = Counter()
    for s in ciap_sets:
        code_counter.update(s)

    by_spec = []
    for spec, g in df.groupby("specialty_label", dropna=False):
        n = len(g)
        n_c = int(has_ciap.loc[g.index].sum())
        by_spec.append(
            {
                "specialty_label": spec,
                "n": n,
                "n_with_ciap": n_c,
                "pct_with_ciap": round(100.0 * n_c / n, 2) if n else 0.0,
            }
        )
    by_spec_df = pd.DataFrame(by_spec).sort_values("n", ascending=False)

    top_codes = pd.DataFrame(
        [
            {
                "ciap_code": c,
                "n_cases": cnt,
                "pct_of_cohort": round(100.0 * cnt / n_total, 2),
            }
            for c, cnt in code_counter.most_common(50)
        ]
    )

    print("=== RESUMO COORTE v2_stable ===")
    print(f"n_total: {n_total}")
    print(f"n_with_ciap: {n_with}")
    print(f"pct_with_ciap: {pct:.2f}%")
    print(f"n_distinct_codes: {len(code_counter)}")
    if n_with:
        lens = [len(s) for s in ciap_sets if len(s)]
        print(f"mean_ciap_per_case_with: {np.mean(lens):.2f}")
        print(f"median_ciap_per_case_with: {np.median(lens):.0f}")
    print()
    print("=== TOP 20 CODIGOS ===")
    print(top_codes.head(20).to_string(index=False))
    print()
    print("=== POR ESPECIALIDADE ===")
    print(by_spec_df.to_string(index=False))

    out = REPO / "teleconsultations/processed/eda_v2"
    out.mkdir(parents=True, exist_ok=True)
    top_codes.to_csv(out / "ciap_presenca_v2_stable_top_codes.csv", index=False, encoding="utf-8")
    by_spec_df.to_csv(out / "ciap_presenca_v2_stable_por_especialidade.csv", index=False, encoding="utf-8")
    summary = {
        "cohort": "v2_stable",
        "registration_start": "2025-01-01",
        "filters": COHORT_CFG,
        "extraction": "extract_text_codes(primary_text) — regex pipeline",
        "n_total": n_total,
        "n_with_ciap": n_with,
        "pct_with_ciap": round(pct, 4),
        "n_distinct_ciap_codes": len(code_counter),
        "n_code_mentions_total": int(sum(code_counter.values())),
    }
    with open(out / "ciap_presenca_v2_stable_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
