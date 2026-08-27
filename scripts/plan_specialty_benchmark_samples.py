"""
Plano de amostras estratificadas para benchmark SLM de especialidade (v2-stable).

Gera tabelas com as 19 especialidades e contagens para fase 1 (120) e fase 2 (50).

Uso:
  python scripts/plan_specialty_benchmark_samples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.run_slm_benchmark_v2_stable import (  # noqa: E402
    load_v2_stable_cohort,
    specialty_distribution_table,
    stratified_sample,
)

COHORT_CFG = {
    "registration_start": "2025-01-01",
    "status": "completed",
    "min_label_count": 5,
    "target_mode": "single",
}
SEED = 42
TAG = "benchmark_specialty_v2_stable_stratified"
OUT_MD = REPO / "docs" / "PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE_AMOSTRAS.md"
EXPERIMENT_ROOT = REPO / "teleconsultations" / "processed" / "experiments" / "slm_benchmark_specialty"
FIXED_ROOT = EXPERIMENT_ROOT / "fixed_samples"


def _sample_plan(cohort: pd.DataFrame, n_cases: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = stratified_sample(
        cohort,
        n_cases=n_cases,
        label_col="specialty_label",
        random_state=SEED,
        sample_tag=TAG,
    )
    dist = specialty_distribution_table(sample, cohort, "specialty_label")
    return sample, dist


def _md_table(dist: pd.DataFrame, n_cases: int) -> str:
    lines = [
        f"### Amostra estratificada — {n_cases} solicitações",
        "",
        "| # | Especialidade | n amostra | % amostra | n coorte v2-stable |",
        "|---:|---|---:|---:|---:|",
    ]
    for rank, (_, row) in enumerate(dist.iterrows(), start=1):
        lines.append(
            f"| {rank} | {row['especialidade']} | {int(row['n_amostra'])} | "
            f"{100 * float(row['pct_amostra']):.1f}% | {int(row['n_coorte_v2_stable'])} |"
        )
    lines.append(f"| | **Total** | **{n_cases}** | **100%** | **{int(dist['n_coorte_v2_stable'].sum())}** |")
    return "\n".join(lines)


def main() -> None:
    cohort = load_v2_stable_cohort(csv_path=None, cohort_cfg=COHORT_CFG)
    vocab = sorted(cohort["specialty_label"].astype(str).unique().tolist())
    if len(vocab) != 19:
        raise SystemExit(f"Esperadas 19 especialidades na coorte; obtido {len(vocab)}.")

    sample_120, dist_120 = _sample_plan(cohort, 120)
    sample_50, dist_50 = _sample_plan(cohort, 50)

    FIXED_ROOT.mkdir(parents=True, exist_ok=True)
    (FIXED_ROOT / "vocabulario_19_especialidades.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    phase_dirs = {
        "phase1_screening": (sample_120, dist_120, 120, "sample_120_specialty.csv"),
        "phase2_deep_dive": (sample_50, dist_50, 50, "sample_50_specialty.csv"),
    }
    for phase_key, (sample, dist, n_cases, fname) in phase_dirs.items():
        pdir = FIXED_ROOT / phase_key
        pdir.mkdir(parents=True, exist_ok=True)
        from scripts.run_slm_benchmark_v2_stable import build_sample_export

        export = build_sample_export(sample, TAG)
        export.to_csv(pdir / fname, index=False, encoding="utf-8")
        dist.to_csv(pdir / "sample_specialty_distribution.csv", index=False, encoding="utf-8")

    md_parts = [
        "# Benchmark SLM — classificação de especialidade (amostras)",
        "",
        "Coorte **v2-stable**: `registration_datetime >= 2025-01-01`, `status=completed`, "
        "`min_label_count=5`, neurologia genérica repartida (Adulto/Pediátrica).",
        "",
        "Rótulo **Reumatologia Adulto** (grafias canônicas; ver `SPECIALTY_NORMALIZATION_MAP` em "
        "`teleconsultations/dataset.py`).",
        "",
        f"Estratificação: proporcional por `specialty_label`, seed `{SEED}`, "
        "**mínimo 1 caso por especialidade** quando `n_amostra >= 19`.",
        "",
        "## Vocabulário fechado (19 especialidades)",
        "",
    ]
    for i, lab in enumerate(vocab, 1):
        md_parts.append(f"{i}. {lab}")
    md_parts.extend(["", _md_table(dist_120, 120), "", _md_table(dist_50, 50), ""])
    OUT_MD.write_text("\n".join(md_parts), encoding="utf-8")

    print(f"Vocabulario: {len(vocab)} especialidades")
    print(f"Coorte elegivel: {len(cohort)} solicitacoes")
    print(f"Fase 1: {len(sample_120)} casos, {dist_120['n_amostra'].gt(0).sum()} estratos com caso")
    print(f"Fase 2: {len(sample_50)} casos, {dist_50['n_amostra'].gt(0).sum()} estratos com caso")
    print(f"Escrito: {OUT_MD}")


if __name__ == "__main__":
    main()
