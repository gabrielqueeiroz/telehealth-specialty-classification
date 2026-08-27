# Results artifacts

Aggregate metrics in this public snapshot are copied from the research repository **without recomputation**. Case-level files that contain clinical text were **not** published.

## Final specialty holdout (use this)

Protocol: `split_20260529_193236`, 14 classes, n_test=1,315.

| Artifact | Contents |
|----------|----------|
| [`../teleconsultations/processed/experiments/specialty_pipelines/PIPELINES_RESULTADOS_FINAIS.md`](../teleconsultations/processed/experiments/specialty_pipelines/PIPELINES_RESULTADOS_FINAIS.md) | Narrative + tables for the five pipelines |
| [`../teleconsultations/processed/experiments/specialty_pipelines/pipelines_final_aggregate.csv`](../teleconsultations/processed/experiments/specialty_pipelines/pipelines_final_aggregate.csv) | Numeric aggregate |
| [`../teleconsultations/processed/experiments/specialty_pipelines/ANALISE_POR_ESPECIALIDADE.md`](../teleconsultations/processed/experiments/specialty_pipelines/ANALISE_POR_ESPECIALIDADE.md) | Per-class precision/recall/F1 |
| [`../teleconsultations/processed/experiments/specialty_pipelines/VIABILIDADE_OPERACIONAL.md`](../teleconsultations/processed/experiments/specialty_pipelines/VIABILIDADE_OPERACIONAL.md) | Latency / resource notes |
| [`../teleconsultations/processed/experiments/specialty_pipelines/MCNEMAR_HOLDOUT.md`](../teleconsultations/processed/experiments/specialty_pipelines/MCNEMAR_HOLDOUT.md) | Pairwise tests |
| `../teleconsultations/processed/experiments/specialty_*_random_holdout/*_metrics.json` | Per-pipeline metrics (no clinical text) |
| `../teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/vocabulario_14_elegiveis.json` | Class names only |

**Intentionally omitted:** `cohort_*.csv`, `*_predictions.csv`, `ANALISE_DE_ERROS.md`, `error_examples.csv`, `error_analysis_summary.json`, `cases_all_pipelines_wrong.csv` (clinical text / case identifiers).

## SLM specialty screening (different n and 19 classes)

Public: `PHASE1_TRIAGEM_INICIAL.md`, `PHASE2_DEEP_DIVE.md`, aggregate CSVs, specialty **distribution** CSVs, `vocabulario_19_especialidades.json`.

**Omitted:** `fixed_samples/**/sample_*_specialty.csv` (`primary_text`).

## Qualification-era RF (not the final ranking)

| Artifact | Note |
|----------|------|
| `../teleconsultations/processed/experiments/modular_scenarios_summary.json` | Ax feature ablations; n and class count differ |
| `../teleconsultations/processed/experiments/shadow_mode_metrics.json` | Shadow-mode snapshot; high fallback — different protocol |

Do not mix these numbers with the five-pipeline holdout table.

## Weights

LoRA adapters, GGUF files, Hugging Face checkpoints, and tokenizer dumps are gitignored and are not part of this snapshot.
