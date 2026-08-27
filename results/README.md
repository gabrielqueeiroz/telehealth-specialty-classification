# Results artifacts

Aggregate metrics in this public snapshot are copied from the research repository **without recomputation**. Case-level files that contain clinical text were **not** published.

## Current specialty holdout (use this)

Protocol: `split_20260529_193236`, 14 classes, n_test=1,315, n_train=350.

| Artifact | Role |
|----------|------|
| [`../teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json`](../teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json) | Retained TF-IDF + Random Forest baseline (argmax, text only) |
| [`../teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/experiment_config.json`](../teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/experiment_config.json) | Hyperparameters and split metadata for that baseline |
| [`../teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_metrics.json`](../teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_gemma2_2b_lora_full_metrics.json) | Gemma-2-2B QLoRA |
| [`../teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_metrics.json`](../teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_qwen25_3b_lora_full_metrics.json) | Qwen2.5-3B QLoRA |
| [`../teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_metrics.json`](../teleconsultations/processed/experiments/specialty_lora_random_holdout/specialty_rh_phi35_mini_lora_full_metrics.json) | Phi-3.5-mini QLoRA |
| [`../teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json`](../teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_qwen25_7b_base_metrics.json) | Qwen2.5-7B **base GGUF** (`lora_enabled: false`) |
| `../teleconsultations/processed/experiments/specialty_base_random_holdout/specialty_rh_*_base_metrics.json` | Matching base (no-adapter) scores for Gemma / Qwen 3B / Phi |
| `../teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/vocabulario_14_elegiveis.json` | Class names only |
| [`../teleconsultations/processed/experiments/specialty_pipelines/operational_viability_aggregate.csv`](../teleconsultations/processed/experiments/specialty_pipelines/operational_viability_aggregate.csv) | Latency / resource aggregates |

Per-class CSVs and confusion matrices for the SLM holdout runs remain under `specialty_pipelines/`. Per-class tables for the retained RF baseline are in `tfidf_rf_final/`.

**Intentionally omitted:** `cohort_*.csv`, `*_predictions.csv`, `ANALISE_DE_ERROS.md`, `error_examples.csv`, `error_analysis_summary.json`, `cases_all_pipelines_wrong.csv` (clinical text / case identifiers).

## SLM specialty screening (different n and 19 classes)

Public: `PHASE1_TRIAGEM_INICIAL.md`, `PHASE2_DEEP_DIVE.md`, aggregate CSVs, specialty **distribution** CSVs, `vocabulario_19_especialidades.json`.

**Omitted:** `fixed_samples/**/sample_*_specialty.csv` (`primary_text`).

## Older holdout RF file (not the retained baseline)

`specialty_rh_tfidf_rf_metrics.json` is the earlier text+extracted-code RF run on the **same** split. Its accuracy/macro-F1 (0.722 / 0.607) come from `y_pred_model` (argmax). That run also recorded a confidence-threshold fallback rate that is **not** part of the current methodology. Keep the file as provenance of the older aggregate tables; do not cite it as the current classical baseline.

[`PIPELINES_RESULTADOS_FINAIS.md`](../teleconsultations/processed/experiments/specialty_pipelines/PIPELINES_RESULTADOS_FINAIS.md) still contains that older RF row and a fallback-rate column. Numeric values in that file were not edited. Use `tfidf_rf_final` for the retained RF baseline.

McNemar results in `specialty_pipelines/MCNEMAR_HOLDOUT.md` used the earlier RF predictions. Pairwise tests against the retained TF-IDF-only RF are in `tfidf_rf_final/mcnemar_g2_g4.json`.

## Weights

LoRA adapters, GGUF files, Hugging Face checkpoints, and tokenizer dumps are gitignored and are not part of this snapshot.
