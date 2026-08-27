# Methodology

This note describes the **retained specialty-classification experiment** as implemented in this repository. If Portuguese notes under `docs/` disagree with configs or metrics JSON, **code and result artifacts win**.

## Task

Given teleconsultation request text (`primary_text`), predict **one** medical specialty from a closed 14-class vocabulary.

Typical construction of `primary_text` (see `teleconsultations/dataset.py`): concatenation of clinical text fields (`doubts`, `casedescription`, `clinicalexam`, `diagnostichypothesis`, `medicalprescription`) after light normalization.

Output contract for SLM pipelines: JSON `{"specialty": "<label>"}` or empty specialty `{"specialty": ""}` (`specialty_chat_json_v3` in `teleconsultations/slm_benchmark_specialty_prompt.py`). Empty JSON specialty is an abstention in the generation contract, not a calibrated confidence-threshold fallback.

The private dataset is a Brazilian telehealth service extract. It is not in this public snapshot.

## Holdout

| Item | Value | Source |
|------|--------|--------|
| Split id | `split_20260529_193236` | configs + result JSON |
| Validation | Stratified random holdout by specialty | `scripts/build_cohort_random_holdout.py` |
| Train / test | 350 / 1,315 | result artifacts (`n_train`, `n_eval`) |
| Classes | 14 eligible specialties | `vocabulario_14_elegiveis.json` |
| Eligibility | v2-stable cohort: `completed`, `min_label_count=5`, registration from 2025-01-01; rare classes dropped | cohort builder / split metadata |
| Train sampling | 25 cases per eligible class, `min_class_n=30` | `PIPELINES_RESULTADOS_FINAIS.md` / `tfidf_rf_final/experiment_config.json` |

Critical classes for recall: Cardiologia, Neurologia Adulto, Neurologia Pediátrica.

## Pipelines

### 1. TF-IDF + Random Forest

Supervised classifier on sparse TF-IDF of `primary_text` only. Decision is argmax (`coverage=1.0`). Canonical public artifact: `teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/`.

The retained baseline was simplified to a text-only TF-IDF + Random Forest pipeline so that the classical baseline reflects the final textual specialty-classification formulation. An earlier iteration concatenated regex-extracted CIAP indicator features; that configuration is provenance-only (`specialty_rh_tfidf_rf_metrics.json`) and is not the current baseline.

Hyperparameters recorded in `tfidf_rf_final/experiment_config.json`: TF-IDF ngram (1,2), `max_features=20000`, `min_df=2`, `sublinear_tf=True` (5,292 features after fit); Random Forest 300 trees, `class_weight=balanced_subsample`, `random_state=42`.

### 2. Base SLM evaluation

The same holdout was used to score instruction models **without** QLoRA adapters (`specialty_base_random_holdout/`). Qwen2.5-7B used GGUF / llama.cpp; Gemma-2-2B, Qwen2.5-3B, and Phi-3.5-mini used Hugging Face 4-bit generation.

### 3. QLoRA (Hugging Face)

Models: Gemma-2-2B-IT, Qwen2.5-3B-Instruct, Phi-3.5-mini-instruct.

Documented training method in `configs/lora/specialty_random_holdout/`: QLoRA, `load_in_4bit`, NF4, double quant, compute dtype float16, LoRA r=16, alpha=32, dropout=0.05, 2 epochs, seed 42, max sequence length 1024. Entrypoint: `teleconsultations/train_lora_hf.py`.

Phi uses different `target_modules` (including `gate_up_proj`) than Qwen/Gemma.

### 4. Qwen2.5-7B base (GGUF)

Evaluated with `scripts/eval_specialty_base_gguf_holdout.py` against llama.cpp chat completions. Metrics artifact: `specialty_rh_qwen25_7b_base_metrics.json` with `lora_enabled: false` and `backend: gguf_llama_cpp`.

**Naming inconsistency (not changed):** `configs/lora/specialty_random_holdout/qwen2.5_7b.json` contains `"method": "qlora"` and an experiment id ending in `_lora`, but the **executed** 7B holdout is base GGUF. Do not describe 7B as QLoRA-fine-tuned.

## Zero-shot SLM screening (not the 14-class ranking)

`scripts/run_slm_benchmark_specialty.py` + `docker-compose.slm-benchmark.yml`:

- Phase 1: 120 cases, 5 runs, temperature 0.2 (screening).
- Phase 2: 50 cases, 10 runs, temperature 0.7 (deep dive).

Class set was 19 specialties. Aggregate tables are public; **fixed sample CSVs with clinical text are not**.

## Metrics

Holdout aggregation: accuracy, macro-F1, weighted-F1, critical_recall_macro, latency p50/p95 when logged. Pairwise tests against the retained text-only RF: `tfidf_rf_final/mcnemar_g2_g4.json`. The original five-pipeline McNemar file (`mcnemar_holdout_results.json`) compared SLMs with an earlier CIAP-augmented RF and is kept as provenance.

Public aggregate presentation files (`PIPELINES_RESULTADOS_FINAIS.md`, `pipelines_final_aggregate.csv`) were updated after the methodological scope was finalized. Underlying experiment JSON values were not recomputed.

No metrics were recomputed for the public snapshot.
