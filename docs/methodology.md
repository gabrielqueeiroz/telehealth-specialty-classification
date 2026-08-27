# Methodology

This note describes the **retained specialty-classification experiment** as implemented in this repository. Portuguese dissertation reports under `docs/` remain the longer research write-up; if they disagree with configs or metrics JSON, **code and result artifacts win**.

## Task

Given teleconsultation request text (`primary_text`), predict **one** medical specialty from a closed vocabulary, or abstain.

Typical construction of `primary_text` (see `teleconsultations/dataset.py`): concatenation of clinical text fields (`doubts`, `casedescription`, `clinicalexam`, `diagnostichypothesis`, `medicalprescription`) after light normalization.

Output contract for SLM pipelines: JSON `{"specialty": "<label>"}` or abstention `{"specialty": ""}` (`specialty_chat_json_v3` in `teleconsultations/slm_benchmark_specialty_prompt.py`).

The private dataset is a Brazilian telehealth service extract. It is not in this public snapshot.

## Holdout used for the final comparison

| Item | Value | Source |
|------|--------|--------|
| Split id | `split_20260529_193236` | configs + `PIPELINES_RESULTADOS_FINAIS.md` |
| Validation | Stratified random holdout by specialty | same |
| Train / test | 350 / 1,315 | same |
| Classes | 14 eligible specialties | `vocabulario_14_elegiveis.json` |
| Eligibility (documented) | v2-stable cohort: `completed`, `min_label_count=5`, registration from 2025-01-01; rare classes dropped | methodology docs / cohort builder |

Critical classes for recall: Cardiologia, Neurologia Adulto, Neurologia Pediátrica.

## Pipelines

### 1. TF-IDF + Random Forest

Supervised classifier on text (and CIAP features in the final holdout config). Confidence threshold produces operational fallback. Holdout config: `configs/lora/specialty_random_holdout/` RF JSON files; runner: `scripts/run_specialty_tfidf_rf_holdout.py`.

Older **modular Ax** scenarios (`teleconsultations/run_modular_scenarios.py`) isolate text / ontology / context / fallback. Those metrics are a **qualification-era** snapshot with a different n and class count (see `modular_scenarios_summary.json`). They must not be mixed with the 14-class holdout table.

### 2. QLoRA (Hugging Face)

Models: Gemma-2-2B-IT, Qwen2.5-3B-Instruct, Phi-3.5-mini-instruct.

Documented training method in configs: QLoRA, `load_in_4bit`, NF4, double quant, compute dtype float16, LoRA r=16, alpha=32, dropout=0.05, 2 epochs, seed 42, max sequence length 1024. Entrypoint: `teleconsultations/train_lora_hf.py`.

Phi uses different `target_modules` (including `gate_up_proj`) than Qwen/Gemma, matching the published Phi architecture.

### 3. Qwen2.5-7B base (GGUF)

Evaluated with `scripts/eval_specialty_base_gguf_holdout.py` against llama.cpp chat completions. Metrics artifact: `specialty_rh_qwen25_7b_base_metrics.json` with `lora_enabled: false` and `backend: gguf_llama_cpp`.

**Naming inconsistency (not changed):** `configs/lora/specialty_random_holdout/qwen2.5_7b.json` contains `"method": "qlora"` and an experiment id ending in `_lora`, but the **executed** 7B holdout is base GGUF. Do not describe 7B as QLoRA-fine-tuned.

## Zero-shot SLM screening (not the holdout ranking)

`scripts/run_slm_benchmark_specialty.py` + `docker-compose.slm-benchmark.yml`:

- Phase 1: 120 cases, 5 runs, temperature 0.2 (screening).
- Phase 2: 50 cases, 10 runs, temperature 0.7 (deep dive).

Class set was 19 specialties. TinyLlama failed the JSON contract in phase 1. Aggregate tables are public; **fixed sample CSVs with clinical text are not**.

## Metrics

Holdout aggregation: accuracy, macro-F1, weighted-F1, fallback_rate, critical_recall_macro, latency p50/p95 when logged. Pairwise tests: `scripts/run_mcnemar_specialty_holdout.py`.

No metrics were recomputed for the public snapshot.

## What was not retained as the main result

- SHAP / dense-embedding Random Forest explainability (`run_lora_embedding_rf_experiment.py`) — exploratory.
- CIAP-2 SLM extraction benchmark (`slm_benchmark_v2_stable`) — different task.
- Shadow-mode qualification metrics with very high fallback (see `shadow_mode_metrics.json`) — different protocol; do not cite as the final specialty ranking.
