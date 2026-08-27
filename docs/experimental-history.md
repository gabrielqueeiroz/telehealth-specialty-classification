# Experimental history

The public snapshot documents how the work moved. It does **not** present discarded directions as production experience.

## TinyLlama and GGUF SLM screening

Branch `qualificacao-v1-slm-benchmark` on the **private** research remote (`aps-poc`) holds an earlier SLM benchmark: TinyLlama 1.1B Chat Q4_K_M and other GGUF models served with llama.cpp (see root `docker-compose.yml` and `docker-compose.slm-benchmark.yml`).

Two related tasks appear in artifacts:

1. **CIAP-2 extraction** (`slm_benchmark_v2_stable` protocol) — semantic coding, not the specialty holdout ranking.
2. **Specialty zero-shot JSON screening** (`slm_benchmark_specialty`) — 19-class panels, phase 1/2 sampling. TinyLlama did not produce usable structured specialty JSON in that screening (accuracy/F1 reported as zero in `PHASE1_TRIAGEM_INICIAL.md`).

The research direction then emphasized **local GPU inference** and **QLoRA** on 2B–3.8B instruction models, plus a **7B base GGUF** comparator.

This repository does **not** contain a Raspberry Pi deployment or a RAG / vector-database pipeline. Those topics are not claimed here.

## Qualification RF + explanations

Branch `qualificacao-v1-pipeline` (private remote) and the older root README described modular TF-IDF + Random Forest scenarios (A1, A3, A5, A6, A9), shadow-mode thresholds, and SHAP-based explanations.

That line remains in:

- `teleconsultations/run_modular_scenarios.py`
- `teleconsultations/run_shadow_mode_experiment.py`
- `teleconsultations/run_lora_embedding_rf_experiment.py`

It is **exploratory / qualification** relative to the retained 14-class specialty holdout. Dense embeddings + RF + SHAP were not used as the final dissertation comparison table.

## Retained specialty holdout

The comparison kept for the dissertation results chapter is the five-pipeline table in `teleconsultations/processed/experiments/specialty_pipelines/` (RF vs three QLoRA models vs Qwen2.5-7B **base** GGUF). See `docs/methodology.md`.

Demographics-enriched variants (`configs/lora/specialty_random_holdout_demog/`) exist as additional experiments, not as the headline ranking.

## How to read branches (private research remote only)

The original GitHub repository `gabrielqueeiroz/aps-poc` is **private** and still holds full experimental history, including branches that must not be made public because of healthcare data in Git history.

This public snapshot is an **orphan copy of sanitized files**, not a force-push of that remote.
