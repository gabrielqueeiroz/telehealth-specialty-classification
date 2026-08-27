# Telehealth Medical-Specialty Classification

Graduate research on **medical-specialty classification** from teleconsultation request text. This public repository is a sanitized snapshot of the **retained** master's experiment: code, configs, and aggregate metrics. The healthcare dataset is private and is not included.

This is **ongoing master's research**, not a production triage system and not a published paper.

## Current experiment

The comparison kept for the qualification/dissertation uses one stratified random holdout and five pipelines:

```text
Telehealth specialty classification
        |
        +-- TF-IDF + Random Forest baseline
        |
        +-- Base language-model evaluation
        |
        +-- QLoRA-adapted SLM evaluation
        |
        +-- Qwen2.5-7B base GGUF evaluation
        |
        +-- Predictive + computational benchmarking
```

These are **separate pipelines** on the same holdout, not a stacked production system.

| Item | Value | Source |
|------|--------|--------|
| Split | `split_20260529_193236` | holdout configs / `vocabulario_14_elegiveis.json` |
| Cohort | v2-stable: `completed`, `min_label_count=5`, registration ≥ 2025-01-01 | cohort builder / methodology notes |
| Classes | **14** eligible specialties | `vocabulario_14_elegiveis.json` |
| Train / test | **350** / **1,315** | 25 train cases per class (`min_class_n=30`) |
| SLM output | JSON `{"specialty": "<label>"}` or `{"specialty": ""}` | prompt `specialty_chat_json_v3` |

## Pipelines

### TF-IDF + Random Forest

Sparse TF-IDF on `primary_text` and `RandomForestClassifier` with argmax (sklearn `predict()`). Retained artifact: [`tfidf_rf_final/metrics.json`](teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json) (`n_features_ciap=0`, `coverage=1.0`). Runner used to produce that baseline: `scripts/consolidate_tfidf_rf_final_baseline.py`. Config for the matching text-only holdout: `configs/lora/specialty_random_holdout/tfidf_rf_text_only.json`.

### Base language-model evaluation

The 2B–3.8B instruction models were also evaluated **without** adapters on the same holdout (`teleconsultations/processed/experiments/specialty_base_random_holdout/`). Zero-shot GGUF screening with structured JSON (different n and 19 classes) is under `teleconsultations/processed/experiments/slm_benchmark_specialty/` and is **not** the 14-class ranking.

### QLoRA-adapted SLMs

QLoRA (4-bit NF4, Hugging Face Transformers + PEFT) on:

- `google/gemma-2-2b-it`
- `Qwen/Qwen2.5-3B-Instruct`
- `microsoft/Phi-3.5-mini-instruct`

Shared holdout configs: `configs/lora/specialty_random_holdout/`. Training entrypoint: `teleconsultations/train_lora_hf.py`.

### Qwen2.5-7B-Instruct (base GGUF)

Evaluated **without QLoRA**, as local **GGUF Q4_K_M** inference through **llama.cpp** (`scripts/eval_specialty_base_gguf_holdout.py`). Metrics: `specialty_rh_qwen25_7b_base_metrics.json` (`lora_enabled: false`, `backend: gguf_llama_cpp`).

`configs/lora/specialty_random_holdout/qwen2.5_7b.json` is used for dataset paths. It still contains a legacy `"method": "qlora"` field; that field does **not** describe the executed 7B run.

Docker Compose (`docker-compose.slm-benchmark.yml`) starts **local llama.cpp servers** for GGUF experiments. It is not a production deployment.

## Models

| Model | Role | Runtime | Adaptation |
|-------|------|---------|------------|
| TF-IDF + Random Forest | Classical baseline | scikit-learn (CPU) | None |
| Gemma-2-2B-IT | SLM | Hugging Face 4-bit | QLoRA r=16, α=32, 2 epochs |
| Phi-3.5-mini-instruct | SLM | Hugging Face 4-bit | QLoRA r=16, α=32, 2 epochs |
| Qwen2.5-3B-Instruct | SLM | Hugging Face 4-bit | QLoRA r=16, α=32, 2 epochs |
| Qwen2.5-7B-Instruct Q4_K_M | Base SLM | llama.cpp GGUF | **None (not QLoRA)** |

Hardware observed in experiment docs: AMD Ryzen 7 5800H, NVIDIA RTX 3060 Laptop (6 GB), 16 GB RAM.

## Results

Figures are copied from versioned artifacts. They were **not** recomputed for this snapshot. SLM accuracy / macro-F1 come from the original holdout metrics JSON. The Random Forest row is the retained TF-IDF-only argmax baseline (`tfidf_rf_final`), not an earlier CIAP+threshold run.

| Pipeline | Accuracy | Macro-F1 | Source |
|----------|----------|----------|--------|
| TF-IDF + Random Forest | 0.742 | 0.624 | [`tfidf_rf_final/metrics.json`](teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json) |
| Gemma-2-2B + QLoRA | 0.697 | 0.612 | `specialty_rh_gemma2_2b_lora_full_metrics.json` |
| Phi-3.5-mini + QLoRA | 0.641 | 0.504 | `specialty_rh_phi35_mini_lora_full_metrics.json` |
| Qwen2.5-3B + QLoRA | 0.741 | 0.626 | `specialty_rh_qwen25_3b_lora_full_metrics.json` |
| Qwen2.5-7B-Instruct (base GGUF, no QLoRA) | 0.776 | 0.640 | `specialty_rh_qwen25_7b_base_metrics.json` |

Evaluation also logs critical-class recall (Cardiologia, Neurologia Adulto, Neurologia Pediátrica), latency p50/p95 where available, and McNemar tests. See [`results/README.md`](results/README.md) and [`docs/methodology.md`](docs/methodology.md).

Case-level predictions and clinical error excerpts are omitted.

## What this repository does not present as current methodology

Exploratory work that was **not retained** for the current experiment is not part of the public comparison. That includes confidence-threshold fallback routing, dense SLM embeddings + Random Forest, SHAP/XAI tied to that embedding line, modular Ax/shadow qualification pipelines, and older dataset/cohort snapshots.

The private research repository remains the historical archive.

## Repository structure

```text
configs/lora/          Holdout and QLoRA JSON configs
teleconsultations/     Dataset, RF, QLoRA, prompts, inference
scripts/               Experiment runners and analysis
tests/                 Unit tests with synthetic fixtures
docs/                  Methodology and reproducibility
results/               Map of public aggregate artifacts
data/synthetic/        Synthetic input examples only
```

## Reproducing the experiments

Full training and holdout evaluation **cannot be reproduced without the private dataset**. What you can run publicly:

1. Python environment (version **not pinned**; local runs were observed on **3.13.5**).
2. `pip install -r requirements.txt` for the classical / analysis stack.
3. `pip install -r requirements-lora.txt` for Hugging Face QLoRA (PyTorch/transformers/peft/bitsandbytes are unpinned there).
4. Optional: `docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up` after placing GGUF files in `./models/` (gitignored).
5. Unit tests that do not load private CSVs (see `docs/reproducibility.md`).

Expected private inputs: [`data/README.md`](data/README.md).

## Data availability / privacy

The teleconsultation dataset is **private healthcare data** and is not distributed. This snapshot excludes raw requests, patient identifiers, cohort CSVs with clinical text, prediction files with `primary_text`, and error analyses that quote cases.

Synthetic examples in `data/synthetic/` are labeled as such and are not substitutes for the research corpus.

## Research status

Ongoing master's research (specialty classification / telehealth). Qualification reports and dissertation drafts are internal. This repository is not a peer-reviewed publication.

## Author / contact

Gabriel Queiroz — [github.com/gabrielqueeiroz](https://github.com/gabrielqueeiroz)

## License

MIT — see [LICENSE](LICENSE).
