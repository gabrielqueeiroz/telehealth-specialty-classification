# Telehealth Medical-Specialty Classification

Graduate research on **medical-specialty classification** from teleconsultation request text. The work compares a classical baseline (TF-IDF + Random Forest), parameter-efficient fine-tuning (QLoRA on small instruction models), and a larger **base** language model served locally as GGUF.

This repository is a **sanitized public snapshot** of the experiment code, configs, and aggregate metrics. The underlying healthcare dataset is private and is not included.

## Overview

Telehealth regulation often requires routing a free-text clinical request to an appropriate medical specialty. This project studies that **recommendation / classification** problem on a private Brazilian teleconsultation corpus.

The retained experimental comparison uses a stratified random holdout (`split_20260529_193236`), **14 eligible specialties**, **350** training cases and **1,315** test cases. Models emit a **structured JSON** specialty label (or an abstention). Evaluation covers predictive metrics and computational cost (latency, fallback rate).

This is **ongoing master's research**, not a production triage system and not a published paper.

## Research question / objective

How well can classical text classification and locally run small language models (with and without QLoRA) recommend a medical specialty from teleconsultation text, under a shared holdout, closed specialty vocabulary, and JSON output contract?

A parallel earlier line of work extracted CIAP-2 codes with SLMs; that protocol is documented as experimental history, not as the retained specialty-holdout ranking.

## Experimental approaches

These were **separate pipelines** on the same holdout, not a single stacked production system.

### Classical ML baseline

TF-IDF on `primary_text` plus CIAP-derived features, `RandomForestClassifier`, confidence threshold and operational fallback (`Sem sugestao` / empty specialty). Holdout runner: `scripts/run_specialty_tfidf_rf_holdout.py`. Older qualification ablations (feature blocks A1–A9, SHAP explanations) live in `teleconsultations/run_modular_scenarios.py` and related scripts; they are **not** the final five-pipeline table.

### Base language-model evaluation

Qwen2.5-7B-Instruct was evaluated **without QLoRA**, as local **GGUF Q4_K_M** inference through llama.cpp (`scripts/eval_specialty_base_gguf_holdout.py`), using prompt version `specialty_chat_json_v3`.

Zero-shot SLM screening (GGUF, structured JSON, multiple samples per case) is documented under `teleconsultations/processed/experiments/slm_benchmark_specialty/`. That screening used a different sample size and class set than the holdout ranking.

### Parameter-efficient fine-tuning

QLoRA (4-bit NF4, Hugging Face Transformers + PEFT) was applied to:

- `google/gemma-2-2b-it`
- `Qwen/Qwen2.5-3B-Instruct`
- `microsoft/Phi-3.5-mini-instruct`

Shared holdout configs: `configs/lora/specialty_random_holdout/`. Training entrypoint: `teleconsultations/train_lora_hf.py`.

**Qwen2.5-7B was not QLoRA fine-tuned.** A config file sits under `configs/lora/` for path convenience; the executed 7B holdout used GGUF base evaluation (`lora_enabled: false` in the metrics artifact).

## Models

Values below are taken from repository configs and result artifacts. Do not treat the 7B row as a QLoRA run.

| Model | Role | Runtime | Adaptation |
|-------|------|---------|------------|
| TF-IDF + Random Forest | Classical baseline | scikit-learn (CPU) | None |
| Gemma-2-2B-IT | SLM | Hugging Face 4-bit | QLoRA r=16, α=32, 2 epochs |
| Phi-3.5-mini-instruct | SLM | Hugging Face 4-bit | QLoRA r=16, α=32, 2 epochs |
| Qwen2.5-3B-Instruct | SLM | Hugging Face 4-bit | QLoRA r=16, α=32, 2 epochs |
| Qwen2.5-7B-Instruct Q4_K_M | Base SLM | llama.cpp GGUF | **None (not QLoRA)** |

QLoRA target modules and other hyperparameters are in `configs/lora/specialty_random_holdout/*.json`. Hardware observed in experiment docs: AMD Ryzen 7 5800H, NVIDIA RTX 3060 Laptop (6 GB), 16 GB RAM.

## Evaluation

On the specialty holdout, scripts report:

- accuracy, macro-F1, weighted-F1
- fallback / abstention rate
- critical-class recall (Cardiologia, Neurologia Adulto, Neurologia Pediátrica)
- latency p50 / p95 where logged
- McNemar tests between pipelines (`scripts/run_mcnemar_specialty_holdout.py`)

SLM outputs follow a JSON object `{"specialty": "<label>"}` or abstention `{"specialty": ""}`. Parsing helpers: `teleconsultations/slm_benchmark_specialty_prompt.py`.

## Results

**Final retained comparison** (same holdout, 14 classes, n=1,315 test). Source: [`pipelines_final_aggregate.csv`](teleconsultations/processed/experiments/specialty_pipelines/pipelines_final_aggregate.csv) and [`PIPELINES_RESULTADOS_FINAIS.md`](teleconsultations/processed/experiments/specialty_pipelines/PIPELINES_RESULTADOS_FINAIS.md).

| Pipeline | Accuracy | Macro-F1 | Fallback rate |
|----------|----------|----------|----------------|
| Qwen2.5-7B-Instruct (base GGUF, no QLoRA) | 0.776 | 0.640 | 0.4% |
| Qwen2.5-3B + QLoRA | 0.741 | 0.626 | 0.5% |
| TF-IDF + Random Forest | 0.722 | 0.607 | 61.7% |
| Gemma-2-2B + QLoRA | 0.697 | 0.612 | 8.5% |
| Phi-3.5-mini + QLoRA | 0.641 | 0.504 | 8.9% |

These figures are copied from versioned aggregate artifacts. They were not recomputed for this public snapshot.

**Qualification-era RF / shadow-mode numbers** (modular Ax scenarios, different class sets and protocols) are **not comparable** to the table above. See [`results/README.md`](results/README.md). Case-level predictions and clinical error excerpts are omitted from this public snapshot.

## Repository structure

```
configs/lora/          Holdout and QLoRA JSON configs
teleconsultations/     Dataset, RF, QLoRA, prompts, inference
scripts/               Experiment runners and analysis
tests/                 Unit tests with synthetic fixtures
docs/                  Methodology (English entry points + Portuguese research notes)
results/               Map of public aggregate artifacts vs private files
data/synthetic/        Synthetic input examples only
```

Docker Compose files start **local llama.cpp servers** for GGUF experiments. They are not a production deployment.

## Reproducing the experiments

Full training and holdout evaluation **cannot be reproduced without the private dataset**. What you can run publicly:

1. Python environment (version **not pinned**; local runs were observed on **3.13.5**).
2. `pip install -r requirements.txt` for the classical / analysis stack.
3. `pip install -r requirements-lora.txt` for Hugging Face QLoRA (PyTorch/transformers/peft/bitsandbytes are unpinned there).
4. Optional: `docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up` after placing GGUF files in `./models/` (gitignored).
5. Unit tests that do not load private CSVs (see `docs/reproducibility.md`).

`requirements.txt` is a freeze of a broader local environment and includes unused packages (including LangChain). Experiment code does not import LangChain.

Expected private inputs are described in [`data/README.md`](data/README.md).

## Data availability / privacy

The teleconsultation dataset is **private healthcare data** and is not distributed. This public snapshot excludes raw requests, patient identifiers, cohort CSVs with clinical text, prediction files with `primary_text`, and error analyses that quote cases.

Synthetic examples in `data/synthetic/` are labeled as such and are not substitutes for the research corpus.

## Experimental history

Earlier work evaluated **TinyLlama and other SLMs** via GGUF / llama.cpp (CIAP-2 extraction and specialty zero-shot screening). TinyLlama did not produce usable structured JSON for specialty classification in the screening protocol.

A qualification pipeline compared TF-IDF + Random Forest feature blocks and SHAP-style explanations. Dense-embedding / SHAP work remains in the code as an exploratory branch; it is **not** the retained holdout ranking.

There is no Raspberry Pi or RAG implementation in this repository. Details: [`docs/experimental-history.md`](docs/experimental-history.md).

## Research status

Ongoing master's research (specialty classification / telehealth). Qualification reports and dissertation drafts are internal. This repository is not a peer-reviewed publication.

## Author / contact

Gabriel Queiroz — [github.com/gabrielqueeiroz](https://github.com/gabrielqueeiroz)

## License

MIT — see [LICENSE](LICENSE).
