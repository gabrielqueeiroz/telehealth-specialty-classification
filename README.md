# Telehealth Medical-Specialty Classification

Graduate research on **medical-specialty classification** from teleconsultation request text. This public repository is a sanitized snapshot of the **retained** master's experiment: code, configs, and aggregate metrics. The healthcare dataset is private and is not included.

This is **ongoing master's research** and a **decision-support / research prototype**. It is **not** a production triage system, **not** an autonomous clinical router, **not** a clinically certified medical product, and **not** a published paper. A human professional remains in the loop.

## Current experiment

```text
Updated telehealth holdout
    |
    +-- TF-IDF + Random Forest
    |     - primary_text only
    |     - no CIAP feature block
    |     - no fallback
    |
    +-- QLoRA SLMs
    |     - Gemma-2-2B
    |     - Qwen2.5-3B
    |     - Phi-3.5-mini
    |
    +-- Base local model
          - Qwen2.5-7B-Instruct
          - GGUF
          - llama.cpp
          - no LoRA
```

These are **separate pipelines** on the same holdout, not a stacked production system.

Evaluation covers predictive performance and computational/runtime benchmarking where the original holdout logs support it.

| Item | Value | Source |
|------|--------|--------|
| Split | `split_20260529_193236` | holdout configs / `vocabulario_14_elegiveis.json` |
| Cohort | v2-stable: `completed`, `min_label_count=5`, registration ≥ 2025-01-01 | cohort builder / methodology notes |
| Classes | **14** eligible specialties | `vocabulario_14_elegiveis.json` |
| Train / test | **350** / **1,315** | 25 train cases per class (`min_class_n=30`) |
| SLM output | JSON `{"specialty": "<label>"}` or `{"specialty": ""}` | prompt `specialty_chat_json_v3` |

## Pipelines

### TF-IDF + Random Forest

Retained classical baseline: sparse TF-IDF on `primary_text` and `RandomForestClassifier` with argmax (sklearn `predict()`). No CIAP indicator block. Artifact: [`tfidf_rf_final/metrics.json`](teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json) (`n_features_ciap=0`). Runner: `scripts/consolidate_tfidf_rf_final_baseline.py`. Config: `configs/lora/specialty_random_holdout/tfidf_rf_text_only.json`.

The baseline was simplified to a text-only TF-IDF + Random Forest pipeline so that the classical baseline matches the final textual specialty-classification formulation.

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

Figures are copied from versioned artifacts. They were **not** recomputed for this snapshot. SLM accuracy / macro-F1 come from the original holdout metrics JSON. The Random Forest row is the retained text-only baseline (`tfidf_rf_final`).

The public aggregate table was updated after the methodological scope was finalized.

| Pipeline | Accuracy | Macro-F1 | Source |
|----------|----------|----------|--------|
| TF-IDF + Random Forest | 0.742 | 0.624 | [`tfidf_rf_final/metrics.json`](teleconsultations/processed/experiments/specialty_rf_random_holdout/tfidf_rf_final/metrics.json) |
| Gemma-2-2B + QLoRA | 0.697 | 0.612 | `specialty_rh_gemma2_2b_lora_full_metrics.json` |
| Phi-3.5-mini + QLoRA | 0.641 | 0.504 | `specialty_rh_phi35_mini_lora_full_metrics.json` |
| Qwen2.5-3B + QLoRA | 0.741 | 0.626 | `specialty_rh_qwen25_3b_lora_full_metrics.json` |
| Qwen2.5-7B-Instruct (base GGUF, no QLoRA) | 0.776 | 0.640 | `specialty_rh_qwen25_7b_base_metrics.json` |

**Qwen2.5-7B-Instruct (base GGUF)** has the **best aggregate** accuracy in this table. A nominal McNemar test vs the retained text-only TF-IDF + Random Forest was *p* = 0.032; after **Holm** correction, **adjusted *p* = 0.065** — **not** statistically significant. Do **not** claim that 7B significantly outperformed Random Forest after multiple-comparison correction.

Evaluation also logs critical-class recall (Cardiologia, Neurologia Adulto, Neurologia Pediátrica) and latency p50/p95 where the original holdout artifacts recorded them. Pairwise McNemar tests for the retained RF are in `tfidf_rf_final/mcnemar_g2_g4.json`. See [`results/README.md`](results/README.md) and [`docs/methodology.md`](docs/methodology.md).

Case-level predictions and clinical error excerpts are omitted.

## Serving (Phase 1)

The serving milestone exposes **only** the Qwen2.5-7B GGUF path as a thin FastAPI layer over persistent llama.cpp. It does **not** change the holdout methodology or recompute metrics.

```text
Client → FastAPI → validate five clinical fields → primary_text
      → specialty_chat_json_v3 → llama.cpp (internal network)
      → Qwen2.5-7B-Instruct GGUF Q4_K_M → structured API response
```

- **FastAPI** (`serving/`): validation, preprocessing, prompting, parsing
- **llama.cpp**: GPU inference in a separate Compose service
- Only FastAPI is published to the host (`localhost:8000`)
- Inference stays on the internal Compose network (`http://inference:8080`)
- The GGUF is mounted at runtime from `models/` and is **not** stored in Git
- Research multi-model servers remain in `docker-compose.slm-benchmark.yml` (unchanged)

Runbook: [`serving/README.md`](serving/README.md). Architecture rationale: [`docs/serving-architecture-assessment.md`](docs/serving-architecture-assessment.md).

```bash
docker compose -f docker-compose.serving.yml up -d
curl -s http://localhost:8000/health
```

Serving tests mock llama.cpp (`python -m unittest discover -s tests`). GPU end-to-end smoke is optional and requires the external GGUF.

## RAG source registry (official documents)

A **separate** engineering extension (not part of the holdout results) will later assist request preparation from **official** telehealth/referral documents. The Git-reviewed allowlist is [`rag/sources/registry.yaml`](rag/sources/registry.yaml). Supported offline retrieval is **lexical TF-IDF**. Document-style gold (frozen 27 queries) and request-style gold (synthetic serving-shaped scenarios) are separate: `python -m rag.eval retrieval --skip-e5` vs `python -m rag.eval request-retrieval`. Two-track evidence assembly: `python -m rag.eval evidence-assembly`. Evidence packing: `python -m rag.eval packing --token-report`. Context selection (assessment vs generation policy): `python -m rag.eval context-selection --token-report`. `/v1/assist` is **not** implemented. Audits: [`docs/rag-retrieval-quality-audit.md`](docs/rag-retrieval-quality-audit.md), [`docs/rag-request-retrieval-quality-audit.md`](docs/rag-request-retrieval-quality-audit.md), [`docs/rag-evidence-assembly-quality-audit.md`](docs/rag-evidence-assembly-quality-audit.md), [`docs/rag-evidence-packing-quality-audit.md`](docs/rag-evidence-packing-quality-audit.md), [`docs/rag-context-selection-quality-audit.md`](docs/rag-context-selection-quality-audit.md).


## Repository structure

```text
configs/lora/          Holdout and QLoRA JSON configs
teleconsultations/     Dataset, RF, QLoRA, prompts, inference
scripts/               Experiment runners and analysis
serving/               FastAPI application layer + serving Dockerfile
rag/                   Official-source registry, parse, chunking, offline retrieval
tests/                 Unit tests with synthetic fixtures
docs/                  Methodology, reproducibility, serving and RAG notes
results/               Map of public aggregate artifacts
data/synthetic/        Synthetic input examples only
models/                Local GGUF weights (gitignored)
```

## Reproducing the experiments

Full training and holdout evaluation **cannot be reproduced without the private dataset**. What you can run publicly:

1. Python environment (version **not pinned**; local runs were observed on **3.13.5**).
2. `pip install -r requirements.txt` for the classical / analysis stack.
3. `pip install -r requirements-lora.txt` for Hugging Face QLoRA (PyTorch/transformers/peft/bitsandbytes are unpinned there).
4. Optional research servers: `docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up` after placing GGUF files in `./models/` (gitignored).
5. Optional serving prototype: `pip install -r requirements-serving.txt` then `docker compose -f docker-compose.serving.yml up -d`.
6. Unit tests that do not load private CSVs (see `docs/reproducibility.md`).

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
