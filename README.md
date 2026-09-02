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

## Experimental RAG extension

A **separate** offline pipeline was built and evaluated over **official telehealth guidance** (not historical requests, not the classification holdout). The goal was grounded assistance for structuring teleconsultation requests. This is **not** part of the reported specialty-classification results and does **not** change `/v1/predict`.

**Terminal finding: B — evidence works; the generator is not reliable enough.** Retrieval, evidence packing, and the 4096-token envelope were adequate. llama.cpp JSON Schema constrained decoding produced **18/18** schema-valid structured outputs. Semantic grounding remained unstable (false sufficiency 8/18). The assistive API was therefore **withheld**. `/v1/assist` does not exist.

### RAG architecture

```text
official guidance corpus (3 sources)
  → source governance / allowlist
  → local PDF acquire + parse
  → structure-aware chunk_v1
  → TF-IDF retrieval (supported)
  → two-track acquisition (A: request content; B: criteria/policy)
  → evidence assembly + packing
  → token-aware context selection (real Qwen tokenizer)
  → offline grounded-generation benchmark
       Qwen2.5-7B-Instruct Q4, llama.cpp JSON Schema
  → decision B: do not ship /v1/assist
```

Corpus (unequal authority): Portaria GM/MS nº 10.341/2026 (RATC, **normative**); Manual de Telessaúde — solicitação 2013 (**complementary**); Manual de Telessaúde — telerregulação 2013 (**complementary**). Registry: [`rag/sources/registry.yaml`](rag/sources/registry.yaml).

**Supported / current**

- official-source registry and governance
- three-document general telehealth corpus
- structure-aware chunking
- **TF-IDF** retrieval
- two-track evidence acquisition
- evidence assembly
- exact Qwen token-aware context selection (safety margin 64, output reserve 384, ctx 4096)
- offline grounded-generation benchmark
- llama.cpp JSON Schema constrained decoding (`response_format.type = json_schema`, `strict = true`, schema `compact_issues_v3`)

**Experimental comparisons (not the default)**

- multilingual E5 (`intfloat/multilingual-e5-small`)
- hybrid RRF

**Not implemented / not deployed**

- `POST /v1/assist`
- production RAG assistant
- LangChain / LlamaIndex / LangGraph
- vector database as a product dependency
- specialty-aware retrieval

### Retrieval evaluation (frozen document-style gold, 27 queries)

| System | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| **TF-IDF** | **0.630** | **0.889** | **0.926** | **0.744** |
| E5 | 0.407 | 0.519 | 0.704 | 0.493 |
| Hybrid RRF | 0.593 | 0.815 | 0.815 | 0.691 |

TF-IDF is the supported retriever. E5 and hybrid remain experimental.

### Grounded generation (terminal v4, 18 synthetic scenarios)

JSON Schema constrained decoding solved **structural** reliability. It did **not** solve **semantic** grounding.

| | v3-token | **v4 (terminal)** |
| --- | ---: | ---: |
| `exact_valid` | 3/18 | **18/18** |
| Strict schema | 0.167 | **1.000** |
| Citation-ID validity | — | **18/18** |
| Truncations | — | **0** |
| Expected-observation recall | 0.731 | **0.615** |
| False deficiency on controls | 2/3 | **0/3** |
| False sufficiency | 1/18 | **8/18** |
| Mean completion tokens | 209.7 | **84.8** |
| Mean latency | 24.4 s | **12.4 s** |

v4 used `json_schema` / `strict`, not `json_object`. Post-generation validation remains active.

Representative failure `req-missing-evolution`: relevant request text and Art. 2º evidence were present; packing and the token envelope were valid; the model still returned `sufficient` with empty `issues`. That is a **generation/task** failure, not retrieval or packing.

Offline CLIs (require local PDFs; generation also requires local GGUF + llama.cpp): `python -m rag.eval retrieval --skip-e5`, `python -m rag.eval request-retrieval`, `python -m rag.eval generation --generation-config rag/generation/config_v4.yaml`. Details: [`docs/rag-grounded-generation-quality-audit.md`](docs/rag-grounded-generation-quality-audit.md), [`docs/rag-retrieval-quality-audit.md`](docs/rag-retrieval-quality-audit.md).

## Limitations / responsible use

- Decision-support and research prototype only; not autonomous clinical routing
- Not clinically certified or prospectively validated for deployment
- Human professional remains responsible for specialty decisions
- RAG was evaluated on synthetic request-shaped fixtures over official guidance, **not** on historical teleconsultations
- Constrained decoding does not imply faithful request-quality assessment
- Local serving and generation eval require an external GGUF and a compatible NVIDIA GPU
- The private teleconsultation dataset is not redistributed

## Future work

A later system **may** retrieve specialty-specific official guidance using the specialty the professional **already selected in the workflow**, plus general official guidance. That path has **not** been implemented or evaluated. No specialty-specific documents were added. Classifier output must **not** route current RAG retrieval.

Open question: *Does retrieval conditioned on the specialty explicitly selected by the requesting professional improve acquisition of relevant official guidance?*

Generation reliability (stronger contracts, a different model, or task decomposition) is a separate question. There is no v5 of this experiment.

## Repository structure

```text
configs/lora/          Holdout and QLoRA JSON configs
teleconsultations/     Dataset, RF, QLoRA, prompts, inference
scripts/               Experiment runners and analysis
serving/               FastAPI application layer + serving Dockerfile
rag/                   Official-source RAG library (offline eval; no /v1/assist)
tests/                 Unit tests with synthetic fixtures
docs/                  Methodology, reproducibility, serving and RAG audits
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
6. Unit tests that do not load private CSVs (see [`docs/reproducibility.md`](docs/reproducibility.md)).

Offline RAG unit tests run from Git; retrieval gold eval needs locally imported official PDFs; grounded generation and serving need a local GGUF. Do not claim full end-to-end reproducibility from Git alone.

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
