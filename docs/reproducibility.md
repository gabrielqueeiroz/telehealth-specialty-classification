# Reproducibility

This project is **research code** for private healthcare experiments. External reproduction of reported holdout metrics is **not** possible without the restricted dataset. The offline RAG experiment is also **not** fully reproducible from Git alone: official PDFs, GGUF weights, and GPU runtime are local assets.

Do not claim end-to-end reproduction of classification holdout scores or of the frozen v4 generation metrics from a clone of this repository.

## Environment

| Item | What the repo supports |
|------|-------------------------|
| Python | Not pinned. Local experiment logs observed **3.13.5**. |
| Classical / analysis | `requirements.txt` (pip freeze of a local environment) |
| QLoRA stack | `requirements-lora.txt` (`torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`, `accelerate`, `sentencepiece`) **without version pins** |
| GGUF inference | Docker image `ghcr.io/ggml-org/llama.cpp:server-cuda` via `docker-compose.slm-benchmark.yml` (research) or `docker-compose.serving.yml` (FastAPI + Qwen 7B) |
| Serving API | `requirements-serving.txt` (FastAPI / uvicorn; tests mock llama.cpp) |
| RAG (registry, local PDF import, chunking, lexical TF-IDF) | `requirements-rag.txt` (`PyYAML`, `pypdf`, `numpy`) |
| RAG embeddings (experimental E5 only) | `requirements-rag-embeddings.txt` (`sentence-transformers`; **not** serving) |
| RAG packing/generation token counts | `requirements-rag-packing-eval.txt` (`tokenizers`; **not** serving) |
| Hardware (documented) | Ryzen 7 5800H, RTX 3060 Laptop 6 GB, 16 GB RAM |

Copy `.env.example` to `.env` only if you run private collection scripts. Never commit `.env`.

LangChain is not a dependency. `sentence-transformers` is isolated to experimental E5 evaluation.

## What the public repository alone can run

From the repository root:

```text
python -m unittest discover -s tests -p "test_*.py"
python -m rag.sources
docker compose -f docker-compose.serving.yml config
```

| Layer | Command / artifact | Needs from Git only? |
| --- | --- | --- |
| 1. Ordinary unit/integration tests | `python -m unittest discover -s tests -p "test_*.py"` | **Yes.** Synthetic fixtures and mocks. Serving tests mock llama.cpp. RAG tests use local YAML and synthetic PDFs. No GPU, no GGUF, no official PDFs, no E5 download. |
| 2. Source registry validation | `python -m rag.sources` | **Yes.** Allowlist only. |
| 3. Retrieval / packing / generation **code** | `rag/` library + tests above | **Yes.** Does not prove frozen gold metrics. |
| 4. Retrieval/packing gold eval on the three-document corpus | `python -m rag.eval retrieval --skip-e5`, `request-retrieval`, `evidence-assembly`, `packing`, `context-selection`, `token-budget` | **No.** Requires locally acquired official PDFs → `python -m rag.acquire` then `python -m rag.chunk --all` (gitignored `rag/raw/`, `rag/parsed/`). |
| 5. Experimental E5 / hybrid eval | `pip install -r requirements-rag-embeddings.txt`; `python -m rag.index build`; `python -m rag.eval retrieval` | **No.** Isolated embedding extra; first index build may download `intfloat/multilingual-e5-small` into the local HF cache. Not a serving dependency. |
| 6. Grounded generation eval | `python -m rag.eval generation --generation-config rag/generation/config_v4.yaml --output tmp/generation_eval.json` | **No.** Local Qwen2.5-7B-Instruct Q4 GGUF, compatible NVIDIA environment, llama.cpp, and the parsed official corpus. Not an HTTP product route. |
| 7. Serving prototype | `docker compose -f docker-compose.serving.yml up -d` | **No.** Local GGUF under `./models/` and NVIDIA Container Toolkit. Research prototype, not production. |

Supported retrieve (after local chunking): `python -m rag.retrieve "…"` (lexical TF-IDF). Experimental: `--method e5` or `--method hybrid`.

Optional exact Qwen token counts for packing/selection: local `tokenizer.json` via `requirements-rag-packing-eval.txt`.

Frozen metrics and audits: `docs/rag-parsing-quality-audit.md`, `docs/rag-chunking-quality-audit.md`, `docs/rag-retrieval-quality-audit.md`, `docs/rag-request-retrieval-quality-audit.md`, `docs/rag-evidence-assembly-quality-audit.md`, `docs/rag-evidence-packing-quality-audit.md`, `docs/rag-context-selection-quality-audit.md`, `docs/rag-grounded-generation-quality-audit.md`.

`POST /v1/assist` is not implemented. Do not rerun GPU generation merely to reproduce already frozen v4 numbers.

Optional application stack:

```text
pip install -r requirements-serving.txt
docker compose -f docker-compose.serving.yml up -d
```

Synthetic input examples: `data/synthetic/specialty_examples.json`.

## What you cannot run publicly

Anything that loads `teleconsultations/internal/*.csv`, `data/internal/`, or `cohort_train.csv` / `cohort_test.csv`. That includes QLoRA training, GGUF holdout eval, RF holdout, and SLM screening sample generation.

Placeholders:

```text
python teleconsultations/train_lora_hf.py --config configs/lora/specialty_random_holdout/qwen2.5_3b.json --mode full
python scripts/eval_specialty_base_gguf_holdout.py --model-id qwen2.5_7b_q4
python scripts/consolidate_tfidf_rf_final_baseline.py
```

QLoRA needs a Hugging Face login for gated models (Gemma) and a CUDA GPU in the original setup. GGUF eval needs the matching Docker profile and a local `.gguf` under `./models/` (gitignored).

Download helper (writes only to `./models/` by default):

```text
.\scripts\download_slm_benchmark_models.ps1
```

Optional mirror directory: set `SLM_MODELS_DIR`. Docker Compose mounts `./models` into llama.cpp; it does not deploy a service to production.

## Execution order (private data)

Documented in Portuguese runbooks and `docs/PROTOCOLO_BENCHMARK_SLM_ESPECIALIDADE.md`. Conceptual order:

1. Build or refresh the internal extract (private).
2. Build the stratified holdout (`scripts/build_cohort_random_holdout.py`).
3. Train / eval each pipeline with the JSON configs under `configs/lora/specialty_random_holdout/`.
4. The retained TF-IDF + RF baseline is `scripts/consolidate_tfidf_rf_final_baseline.py` → `specialty_rf_random_holdout/tfidf_rf_final/`.

Do not treat this as a one-command pipeline.

## Absolute paths

Some **result JSON** files record local Windows paths from the original machine. Those strings are execution metadata, not required config. Scripts generally resolve the repo root from `__file__`. Override the internal CSV with `TELECONSULTATIONS_INTERNAL_CSV` if needed.
