# Reproducibility

This project is **research code** for private healthcare experiments. External reproduction of reported holdout metrics is **not** possible without the restricted dataset.

## Environment

| Item | What the repo supports |
|------|-------------------------|
| Python | Not pinned. Local experiment logs observed **3.13.5**. |
| Classical / analysis | `requirements.txt` (pip freeze of a local environment) |
| QLoRA stack | `requirements-lora.txt` (`torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`, `accelerate`, `sentencepiece`) **without version pins** |
| GGUF inference | Docker image `ghcr.io/ggml-org/llama.cpp:server-cuda` via `docker-compose.slm-benchmark.yml` (research) or `docker-compose.serving.yml` (FastAPI + Qwen 7B) |
| Serving API | `requirements-serving.txt` (FastAPI / uvicorn; tests mock llama.cpp) |
| RAG (registry + local PDF import + chunking + lexical eval) | `requirements-rag.txt` (`PyYAML`, `pypdf`, `numpy`) |
| RAG embeddings (local E5 index) | `requirements-rag-embeddings.txt` (`sentence-transformers`; **not** serving) |
| Hardware (documented) | Ryzen 7 5800H, RTX 3060 Laptop 6 GB, 16 GB RAM |

Copy `.env.example` to `.env` only if you run private collection scripts. Never commit `.env`.

## What you can run without private data

From the repository root:

```text
python -m unittest discover -s tests -p "test_*.py"
docker compose -f docker-compose.serving.yml config
```

These tests use synthetic or mocked rows. They do not validate reported holdout scores. Serving API tests mock llama.cpp and do not require GPU or GGUF weights. RAG tests load local YAML and synthetic PDFs only (no HTTP). Retrieval unit tests mock embedding vectors and do not download E5. Registry validation: `python -m rag.sources`. Local import: `python -m rag.acquire --document-id <id> --file <local.pdf>` (official PDFs are not stored in Git). Structure-aware chunks: `python -m rag.chunk --all` (writes gitignored JSONL under `rag/parsed/`). Supported retrieve: `python -m rag.retrieve "…"` (lexical TF-IDF). Offline E5 index (after `pip install -r requirements-rag-embeddings.txt`): `python -m rag.index build` — first run may download `intfloat/multilingual-e5-small` from Hugging Face into the local cache. Gold eval: `python -m rag.eval retrieval --skip-e5` (document-style, frozen). Request-style: `python -m rag.eval request-retrieval`. Evidence assembly: `python -m rag.eval evidence-assembly`. Evidence packing: `python -m rag.eval packing --token-report` (optional exact Qwen token counts via local `tokenizer.json`; `requirements-rag-packing-eval.txt` is not a serving dependency). Context selection: `python -m rag.eval context-selection --token-report`. Parsing, chunking, and retrieval quality: `docs/rag-parsing-quality-audit.md`, `docs/rag-chunking-quality-audit.md`, `docs/rag-retrieval-quality-audit.md`, `docs/rag-request-retrieval-quality-audit.md`, `docs/rag-evidence-assembly-quality-audit.md`, `docs/rag-evidence-packing-quality-audit.md`, `docs/rag-context-selection-quality-audit.md`. `/v1/assist` is not implemented.

Optional application stack (requires a local gitignored GGUF under `./models/` and an NVIDIA GPU):

```text
pip install -r requirements-serving.txt
docker compose -f docker-compose.serving.yml up -d
```

That Compose file is a research prototype, not a production deployment.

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
