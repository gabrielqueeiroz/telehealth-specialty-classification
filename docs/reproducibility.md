# Reproducibility

This project is **research code** for private healthcare experiments. External reproduction of reported holdout metrics is **not** possible without the restricted dataset.

## Environment

| Item | What the repo supports |
|------|-------------------------|
| Python | Not pinned. Local experiment logs observed **3.13.5**. |
| Classical / analysis | `requirements.txt` (pip freeze of a local environment) |
| QLoRA stack | `requirements-lora.txt` (`torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`, `accelerate`, `sentencepiece`) **without version pins** |
| GGUF inference | Docker image `ghcr.io/ggml-org/llama.cpp:server-cuda` via `docker-compose.slm-benchmark.yml` |
| Hardware (documented) | Ryzen 7 5800H, RTX 3060 Laptop 6 GB, 16 GB RAM |

`requirements.txt` includes packages that experiment scripts **do not import** (for example LangChain). Treat it as an environment dump, not as a statement that those libraries are part of the method.

Copy `.env.example` to `.env` only if you run private collection scripts. Never commit `.env`.

## What you can run without private data

From the repository root:

```text
python -m unittest tests.test_specialty_json_parse tests.test_slm_benchmark_specialty_prompt tests.test_dataset_build tests.test_leakage_guard tests.test_inference tests.test_failure_controlled_modules tests.test_prepare_real_dataset_integration tests.test_split_indices tests.test_shadow_metrics_min_package
```

These tests use synthetic or mocked rows. They do not validate reported holdout scores.

Synthetic input examples: `data/synthetic/specialty_examples.json`.

## What you cannot run publicly

Anything that loads `teleconsultations/internal/*.csv`, `data/internal/`, or `cohort_train.csv` / `cohort_test.csv`. That includes QLoRA training, GGUF holdout eval, RF holdout, and SLM screening sample generation.

Placeholders:

```text
python teleconsultations/train_lora_hf.py --config configs/lora/specialty_random_holdout/qwen2.5_3b.json --mode full
python scripts/eval_specialty_base_gguf_holdout.py --model-id qwen2.5_7b_q4
python scripts/run_specialty_tfidf_rf_holdout.py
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
4. Aggregate with `scripts/export_pipelines_final_summary.py` (and related table scripts).

Do not treat this as a one-command pipeline.

## Absolute paths

Some **result JSON** files record local Windows paths from the original machine. Those strings are execution metadata, not required config. Scripts generally resolve the repo root from `__file__`. Override the internal CSV with `TELECONSULTATIONS_INTERNAL_CSV` if needed.
