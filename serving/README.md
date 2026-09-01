# Specialty classification serving (Phase 1)

Thin FastAPI application over the existing **Qwen2.5-7B-Instruct GGUF Q4_K_M** stack served by **llama.cpp**.

Portfolio-level overview (problem, results, limitations): see the repository root [`README.md`](../README.md).  
This file is the **detailed serving runbook** (Compose, env vars, errors).

This is a **decision-support** API for Telessaúde specialty suggestion. It does **not** replace professional judgment or perform autonomous clinical routing.

## Architecture

```text
Client
  -> FastAPI (serving/)
  -> validate five clinical fields
  -> build primary_text (same normalize rules as research dataset)
  -> specialty_chat_json_v3 prompt
  -> persistent llama.cpp server (GGUF)
  -> parse/validate JSON specialty
  -> structured response
```

Research training, holdout evaluation, and experimental scripts under `scripts/` / `teleconsultations/` are unchanged.

## Two Docker Compose files (do not confuse)

| File | Purpose |
| --- | --- |
| `docker-compose.slm-benchmark.yml` | **Research / benchmark** — multi-profile llama.cpp servers (ports 8080–8086). Used by evaluation scripts. **Do not change for product serving.** |
| `docker-compose.serving.yml` | **Application serving** — FastAPI (`api`) + single Qwen 7B llama.cpp (`inference`) on an internal Compose network. |

## Privacy warning

Request bodies may contain **PHI / clinical free text**.

The service must **not** log:

- `primary_text`
- individual clinical field contents
- raw prompts
- raw model responses

Logs may include `request_id`, `model_id`, status, `latency_ms`, `abstained`, and error category only.

## Required GGUF artifact

Place the model file at:

```text
models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
```

(`models/` and `*.gguf` are gitignored.) The serving Compose **mounts** this directory; the GGUF is never copied into the API image or committed to Git.

Vocabulary (14 holdout classes): `serving/vocab/vocabulario_14_elegiveis.json`  
(copy of the defended random-holdout vocab — **not** the exploratory 19-class list).

---

## Recommended: Docker Compose serving stack

Internal URL used by FastAPI → llama.cpp:

```text
http://inference:8080
```

(`LLAMA_URL=http://inference:8080`; the client normalizes to `/v1/chat/completions`.)

### 1. Place / download the GGUF

Ensure `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` exists (gitignored).

### 2. Start

```powershell
docker compose -f docker-compose.serving.yml up -d
```

First start builds the API image and may take several minutes while llama.cpp loads the 7B GGUF onto the GPU. The `inference` service is marked healthy only after HTTP `GET /health` returns success (not merely when the TCP port opens); `start_period` allows up to ~4 minutes for model load.

### 3. Health

```powershell
curl -s http://localhost:8000/health
```

Expect `app: "up"`, `model_id: "qwen2.5_7b_q4"`, and `llama_reachable: true` once inference is ready. This check does **not** run a full prediction.

### 4. Predict (synthetic / non-PHI example)

```powershell
curl -s http://localhost:8000/v1/predict `
  -H "Content-Type: application/json" `
  -d "{\"casedescription\": \"Adult with chest pain on exertion and shortness of breath\", \"diagnostichypothesis\": \"Rule out angina\"}"
```

### 5. Stop

```powershell
docker compose -f docker-compose.serving.yml down
```

### Compose ports and GPU

| Service | Host port | Notes |
| --- | --- | --- |
| `api` | **8000** | FastAPI / uvicorn |
| `inference` | *(not published)* | llama.cpp on Compose network only (`expose: 8080`) |

GPU: same NVIDIA setup as the research Qwen7B service (`gpus: all`, `NVIDIA_VISIBLE_DEVICES`, `--n-gpu-layers 99`, `--ctx-size 4096`).

---

## Alternative: local FastAPI + research benchmark llama.cpp

Use when iterating on the API without rebuilding the Compose API image.

### Start llama.cpp (research compose — host port 8084)

```powershell
docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b up -d
```

### Start FastAPI on the host

```powershell
pip install -r requirements-serving.txt

$env:LLAMA_URL = "http://127.0.0.1:8084/completion"
$env:MODEL_ID = "qwen2.5_7b_q4"
$env:INFERENCE_TIMEOUT_S = "120"

uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Stop llama.cpp:

```powershell
docker compose -f docker-compose.slm-benchmark.yml --profile qwen7b down
```

## Environment variables

| Variable | Default (local) | Compose serving | Meaning |
| --- | --- | --- | --- |
| `LLAMA_URL` | `http://127.0.0.1:8084/completion` | `http://inference:8080` | llama.cpp base or `/completion` URL |
| `MODEL_ID` | `qwen2.5_7b_q4` | same | Reported model id |
| `VOCAB_PATH` | `serving/vocab/vocabulario_14_elegiveis.json` | `/app/serving/vocab/vocabulario_14_elegiveis.json` | 14-class JSON list |
| `INFERENCE_TIMEOUT_S` | `120` | `120` | HTTP timeout to llama.cpp |
| `CHAT_MODEL_ID` | `Qwen/Qwen2.5-7B-Instruct` | same | Role shaping for chat template |
| `MAX_TOKENS` | `64` | (default) | Generation budget |
| `TEMPERATURE` | `0.0` | (default) | Sampling temperature |
| `TOP_P` / `TOP_K` | `0.95` / `40` | (default) | Sampling params |

## Example responses

Successful prediction:

```json
{
  "specialty": "Cardiologia",
  "abstained": false,
  "model_id": "qwen2.5_7b_q4",
  "prompt_version": "specialty_chat_json_v3",
  "latency_ms": 340.0
}
```

Model abstention (`{"specialty": ""}` from the prompt protocol):

```json
{
  "specialty": null,
  "abstained": true,
  "model_id": "qwen2.5_7b_q4",
  "prompt_version": "specialty_chat_json_v3",
  "latency_ms": 340.0
}
```

## Error categories (non-exhaustive)

| HTTP | `error_category` | Meaning |
| --- | --- | --- |
| 422 | (FastAPI validation) | Malformed JSON / unexpected fields |
| 400 | `empty_clinical_text` | All fields empty after preprocessing |
| 503 | `llama_unavailable` | Backend unreachable / transport error |
| 504 | `llama_timeout` | Backend timeout |
| 502 | `malformed_output` | Upstream text not a usable specialty JSON |
| 500 | `internal_error` | Unexpected failure (no clinical payload in body) |

Infrastructure failures are **not** converted into clinical abstentions.

## Non-goals

- Multi-model routing, QLoRA, RF serving
- RAG / LangChain / LangGraph
- Training or batch cohort endpoints
- Cloud (AWS/GCP/Azure) or Kubernetes

## Tests

```powershell
python -m unittest tests.test_serving_api -v
```

Serving tests mock llama.cpp HTTP and do not require GPU or GGUF weights.
