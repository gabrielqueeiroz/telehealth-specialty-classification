# Serving Architecture Assessment

**Status:** Phase-1 FastAPI + llama.cpp serving was implemented following the recommendation below (`serving/`, `docker-compose.serving.yml`). This document remains the architecture rationale.  
**Scope:** medical specialty classification inference already present in this repository.  
**Constraint:** preserve research methodology and experimental results; do not redesign research pipelines; do not invent capabilities that do not exist in code today.

---

## 1. Executive summary

This repository is a **research / experiment codebase** with runnable inference embedded in scripts and Docker-based `llama.cpp` servers. There is **no FastAPI (or other Python HTTP application) layer** today.

Three inference families are actually used in the final specialty holdout work:

| Family | Runtime | How it runs today | Production-serving readiness |
| --- | --- | --- | --- |
| TF-IDF + Random Forest | scikit-learn (CPU) | Fit/predict inside experiment scripts; optional `joblib` cache only in latency benchmark | Medium — logic exists, **no canonical exported artifact** from the research RF pipeline |
| Qwen2.5-7B base (GGUF) | **llama.cpp server** (HTTP OpenAI-compat) | Docker Compose profile + `call_llama_cpp_chat` | **Highest** — persistent server + modular prompt/parse already exist |
| Compact SLMs + QLoRA | Hugging Face + PEFT (GPU, NF4) | Load base + adapter in process; `model.generate` | Lower — heavy, adapters gitignored, tightly coupled to eval scripts |

**Recommended first production-like serving implementation:**  
**Qwen2.5-7B-Instruct GGUF Q4_K_M via existing llama.cpp server, with FastAPI as a thin application layer** (architecture **D + A** below).

---

## 2. Current-state architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ Research / experiment layer (scripts/, teleconsultations/)               │
│  - cohort build, train, holdout eval, latency, McNemar, exports          │
└───────────────┬───────────────────────────────┬──────────────────────────┘
                │                               │
                ▼                               ▼
┌───────────────────────────────┐   ┌──────────────────────────────────────┐
│ sklearn RF path               │   │ SLM path                             │
│ TfidfVectorizer + RF          │   │ Prompt: specialty_chat_json_v3       │
│ (fit in-script; rare joblib)  │   │ Client: requests → llama.cpp         │
│ OR HF+PEFT generate() in-proc │   │   /v1/chat/completions               │
└───────────────────────────────┘   │ Server: docker-compose profiles      │
                                    │   (one GGUF model per container)     │
                                    └──────────────────────────────────────┘

No FastAPI / Flask / uvicorn application exists in the repo today.
```

### 2.1 Top-level layout (relevant)

| Path | Role |
| --- | --- |
| `teleconsultations/` | Dataset build, preprocessing, prompt helpers, training/eval modules |
| `scripts/` | Runnable experiment drivers (RF holdout, GGUF eval, LoRA eval, latency, etc.) |
| `configs/lora/` | Holdout / LoRA JSON configs |
| `docker-compose.slm-benchmark.yml` | **Active** llama.cpp CUDA server profiles (one model at a time) |
| `docker-compose.yml` + `service-slm/` | Legacy TinyLlama `llama-server` image; `main.py` is an **empty stub** (0 bytes) |
| `service-classification/` | Early placeholder only: empty `model_api.py` (0 bytes) + generic Dockerfile (`CMD ["python", "seu_script_principal.py"]`) — **not a working API** |
| `models/` | GGUF weights (gitignored; may exist locally) |
| `teleconsultations/processed/experiments/` | Metrics, predictions, latency caches, LoRA metadata |
| `tests/` | Unit tests (prompt, threshold helper, dataset) — not an API test suite |
| `presentation/`, `docs/` | Qualification narrative / methodology docs |

---

## 3. Inference pipelines present and runnable

### 3.1 TF-IDF + Random Forest (final baseline)

**Where defined / invoked**

- Holdout training + predict: `scripts/run_specialty_tfidf_rf_holdout.py`, `scripts/consolidate_tfidf_rf_final_baseline.py`, `scripts/run_specialty_tfidf_rf_text_only_ablation.py`, `scripts/run_specialty_tfidf_rf_no_fallback.py`
- Latency runner with in-process reconstruct + cache: `scripts/benchmark_final_latency.py` → class `RfRunner`
- Older shadow / modular experiments: `teleconsultations/run_shadow_mode_experiment.py`, `teleconsultations/run_modular_scenarios.py`

**How artifacts load**

- Canonical research path: **train in the same process** (`TfidfVectorizer.fit_transform` + `RandomForestClassifier.fit`) on `cohort_train.csv`; no `.pkl` export identified in the TF-IDF methodology doc (`docs/pipeline_tfidf_rf_metodologia.md` § “Modelo serializado (.pkl) — não identificado”).
- Latency path only: `joblib.load` of `{"vec","clf","le"}` from  
  `teleconsultations/processed/experiments/specialty_latency_final_20260818/_cache/tfidf_rf_reconstructed.joblib`  
  (`scripts/benchmark_final_latency.py::RfRunner.load`).

**How inference is invoked**

- `clf.predict(x)` / `clf.predict_proba(x)` after `vec.transform([text])`.
- Optional multi-suggestion policy: `teleconsultations/inference.py::suggest_labels_with_threshold` (threshold / fallback / top-k). **This module does not load models or call SLMs.**

**Runtime:** scikit-learn, CPU. Fast (~53 ms p50 in manuscript latency characterization).

**Runnable today?** Yes, as experiment scripts given cohort CSVs. **Not** as a ready-made loadable production package unless the latency `joblib` cache (or a new export step) is treated as the artifact.

---

### 3.2 Qwen2.5-7B base (GGUF / llama.cpp) — final “base SLM”

**Where defined / invoked**

- Holdout eval: `scripts/eval_specialty_base_gguf_holdout.py`
- Specialty benchmark driver: `scripts/run_slm_benchmark_specialty.py`
- Latency: `scripts/benchmark_final_latency.py` → class `GgufRunner` + `ensure_gguf_server`
- Prompt/HTTP client: `teleconsultations/slm_benchmark_specialty_prompt.py`
- Model registry: `teleconsultations/slm_benchmark_specialty_config.json` (`id: qwen2.5_7b_q4`, port **8084**)

**How artifacts load**

- Weights: `models/Qwen2.5-7B-Instruct-Q4_K_M.gguf` (gitignored; downloaded separately).
- Server: Docker Compose service `qwen7b` in `docker-compose.slm-benchmark.yml`  
  image `ghcr.io/ggml-org/llama.cpp:server-cuda`, mounts `./models:/models`, `--n-gpu-layers 99`, `--ctx-size 4096`.

**How inference is invoked**

1. Build messages: `build_chat_messages(primary_text=..., specialty_list=..., prompt_version=specialty_chat_json_v3)`
2. HTTP POST: `call_llama_cpp_chat(...)` → converts `.../completion` to `.../v1/chat/completions`
3. Parse: `extract_json_object` / `coerce_specialty_field` / label match → specialty or `"Sem sugestao"`  
   (see `scripts/eval_specialty_base_gguf_holdout.py::_predict`)

**Runtime:** llama.cpp **server mode** (not in-process `llama-cpp-python` bindings for the specialty path). Client uses `requests`.

**Runnable today?** Yes, if Docker + GGUF + GPU are available. Compose comments and config note **one model profile at a time** on a 6 GB GPU.

---

### 3.3 Compact SLMs + QLoRA (Gemma-2-2B, Qwen2.5-3B, Phi-3.5-mini)

**Where defined / invoked**

- Training / generative eval: `teleconsultations/train_lora_hf.py` (`_load_model_tokenizer`, `PeftModel.from_pretrained`, `model.generate`)
- Downstream eval script: `scripts/run_qwen_specialty_downstream_eval.py` (`_run_inference`)
- Latency runners for LoRA pipelines: `scripts/benchmark_final_latency.py`, `scripts/benchmark_gemma_eos_corrected_latency.py`
- Manual batch: `teleconsultations/manual_lora_batch_inference.py`

**How artifacts load**

- Base model from Hugging Face id in config JSON under `configs/lora/...`
- Adapter directory: `{experiment_id}_full/adapter` (PEFT); **`**/adapter/` is gitignored** — adapters are local artifacts, not checked into git.
- On a machine that already ran training, adapters may still be present under e.g. `teleconsultations/processed/experiments/specialty_lora_random_holdout/<experiment_id>_full/adapter/` (`adapter_model.safetensors`, `adapter_config.json`). A **clean clone** will not include them.
- Metadata JSON exists under `teleconsultations/processed/experiments/specialty_lora_random_holdout/` (paths/metrics); weights themselves are not a portable repo deliverable.

**How inference is invoked**

- In-process: tokenize prompt → `model.generate(**inputs, **gen_kwargs)` → decode → extract specialty label.

**Runtime:** Hugging Face Transformers + PEFT + BitsAndBytes (4-bit NF4), CUDA. Distinct from llama.cpp; latency characterization treats them as a different stack.

**Runnable today?** Only on a machine that still has adapters + HF cache + GPU. **Not portable from a clean clone** without re-training or restoring ignored adapters.

---

### 3.4 Other / non-production candidates

| Pipeline | Notes |
| --- | --- |
| SLM specialty **benchmark** (many GGUFs: TinyLlama, Mistral, Llama-3.2, …) | Runnable via Compose profiles + `run_slm_benchmark_specialty.py`; exploratory, not the defended final five |
| CIAP SLM benchmark (`run_slm_benchmark_v2_stable.py`) | Different task (CIAP), legacy `_call_llama_cpp` against `/completion` |
| LoRA embeddings → RF + SHAP (`run_lora_embedding_rf_experiment.py`) | Experimental; obsolete relative to qualification pipelines |
| Shadow mode TF-IDF/CIAP RF | Decision-support simulation with thresholds; not the final “text-only RF” package |
| Legacy `docker-compose.yml` / `service-slm` | TinyLlama-only server build; superseded by `docker-compose.slm-benchmark.yml` for specialty work |

---

## 4. `primary_text` and model inputs

### 4.1 Construction (dataset)

Canonical construction lives in `teleconsultations/dataset.py`:

- `default_text_columns()` →  
  `doubts`, `casedescription`, `clinicalexam`, `diagnostichypothesis`, `medicalprescription`
- `build_classification_table()` concatenates present columns via  
  `normalize_clinical_text(...)` and stores column `primary_text`.

Normalization (`teleconsultations/preprocessing/codes.py::normalize_clinical_text`):

- join non-empty parts with spaces  
- replace en-dash → hyphen  
- collapse whitespace  
- **uppercase** + strip  

**Methodological note (already flagged in qualification materials):** manuscript §3.2.1 Portuguese field names vs code English column names / §1.4 list — serving must **pin one contract** (recommend: same five English columns as `default_text_columns()`, documented as the operational mapping of §3.2.1).

### 4.2 Optional demographic augmentation

`teleconsultations/preprocessing/demographics.py::augment_primary_text_for_slm` builds `primary_text_slm` (age/sex prefix). Used in demography ablation experiments — **not** the default final GGUF/RF text-only path unless explicitly configured.

### 4.3 LLM prompt input

For specialty SLMs (JSON v3):

- System: closed specialty list + JSON rules (`build_system_content`)
- User: `"Texto clinico:\n" + cap_clinical_text(primary_text)` (`build_user_content`, default cap 8000 chars)
- Gemma special case: no system role — instructions folded into user (`model_id_disallows_system_role`)

Holdout vocabulary for the **final 14-class** cohort:  
`teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/vocabulario_14_elegiveis.json`  

Benchmark screening still uses **19** specialties (`vocabulario_19_especialidades.json`). Serving must not silently mix these.

### 4.4 RF input

- Feature: TF-IDF over `primary_text` string (final text-only baseline).  
- Some scripts also extract CIAP features from text (`code_dict`); the **final defended RF** is text-only TF-IDF (see consolidate / latency runners).

---

## 5. Runtimes involved

| Runtime | Used for | Mechanism in repo |
| --- | --- | --- |
| **scikit-learn** | TF-IDF + RF | In-process fit/predict; optional `joblib` |
| **llama.cpp server** | GGUF base SLMs (incl. Qwen 7B) | Docker `llama.cpp:server-cuda`; HTTP `/v1/chat/completions` |
| **Hugging Face + PEFT (+ bitsandbytes)** | QLoRA train/eval | In-process `AutoModelForCausalLM` + `PeftModel` + `generate` |
| **requests** | Client to llama.cpp | `call_llama_cpp_chat` |
| **Docker Compose** | Start/stop one GGUF server | `ensure_gguf_server` in latency script |

There is **no** evidence of in-process `llama-cpp-python` for the specialty classification path that produced the final 7B results.

---

## 6. llama.cpp: server mode vs other mechanisms

**Already used in server mode.**

Evidence:

- `docker-compose.slm-benchmark.yml` — services run `llama.cpp` **server** image with `-m /models/...gguf --host 0.0.0.0 --port 8080`
- `teleconsultations/slm_benchmark_specialty_prompt.py::call_llama_cpp_chat` — `requests.post` to `/v1/chat/completions`
- Config URLs like `http://127.0.0.1:8084/completion` (normalized to chat URL)
- `scripts/benchmark_final_latency.py::ensure_gguf_server` health-checks `http://127.0.0.1:8084/health` and may `docker compose ... --profile qwen7b up -d`
- Legacy `service-slm/Dockerfile` builds `llama-server` for TinyLlama

Compose is structured as **profiles** so typically **one GPU-resident GGUF at a time** (explicit note on Mistral 7B: “um modelo por vez” on RTX 3060 6GB).

---

## 7. Existing HTTP / API-serving infrastructure

| Item | Present? |
| --- | --- |
| FastAPI / Flask / Starlette / uvicorn app | **No** (repo-wide search) |
| OpenAPI `/predict` for specialty classification | **No** |
| llama.cpp HTTP server | **Yes** (benchmark / eval infrastructure) |
| Legacy TinyLlama compose | **Yes** (`docker-compose.yml`) — not the qualification default model |
| `service-classification/model_api.py` | **Empty stub** (0 bytes); Dockerfile is a Python placeholder, not wired to specialty inference |
| `service-slm/main.py` | **Empty stub** (0 bytes); Dockerfile builds/runs `llama-server` for TinyLlama |

Conclusion: HTTP exists as an **inference runtime interface** (llama.cpp), not as an **application/product API**. The `service-*` directories are scaffolding only and must not be treated as an existing FastAPI surface.

---

## 8. Reuse vs experiment coupling

### 8.1 Strong reuse candidates for a FastAPI app

| Module / asset | Responsibility | Serving reuse |
| --- | --- | --- |
| `teleconsultations/slm_benchmark_specialty_prompt.py` | Prompt build, chat URL, llama.cpp client, JSON extract | **High** — already a client library |
| `teleconsultations/dataset.py::default_text_columns`, `normalize` path | Field list + `primary_text` rules | **High** — extract a pure `build_primary_text(fields)` helper later |
| `teleconsultations/preprocessing/codes.py::normalize_clinical_text` | Text normalization | **High** |
| `teleconsultations/inference.py::suggest_labels_with_threshold` | RF abstention / top-k policy | **Medium** — only if RF serving with probabilities |
| `docker-compose.slm-benchmark.yml` (`qwen7b` profile) | Persistent GGUF server | **High** (or a slimmed production compose) |
| `vocabulario_14_elegiveis.json` | Closed label set for final holdout | **High** for production vocab |
| `scripts/eval_specialty_base_gguf_holdout.py::_predict` | Output validation / abstention | **High** — should be moved out of `scripts/` into a shared package |

### 8.2 Too tightly coupled to experiments (do not import wholesale)

| Code | Why coupled |
| --- | --- |
| `scripts/run_slm_benchmark_specialty.py` | Multi-run sampling, CSV metrics, phase configs, suite orchestration |
| `scripts/run_specialty_tfidf_rf_*.py` | Train+eval+export in one CLI |
| `teleconsultations/train_lora_hf.py` | Training loop, VRAM probes, eval-only modes mixed with training |
| `scripts/benchmark_final_latency.py` | Sequential pipeline load/unload, Docker lifecycle, warmups |
| `scripts/run_mcnemar_specialty_holdout.py`, export/table builders | Statistics / dissertation artifacts |
| Shadow / SHAP / embedding-RF experiments | Obsolete relative to qualification serving goal |

**Separation principle:** keep evaluation scripts untouched; **extract** small pure functions (prompt, parse, primary_text) into a serving package that both scripts and FastAPI can call over time — without rewriting research pipelines in place.

---

## 9. Serving multiple models today — what would happen

### 9.1 Memory

- Hardware reference in config: **RTX 3060 6 GB**, 16 GB RAM (`slm_benchmark_specialty_config.json`).
- Qwen 7B Q4_K_M alone approaches the VRAM budget (~5.3 GB reported in research narrative).
- Concurrent GGUF servers (multiple Compose profiles) are **not designed** for simultaneous residency on this GPU.
- HF QLoRA models also need VRAM; swapping with a live 7B GGUF without unload will OOM.

### 9.2 Loading / unloading

- GGUF: start/stop via Docker Compose profiles (`ensure_gguf_server` / `stop_gguf_server` pattern in latency script). Load time can be tens of seconds to minutes.
- HF+PEFT: load in-process; `cleanup_cuda` in latency script deletes model + `torch.cuda.empty_cache()`.
- RF: cheap; can stay resident in API process memory.

### 9.3 Concurrent requests

- llama.cpp server: handles HTTP concurrency internally, but a single 7B on 6 GB is effectively a **throughput-limited** worker; long requests (timeouts up to 120 s in config) will queue.
- FastAPI process today does not exist; if FastAPI later called llama.cpp with many parallel clients, latency variance would rise — need a queue or worker pool policy.
- RF: thread-safe enough for modest concurrency if model is read-only after load; still not benchmarked as a service.

### 9.4 Different inference runtimes

Mixing RF (in-process sklearn), GGUF (sidecar HTTP), and QLoRA (in-process torch) in one API process creates:

- divergent dependency stacks (`requirements.txt` vs `requirements-lora.txt`)
- divergent failure modes (Docker down vs CUDA OOM vs missing adapter)
- unfair latency comparisons if exposed as peer “models” without documenting runtime differences (already a research caveat)

---

## 10. Best first production-like pipeline

### Recommendation: **Qwen2.5-7B-Instruct base (GGUF) via llama.cpp**

**Why this first**

1. **Already server-oriented:** Compose + `/v1/chat/completions` + reusable client (`call_llama_cpp_chat`).
2. **Matches defended research outcome** as best aggregate Macro-F1 pipeline (with human-in-the-loop caveats unchanged).
3. **Cleanest separation of concerns:** FastAPI never loads the LLM weights; it only preprocesses, prompts, calls, and validates.
4. **Portfolio value:** demonstrates real AI Engineering (sidecar inference server, OpenAI-compat client, structured output parsing, health checks) without claiming a full multi-model platform.
5. **Lower coupling than QLoRA:** no PEFT adapters in git; GGUF path is the documented deploy-like stack in comparison tables.

### Strong runner-up: TF-IDF + RF

- Best for a **CPU-only** minimal demo and lowest latency.
- Blocker: research pipeline does **not** ship a canonical serialized model; latency `joblib` is a side cache. First RF serving step would need an explicit export job (still “existing capability,” but not packaged today).

### Defer: QLoRA HF serving

- Highest complexity, missing adapters in clean clones, same GPU contention, and slower HF/PEFT path — poor Phase-1 target.

---

## 11. Candidate serving architectures

### A. One `/predict` with a fixed/default production model

**Idea:** FastAPI exposes `/predict`; always routes to Qwen 7B GGUF (or RF).

| Dimension | Assessment |
| --- | --- |
| Advantages | Simplest contract; matches “one defended default”; easy ops |
| Disadvantages | No A/B or baseline comparison at runtime |
| Complexity | Low |
| Coupling | Low if llama.cpp stays external |
| Resource usage | One model resident |
| Fit for this repo | **Excellent** for Phase 1 |
| Portfolio | Clear, honest product slice |

### B. One `/predict` with model/backend selection

**Idea:** Request field `model_id` / `backend` chooses RF vs 7B vs LoRA.

| Dimension | Assessment |
| --- | --- |
| Advantages | Flexible demos; shows multi-backend design |
| Disadvantages | Implies all backends are equally production-ready (they are not); VRAM conflicts |
| Complexity | Medium–high |
| Coupling | Risk of pulling experiment scripts into the API |
| Resource usage | High if multiple backends kept hot |
| Fit for this repo | Phase 2+ only |
| Portfolio | Strong **if** limited to 2 backends and documented constraints |

### C. Separate endpoints per model

**Idea:** `/predict/rf`, `/predict/qwen7b`, …

| Dimension | Assessment |
| --- | --- |
| Advantages | Explicit contracts; easier per-model auth/rate limits later |
| Disadvantages | API surface grows; duplication unless shared service layer |
| Complexity | Medium |
| Coupling | Manageable with shared core |
| Resource usage | Same multi-model issues as B |
| Fit for this repo | Optional Phase 2 shape |
| Portfolio | Fine, but less elegant than B with a registry |

### D. FastAPI as application layer → persistent inference server (llama.cpp)

**Idea:** FastAPI owns HTTP product API; llama.cpp owns GPU inference.

| Dimension | Assessment |
| --- | --- |
| Advantages | **Already how GGUF eval works**; process isolation; restart API without reloading weights; mirrors industry pattern |
| Disadvantages | Two processes/containers to operate; network hop |
| Complexity | Low–medium (compose already exists) |
| Coupling | Low between app and weights |
| Resource usage | Predictable (one GGUF) |
| Fit for this repo | **Best match to existing code** |
| Portfolio | Strong AI Eng narrative |

### E. FastAPI loads/manages the model directly

**Idea:** Load GGUF via bindings or load HF/RF inside the uvicorn workers.

| Dimension | Assessment |
| --- | --- |
| Advantages | Single deployable for RF; fewer moving parts on CPU |
| Disadvantages | For 7B: fights existing llama.cpp setup; multi-worker uvicorn would multiply VRAM; HF path heavy |
| Complexity | Medium–high for LLMs; low for RF |
| Coupling | High (app lifecycle = model lifecycle) |
| Resource usage | Dangerous with multiple workers + GPU |
| Fit for this repo | Reasonable **only for RF**; poor for 7B given current infra |
| Portfolio | Weaker for LLM story than D |

---

## 12. Separation of concerns (target)

```text
[Client]
   │
   ▼
┌─────────────────────────────┐
│ API / application (FastAPI) │  auth, validation, HTTP errors, request IDs
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│ Preprocessing               │  field → primary_text (normalize_clinical_text)
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│ Prompt construction         │  build_chat_messages + vocab pin
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│ Inference runtime adapter   │  LlamaCppClient | SklearnRfClient (later)
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│ Model artifacts             │  GGUF on disk / joblib export (not in git)
└─────────────┬───────────────┘
              │
              ▼
┌─────────────────────────────┐
│ Output parse / validation   │  JSON specialty ∈ vocab ∪ abstention
└─────────────────────────────┘

Experimental evaluation (metrics, McNemar, tables) stays in scripts/ — out of the request path.
```

---

## 13. Recommended minimal architecture

**Phase-1 stack = A + D**

1. **Default product model:** `qwen2.5_7b_q4` (Qwen2.5-7B-Instruct GGUF Q4_K_M).  
2. **Inference process:** existing (or slimmed) Docker Compose `qwen7b` llama.cpp server.  
3. **Application process:** new FastAPI app that:
   - accepts either `primary_text` **or** structured clinical fields;
   - builds `primary_text` with the same rules as `dataset.py`;
   - builds prompt with `specialty_chat_json_v3` and **14-class** vocab from the holdout;
   - calls `call_llama_cpp_chat` (or a thin wrapper);
   - returns structured prediction + abstention + latency metadata;
   - exposes `/health` that checks llama.cpp `/health`.
4. **Do not** embed training, holdout loops, or LoRA loading in the API.
5. **Do not** claim statistical superiority over RF in the API response — serving ≠ science claim.

Optional Phase-1.b: RF backend behind the same `/predict` only after a **canonical joblib export** is produced from the final holdout hyperparameters (5292 TF-IDF features, RF 300 trees) — still defaulting to 7B or documenting dual mode carefully.

---

## 14. Proposed directory / module structure

Additive layout (research tree preserved). Prefer a new `serving/` package over reviving the empty `service-classification/` stub, unless product naming strongly prefers that directory — in that case replace the placeholder files rather than growing a second incomplete service tree.

```text
serving/                          # NEW application package (not implemented yet)
  __init__.py
  app.py                          # FastAPI factory
  api/
    routes_predict.py
    routes_health.py
    schemas.py                    # Pydantic request/response
  services/
    primary_text.py               # thin wrapper over normalize + field concat
    specialty_predict.py          # orchestration
  adapters/
    llamacpp_client.py            # wrap call_llama_cpp_chat / URL config
    # rf_client.py                # later
  parsing/
    specialty_output.py           # extract from eval_specialty_base_gguf_holdout::_predict
  config.py                       # env: LLAMA_URL, VOCAB_PATH, MODEL_ID
  vocab/
    vocabulario_14_elegiveis.json # copy or symlink to holdout vocab

docker-compose.serving.yml        # NEW slim compose: api + qwen7b (later phase)

# Keep unchanged for research:
teleconsultations/
scripts/
docker-compose.slm-benchmark.yml
```

**Reuse without relocation first:** FastAPI may import  
`teleconsultations.slm_benchmark_specialty_prompt` and  
`teleconsultations.preprocessing.codes.normalize_clinical_text`  
to avoid premature refactors. Extract shared parse helpers only when duplication hurts.

---

## 15. Proposed API contract (high level)

### `POST /v1/predict`

**Request (one of):**

```json
{
  "primary_text": "PACIENTE COM DOR TORACICA..."
}
```

or

```json
{
  "fields": {
    "doubts": "...",
    "casedescription": "...",
    "clinicalexam": "...",
    "diagnostichypothesis": "...",
    "medicalprescription": "..."
  }
}
```

Optional later: `"model_id": "qwen2.5_7b_q4"` (Phase 2).

**Response:**

```json
{
  "specialty": "Cardiologia",
  "abstained": false,
  "model_id": "qwen2.5_7b_q4",
  "prompt_version": "specialty_chat_json_v3",
  "latency_ms": 340.0,
  "raw_specialty_field": "Cardiologia"
}
```

Abstention: `specialty` null or `"Sem sugestao"` with `"abstained": true` — **pin one convention** during implementation (research JSON v3 uses empty string internally, eval scripts map to `"Sem sugestao"`).

### `GET /health`

- API up  
- llama.cpp reachable  
- configured `model_id` / vocab path present  

### Explicit non-goals for v1

- Batch scoring of cohorts  
- Training / LoRA upload  
- Returning McNemar / Macro-F1  
- Autonomous clinical routing claims  

---

## 16. Unresolved questions / risks

| Risk / question | Why it matters |
| --- | --- |
| **Research vs product boundary** | Serving code in the same repo may tempt edits that change experimental reproducibility |
| **PHI / clinical text logging** | API must not log full `primary_text` by default |
| **Vocab 19 vs 14** | Wrong list silently changes label space vs holdout science |
| **Field-name / manuscript mismatch** | Clients may send Portuguese labels; code expects English columns |
| **No FastAPI deps yet** | New dependency surface (`fastapi`, `uvicorn`, etc.) separate from research reqs |
| **GGUF not in git** | Clean clone cannot serve until weights downloaded |
| **Adapters gitignored** | QLoRA serving not reproducible from repo alone |
| **RF has no canonical pickle** | RF serving needs an explicit export step |
| **GPU single-tenant** | Multi-model “portfolio demo” can break on 6 GB without swap orchestration |
| **Scientific claims in API** | Must not imply padj-significant superiority of 7B over RF |
| **llama.cpp image pin** | Research notes unrecorded commit/tag; serving should pin digest |
| **Concurrency / timeouts** | 120 s timeouts and single GPU → need queueing policy |
| **Legacy `service-slm` ARM64** | Do not confuse with CUDA benchmark compose |
| **Human-in-the-loop** | Product copy must keep decision-support framing |

---

## 17. Phased implementation plan

### Phase 0 — Assessment (this document)

- Done. No code changes beyond this file.

### Phase 1 — Minimal GGUF serving (recommended)

1. Add `serving/` FastAPI app with `/health` and `/v1/predict`.  
2. Reuse prompt + llama.cpp client; pin 14-class vocab + `specialty_chat_json_v3`.  
3. Accept `primary_text` or structured fields → same normalization as dataset.  
4. Document runbook: download GGUF, `docker compose ... --profile qwen7b up`, start API.  
5. Add smoke tests with mocked llama.cpp HTTP (no GPU required in CI).  
6. Keep research scripts untouched.

### Phase 2 — Hardening

1. Slim `docker-compose.serving.yml` (api + qwen7b).  
2. Pin llama.cpp image digest; env-based URLs.  
3. Request IDs, structured logging without clinical body, basic rate limit.  
4. Optional canonical RF `joblib` export + second backend behind explicit flag.

### Phase 3 — Optional multi-backend (only if needed)

1. Registry of backends with **mutual exclusion** on GPU.  
2. Still default to one production model.  
3. Do **not** auto-serve every historical benchmark GGUF.

### Explicitly out of scope unless revisited

- Serving all QLoRA adapters as first-class production models  
- Redesigning research pipelines  
- Replacing llama.cpp with in-process LLM loading for 7B  
- Clinical deployment certification / prospective validation (§5.3 research remaining work)

---

## 18. Evidence index (paths cited)

| Topic | Path |
| --- | --- |
| Threshold helper (not full inference stack) | `teleconsultations/inference.py::suggest_labels_with_threshold` |
| primary_text fields + build | `teleconsultations/dataset.py::default_text_columns`, `build_classification_table` |
| Text normalize | `teleconsultations/preprocessing/codes.py::normalize_clinical_text` |
| Prompt + llama.cpp client | `teleconsultations/slm_benchmark_specialty_prompt.py` (`build_chat_messages`, `call_llama_cpp_chat`, …) |
| Specialty SLM config / ports | `teleconsultations/slm_benchmark_specialty_config.json` |
| GGUF holdout eval | `scripts/eval_specialty_base_gguf_holdout.py` |
| Compose llama.cpp servers | `docker-compose.slm-benchmark.yml` |
| Legacy TinyLlama server | `docker-compose.yml`, `service-slm/Dockerfile` |
| Empty API stubs | `service-classification/model_api.py` (0 bytes), `service-slm/main.py` (0 bytes) |
| Placeholder classification Dockerfile | `service-classification/Dockerfile` |
| Latency multi-pipeline runners | `scripts/benchmark_final_latency.py` (`RfRunner`, `GgufRunner`, `ensure_gguf_server`) |
| HF+PEFT load | `teleconsultations/train_lora_hf.py::_load_model_tokenizer` |
| QLoRA generative eval | `scripts/run_qwen_specialty_downstream_eval.py::_run_inference` |
| RF no canonical pickle note | `docs/pipeline_tfidf_rf_metodologia.md` |
| Gitignore weights/adapters | `.gitignore` (`models/`, `*.gguf`, `**/adapter/`) |
| 14-class vocab | `teleconsultations/processed/experiments/cohort_random_holdout/split_20260529_193236/vocabulario_14_elegiveis.json` |

---

## 19. Bottom line

The repository **already knows how to call a persistent llama.cpp server** for specialty classification; it **does not** yet expose a product API. The lowest-risk, highest-fidelity next step is a **thin FastAPI layer over the existing Qwen 7B GGUF stack**, leaving experimental training/evaluation code alone. Multi-model and QLoRA serving are possible later but are **not** justified as the first production-like slice given VRAM limits, missing checked-in adapters, and experiment coupling.
