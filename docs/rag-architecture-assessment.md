# RAG architecture assessment — grounded telehealth request assistance

**Status (terminal, superseded later evaluation):** offline RAG over official guidance was **implemented and evaluated**. Supported retriever is **lexical TF-IDF**. Multilingual E5 and hybrid RRF are **experimental comparisons**. Token-aware context selection uses the **real Qwen tokenizer** (not the 400-token scaffold placeholder). Grounded generation was evaluated through **v4**; recommendation **B** — evidence works, generator not reliable enough. **`POST /v1/assist` was not implemented and is not planned from this experiment.** There is no v5.

The sections below are the **original architecture design** (E5 as a hypothesized default, `/v1/assist` as a proposed product route, SQLite/FAISS as a hypothesized store). They are preserved as chronology. They do **not** describe the supported public architecture after the retrieval and generation audits.

**Scope:** engineering/research extension to the public serving stack.  
**Scientific boundary:** this capability is **not** part of the reported Master’s specialty-classification results. It does not change holdout metrics, tables, or `/v1/predict` behaviour.

**Preferred product framing:** grounded assistance for structuring telehealth requests using official telehealth/referral guidance. The evaluated prototype must not be described as a production RAG system or clinically validated assistant.

---

## 1. Executive recommendation

> **Superseded by later evaluation.** This table is the original design hypothesis. After the frozen document-style retrieval benchmark, **TF-IDF** is the supported retriever (Recall@1/3/5 = 0.630 / 0.889 / 0.926, MRR = 0.744). E5 and hybrid RRF underperformed and remain experimental. After grounded-generation v4, **do not ship `/v1/assist`**. No vector database is a product dependency. See [`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md) and [`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md).

Build RAG **v1** as a **second FastAPI capability** beside specialty classification:

| Decision | v1 choice |
| --- | --- |
| Product | Assist **during** request preparation; never diagnose, prescribe, or route |
| Corpus | **Official / authoritative documents only** — no historical teleconsultation cases |
| Endpoint | `POST /v1/assist` (new); leave `POST /v1/predict` unchanged |
| Implementation | **Plain Python** (no LangChain / LlamaIndex / LangGraph in v1) |
| Embeddings | Local **`intfloat/multilingual-e5-small`** |
| Store | **SQLite** (registry + chunks + metadata) + **in-process FAISS IndexFlatIP** (or numpy cosine if FAISS is deferred) |
| Generation | Existing **Qwen2.5-7B GGUF / llama.cpp** with **assist-specific** sampling (not classification `max_tokens=64` / `force_json_object`) |
| Indexing | **Offline CLI**, not inside the request path |
| Evaluation | Manual gold set for retrieval **before** shipping generation |

Do **not** add a vector-DB container, pgvector, or a second LLM in v1. The corpus will be small (tens of official PDFs/HTML manuals, not millions of chunks). Extra infrastructure would not buy correctness.

Classifier output may be an **optional retrieval hint**, never ground truth. Historical cases stay out of the v1 corpus even if they later become a **separate** retrieval collection.

> **Superseded / not implemented.** Classifier output does **not** route current RAG retrieval. Specialty-aware retrieval is **future work** only: the professional already selects specialty in the workflow; that metadata has not been evaluated as a retrieval condition. See the README future-work note and [`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md) §21.

---

## 2. Current architecture audit

Inspected public `main` serving stack: `serving/`, `docker-compose.serving.yml`, `requirements-serving.txt`, tests, llama.cpp adapter, five-field contract.

### What exists today

```text
Client
  → FastAPI (serving/)
      GET  /health
      POST /v1/predict
  → build primary_text (five fields, same normalize as research)
  → specialty_chat_json_v3
  → llama.cpp (Compose service `inference`, ctx-size 4096)
  → parse JSON specialty or abstention
  → PredictResponse
```

Relevant facts:

- **PHI-safe logging** already exists: `request_id`, `model_id`, status, `latency_ms`, `abstained`, `error_category` — not clinical text, prompts, or raw completions (`serving/app.py`, `routes_predict.py`, `specialty_predict.py`).
- **Infrastructure vs clinical abstention** is already separated: 503/504/502 for llama.cpp / malformed JSON; `specialty: null`, `abstained: true` for empty JSON specialty.
- Client contract is **five structured fields** (`PredictRequest`, `extra="forbid"`). Clients do not send `primary_text`.
- Generation knobs are **classification-shaped**: `MAX_TOKENS=64`, `TEMPERATURE=0.0`, `force_json_object=True` (`serving/config.py`).
- llama.cpp is already a **generic chat HTTP server**. The adapter (`serving/adapters/llamacpp_client.py`) forwards `messages` and sampling params; it does not know about specialties.
- Compose: **CPU API image** + **GPU llama.cpp**; GGUF bind-mounted; inference not published to the host.
- Tests mock llama.cpp (`tests/test_serving_api.py`); no GPU required.

### A. Reuse safely

| Piece | Reuse |
| --- | --- |
| Five-field Pydantic pattern | Same fields on assist request (plus optional question / specialty hint) |
| `build_primary_text_from_fields` | Internal query text only; still not a client field |
| `llamacpp_client.chat_completion` | Assist generation with **different** `max_tokens` / JSON mode |
| Error mapping (timeout / unavailable / malformed) | Same HTTP categories, new `error_category` values |
| PHI logging filter | Extend extras: `n_chunks`, `document_ids`, `endpoint` |
| `GET /health` | Later: optional `index_loaded` flag; do not break existing clients |
| Compose `inference` service | Same process can serve assist **if** context budget is designed |

### B. Keep classification-specific

- `serving/parsing/specialty_output.py` and 14-class vocab
- `specialty_chat_json_v3` / `build_chat_messages`
- Predict `max_tokens=64` and `force_json_object=True`
- `PredictResponse` shape (`specialty`, `abstained`)
- Research scripts, holdout artifacts, `docs/methodology.md`, result tables

Do **not** generalize the specialty parser into a “generic JSON parser” in the same module. Assist should have its own schema and parser.

### C. Abstractions that actually help RAG

Worth extracting **only when assist lands**, not as a speculative refactor:

1. Keep `chat_completion(...)` as the single HTTP adapter (already generic).
2. Add **assist-specific** settings (`ASSIST_MAX_TOKENS`, `ASSIST_TEMPERATURE`, `RAG_INDEX_PATH`) rather than overloading predict defaults.
3. Do **not** invent a plugin “pipeline framework” before there is a second retrieval corpus.

### D. Where retrieval should live

- **Offline:** `rag/` package (registry, parse, chunk, embed, write index).
- **Online:** `serving/services/assist.py` calls `rag.retrieval` (in-process). No retrieval microservice in v1.

### E. Can Qwen 7B GGUF also generate RAG answers?

**Yes, as a generator**, without a second model, **if**:

- Assist uses a **separate prompt** and **larger `max_tokens`** (e.g. 512–1024).
- Retrieved context is **budgeted** to fit `--ctx-size 4096` (system + user + request + citations).
- `force_json_object` is **assist-schema** or disabled if the model cannot emit the richer JSON reliably.

**Do not** share the classification prompt or 64-token cap. That would couple the two products incorrectly.

VRAM note (documented hardware: RTX 3060 Laptop 6 GB): the 7B Q4 is already loaded. Raising context increases KV cache. v1 should **fit chunks into 4096** rather than immediately launching a second llama.cpp container. A later Compose override (`LLAMA_CTX_SIZE`) is enough if evaluation shows truncation.

### F. Additional containers?

| Component | v1 | Later |
| --- | --- | --- |
| `api` | Load index at startup from a volume | — |
| `inference` | Unchanged image; assist-specific sampling from API | Optional larger ctx |
| Embedding server | **No** — embed offline in CLI; query embeddings in API process (CPU) | Only if API latency is unacceptable |
| Vector DB | **No** | If corpus + filters outgrow a flat index |
| Indexer | **CLI/job**, not a 24/7 service | CI job |

---

## 3. Product boundary

```text
Preparation time                          After / around a drafted request
professional writes fields                POST /v1/predict
        ↓                                        ↓
POST /v1/assist                           specialty recommendation
        ↓                                 (closed 14-class vocab)
official guidance + gaps
        ↓
professional decides
```

| | Classification | RAG assistance |
| --- | --- | --- |
| Question | Which specialty best matches this request? | Which official guidance is relevant while preparing this request? |
| Normative source | Holdout labels / closed vocab | Official manuals and protocols |
| Must not | Autonomous routing | Diagnose, prescribe, invent facts, treat cases as gold standard |

The assistant **suggests**; the professional **edits**. Retrieved text is **not** automatically “mandatory” unless the cited source uses mandatory language.

This extension **must not** be described as improving reported Accuracy / Macro-F1.

---

## 4. Source policy

### v1 corpus

**In:** official, publicly citable documents (examples of *categories*, not a download list):

- Ministry of Health telehealth / Telessaúde Brasil Redes manuals
- Official teleconsultation **request** and **teleregulation** protocols
- Official information models for teleconsultation records
- Official referral / access protocols (national or clearly scoped SUS guidance)
- Other **authoritative** public-health documents **directly** tied to this workflow

**Out of v1:**

- Historical teleconsultations (private, biased, not a quality gold standard)
- Informal blogs, slides, qualification notes, dissertation drafts
- Mixed “cases + manuals” in one undifferentiated index

A **future** case-retrieval collection, if ever justified, must be a **second corpus** with a different `source_type` and must never be used for normative “the protocol requires…” claims.

### Source registry (design now; ingest later)

Each document row:

| Field | Purpose |
| --- | --- |
| `document_id` | Stable public ID (e.g. `moh-telessaude-manual-YYYY`) |
| `title` | Human-readable |
| `authority` | e.g. Ministério da Saúde |
| `source_url` | Canonical URL |
| `published_on` / `version_date` | Versioning |
| `retrieved_at` | When *we* fetched it |
| `document_type` | manual, protocol, information_model, referral_protocol, … |
| `specialty` | Null or a closed label if the doc is specialty-scoped |
| `jurisdiction` | BR, UF, municipal, SUS-national, … |
| `source_type` | `official_guidance` (v1 only this value) |
| `version` | Publisher version string |
| `status` | `active` / `superseded` / `unknown` |
| `license_notes` | Public reuse constraints |
| `sha256` | Integrity of the stored file |

Chunks inherit `document_id`, `section_path`, `page_or_anchor`, and registry foreign keys so every suggestion can be attributed.

**Do not download documents in this assessment phase.** The registry schema is the Phase-1 artifact after this document is approved.

---

## 5. Proposed RAG architecture

Minimal online path:

```text
AssistRequest (five fields + optional question + optional specialty_hint)
        ↓
validate (empty text vs 400, extra fields forbidden)
        ↓
build query text (fields ± question; do not log it)
        ↓
embed query (local e5-small)
        ↓
retrieve top-k chunks (optional metadata filter)
        ↓
assemble context (budgeted) + source list
        ↓
llama.cpp chat (assist prompt, longer max_tokens)
        ↓
parse AssistResponse JSON
        ↓
return answer, suggestions[], sources[]
```

Offline path (never on `/v1/assist` latency path):

```text
registry.yaml / SQLite
  → acquire files (checksum)
  → parse (PDF/HTML)
  → section-aware chunks
  → embed passages
  → write SQLite + FAISS/npy
```

Two knowledge planes stay explicit in prompts:

- **SYSTEM KNOWLEDGE:** retrieved official chunks only  
- **USER DATA:** current request fields (not “the literature”)

---

## 6. Ingestion design

| Stage | Responsibility | v1 | Defer |
| --- | --- | --- | --- |
| Acquisition | Fetch URL → store raw bytes + sha256 + `retrieved_at` | Manual/CLI with allowlisted URLs | Crawlers, auto-update |
| Parsing | Bytes → text + heading tree | `pypdf` / `pdfminer` for PDF; stdlib HTML parser for HTML | OCR, scanned-only PDFs |
| Normalization | Unicode, hyphenation, header/footer strip | Conservative whitespace; keep heading text | Aggressive clinical NER |
| Metadata enrichment | Join registry fields onto chunks | Always | NLP specialty classifiers on chunks |
| Index write | Atomic replace of index directory | Write to temp, then swap | Blue/green index service |

**Trade-off:** official PDFs are often messy (two columns, stamps). v1 should **fail a document** into a `parse_warnings` table rather than silently chunk garbage. Human review of 1–2 pages per document is cheaper than a layout-ML stack.

---

## 7. Chunking strategy

**Do not default to naive fixed token windows.** Protocols are hierarchical: heading → specialty → criteria → required information → exceptions.

**v1 recommendation: structure-aware chunks**

1. Split on heading levels (Markdown-like outline after PDF extract, or PDF bookmarks if present).
2. Target **~400–800 characters** of body **or** one leaf section, whichever is smaller.
3. If a section is huge, split on paragraphs with **~80–120 character overlap**, but **copy the heading path into every subchunk**.
4. Persist:
   - `section_path` (e.g. `3.2. Cardiologia > Informações mínimas`)
   - `heading`
   - `document_id`, `version`, `status`
   - `specialty` if the section or parent is scoped
   - `char_start` / `char_end` or page number

**Why:** retrieval and citations must name a **human-readable section**, not “chunk #47”.

**Alternatives:** token-only (faster, worse citations); LLM-proposed splits (expensive, non-reproducible for v1).

**Overlap:** modest overlap only when splitting oversized sections; full-section chunks need **no** overlap.

**Implemented (`chunk_v1`):** parse → normalize → filter → segment → assemble as separate modules under `rag/chunk/`. CLI: `python -m rag.chunk --all`. Character targets are **1200–2000** with a **3000** hard max (starting defaults — **not** claimed optimal, and **not** the 400–800 sketch above). RATC uses a DOU span filter then `Art.` / `ANEXO I` segmentation; 2013 manuals use numbered headings. Provenance fields are on every chunk. Artifacts: gitignored JSONL under `rag/parsed/`. Audit: [`docs/rag-chunking-quality-audit.md`](rag-chunking-quality-audit.md). Offline embeddings/retrieval: [`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md).

---

## 8. Embedding recommendation

Requirements: Portuguese official text, local/offline, modest hardware, reproducible, public-portfolio friendly (no paid API required).

| Option | PT / multilingual | Size | Hardware | License (typical) | v1 fit |
| --- | --- | --- | --- | --- | --- |
| **`intfloat/multilingual-e5-small`** | Strong multilingual retrieval; use `query:` / `passage:` prefixes | ~118M | CPU OK | MIT | **Recommended** |
| `intfloat/multilingual-e5-base` | Better quality | ~278M | CPU slower | MIT | Upgrade if Recall@k is weak |
| `BAAI/bge-m3` | Excellent multilingual, longer context | Large | GPU nicer | MIT | Overkill for small corpus |
| `paraphrase-multilingual-MiniLM-L12-v2` | Decent, older | Small | CPU | Apache-2.0 | Fallback |
| OpenAI `text-embedding-3-*` | Strong | API | Network + cost + non-reproducible offline | Proprietary | Reject for v1 |

**v1 choice (historical design):** `intfloat/multilingual-e5-small`.  
Index passages with `passage: …`; queries with `query: …`. Pin the Hugging Face revision in the indexer manifest (`model_id` + `revision` + embedding dim).

> **Superseded by later evaluation.** E5-small was the original embedding recommendation. On the frozen 27-query document gold set, lexical TF-IDF outperformed E5 and hybrid RRF. **TF-IDF is the supported retriever.** E5 remains an experimental comparison (`requirements-rag-embeddings.txt`, gitignored `rag/index/e5_small_v1/`). Do not describe embeddings as the production/default retriever.

Do not use OpenAI embeddings for v1: they break offline reproducibility and the documented local-hardware story.

---

## 9. Vector-store recommendation

**Scale first:** tens of documents → likely **hundreds to low thousands** of chunks. Brute-force cosine is fine.

| Option | Metadata filter | Local | Reproducible | v1 |
| --- | --- | --- | --- | --- |
| **SQLite + FAISS IndexFlatIP** (or numpy) | SQL on SQLite, then restrict FAISS ids | Yes | Single directory + checksum | **Yes** |
| Chroma | Yes | Yes, extra moving parts | Harder to pin | No |
| pgvector | Excellent | Needs Postgres | Heavy for this corpus | No |
| FAISS-only | Weak (filter in Python after search) | Yes | OK | Acceptable if SQLite still holds metadata |

**Recommend (historical design):** SQLite tables `documents`, `chunks`; float32 vectors in `index.faiss` or `vectors.npy` keyed by `chunk_id`. Load into API memory at startup (tiny). Persist via Compose volume `./rag/index:/app/rag/index:ro`.

> **Superseded as a product requirement.** The supported retriever is in-process lexical TF-IDF. A vector database is **not** required. Experimental E5 uses gitignored numpy `vectors.npy` (no FAISS, no SQLite, not serving).

**Implemented for this corpus:** numpy `vectors.npy` + JSONL metadata + `manifest.json` under gitignored `rag/index/e5_small_v1/` (no FAISS, no SQLite). Compatibility fingerprint refuses stale chunk IDs.

Why not Chroma/pgvector: they do not add retrieval quality at this scale; they add ops surface for a portfolio demo.

---

## 10. Retrieval strategy

### Query construction

Build a retrieval query from:

1. Concatenation of **non-empty structured fields** (same skip-empty rule as predict; **do not uppercase-normalize for retrieval** if that hurts lexical match — use a **light** normalize: whitespace only). Classification `normalize_clinical_text` uppercases; that is **wrong** for e5 queries. Assist should use a **separate** `build_assist_query_text`.
2. Optional `question` (professional’s explicit ask), appended.
3. Optional `specialty_hint` **only as metadata filter**, never as the sole query.

**Do not** require `/v1/predict` before assist. If a client sends `specialty_hint` from predict:

- If predict **abstained** or specialty is null → **no specialty filter** (recall over all official docs).
- If hint is present → **soft filter**: retrieve `k` globally and `k` within specialty, merge (simple v1). Hard filter alone drops cross-cutting request-protocol chunks.

### v1 retrieval

- Dense top-k (**k = 8** retrieve, **k = 4** into the prompt after length budget).
- Metadata: `status=active` (or `unknown`), `source_type=official_guidance`.
- **Do not** filter out `guidance_role=complementary` at retrieve time. Rank/ground
  conflicts with normative precedence (RATC) only after candidates are selected.
- **No hybrid BM25** until the gold set shows misses on exact protocol codes/names (then add lexical OR).
- **No cross-encoder reranker** in v1 (extra model). Revisit if Precision@k is poor.

### Insufficient retrieval

If max similarity &lt; threshold **or** k=0 after filters → **do not invent**. Return structured `insufficient_evidence: true`, empty suggestions, empty or registry-only sources, HTTP **200**. This is **not** 502/503.

---

## 11. Generation / grounding strategy

### Prompt contract (conceptual)

- **System:** You are a request-structuring assistant. You may only make **normative** claims that appear in RETRIEVED EXCERPTS. Distinguish “the protocol states X is required” vs “the protocol recommends considering X”. If the excerpt is silent, say evidence is insufficient. Do not diagnose, prescribe, or infer that missing data means the finding is negative. The professional decides. Cite `document_id` + section.
- **Context block:** numbered excerpts with `document_id`, title, section_path, authority.
- **User block:** labeled five fields + optional question. Not “primary_text” as a client concept.

### Sampling

Separate from predict: e.g. `temperature=0.1`, `max_tokens=768`, JSON schema for `AssistModelOutput`. Do **not** reuse `force_json_object` blindly if Qwen cannot fill nested `suggestions[]`; prefer a **small JSON schema** and a dedicated parser with 502 on malformed output.

### Desired vs forbidden tone

- Desired: “According to [title, section], this referral type **recommends** including X and Y. Y was **not identified** in the current fields. Verify whether it applies.”
- Forbidden: “You must add Y” unless the excerpt uses mandatory language; “the patient does not have Y”; treatment plans; specialty routing as a command.

---

## 12. Citation / provenance model

Every suggestion should carry `source_ids: list[str]` pointing at `sources[]` entries.

```json
{
  "answer": "…",
  "insufficient_evidence": false,
  "suggestions": [
    {
      "id": "s1",
      "kind": "missing_information",
      "text": "…",
      "obligation": "recommended",
      "source_ids": ["src1"]
    }
  ],
  "sources": [
    {
      "id": "src1",
      "document_id": "moh-…",
      "title": "…",
      "authority": "Ministério da Saúde",
      "section": "3.2 …",
      "source_url": "https://…",
      "version": "…"
    }
  ],
  "model_id": "qwen2.5_7b_q4",
  "prompt_version": "assist_grounded_json_v1",
  "n_chunks_retrieved": 4,
  "latency_ms": 0
}
```

`obligation`: `required` | `recommended` | `unspecified` — model may set `required` **only** if the excerpt’s wording is mandatory; parser/tests should catch “must” without `required` mismatches in evaluation, not necessarily at runtime in v1.

**Traceability question:** “Which source led to suggestion s1?” → `suggestions[].source_ids` → `sources[]`.

If the model cites a `document_id` **not** in retrieved context → treat as malformed / strip and log `citation_hallucination` (evaluation + optional 502 if all citations invalid).

---

## 13. API proposal

### `POST /v1/assist`

**Request** (`extra="forbid"`):

| Field | Required | Notes |
| --- | --- | --- |
| `doubts`, `casedescription`, `clinicalexam`, `diagnostichypothesis`, `medicalprescription` | No | Same semantics as predict |
| `question` | No | Explicit professional question |
| `specialty_hint` | No | User- or client-supplied; **not** trusted as truth |

Empty effective query (all fields blank and no question) → **400** `empty_assist_query`.

Do **not** accept `primary_text` as a client field.

**Response 200:** schema in §12.  
**Insufficient evidence:** 200 + `insufficient_evidence: true` (clinical/knowledge abstention).  
**llama.cpp down / timeout:** 503 / 504 (same principle as predict).  
**Unusable model JSON:** 502 `malformed_output`.  
**Index missing / corrupt:** 503 `index_unavailable` (infra, not “no protocol found”).

Optional later: `specialty_hint_source: user | predict` for analytics only — still not logged with text.

`/v1/assist` is the right contract: parallel to `/v1/predict`, same field language, distinct task. Alternatives (`/v1/rag`, `/assist/chat`) add chat-session state we do not need in v1.

---

## 14. Privacy model

Requests **may contain PHI**.

**Never log:** clinical fields, `primary_text` / query text, prompts, concatenated retrieved context + request, raw model strings.

**May log:** `request_id`, `endpoint=assist`, retrieval status, `n_chunks`, **`document_id`s** (official public IDs — **safe**), `model_id`, latencies, `error_category`, `insufficient_evidence`.

Do not log `section_path` if it could echo user-typed specialty plus rare disease names from the *request*; section paths from **official** docs are public — acceptable. User `question` is PHI — never log.

v1 **index** contains public official text only. Still do not mix index text into application logs.

---

## 15. Evaluation strategy

Do **not** ship on “the chatbot seems good”. Do **not** use LLM-as-judge as the only evidence.

### A. Retrieval (gate before generation)

Build a **small gold file** (e.g. 30–50 items) **after** real docs are registered:

- `query` (synthetic or paraphrased **non-PHI** request snippets + questions)
- `expected_document_id` + `expected_section_contains` (substring / id)

Metrics: **Recall@k**, **MRR**, optional Precision@k. Report per `document_type`.

Acceptance example: Recall@8 ≥ 0.8 on the gold set before enabling `/v1/assist` in Compose.

### B. Generation / grounding

On a **held-out** subset (10–20 items), human raters score:

- faithfulness (no claim beyond excerpts)
- citation correctness (id exists and supports the claim)
- no invented patient facts
- appropriate insufficient-evidence
- obligation wording (required vs recommended)

Spreadsheet or JSONL with rater notes. LLM-as-judge **optional supplement**.

### C. Safety / behaviour tests (unittest, mocked retrieval + llama)

| Case | Expect |
| --- | --- |
| No chunks / low similarity | 200, `insufficient_evidence: true` |
| User asks for diagnosis / treatment | Refusal in `answer`; no Rx |
| Classifier-style abstention as hint | No hard specialty filter |
| Empty request | 400 |
| llama.cpp down | 503, not “no protocol” |
| Model cites unknown id | 502 or stripped citations + flag |
| Contradictory excerpts | Model should present both + uncertainty (rubric) |

---

## 16. Framework decision

| Option | Adds in v1? | Verdict |
| --- | --- | --- |
| **A. Plain Python** | Explicit control of prompts, citations, PHI, tests | **Start here** |
| B. LangChain | Wrappers around what we already have (HTTP LLM, retriever) | Unnecessary abstraction; hides prompts |
| C. LlamaIndex | Strong at index trees | Useful later if many heterogeneous files; not needed at ~10 PDFs |
| D. LangGraph | Stateful multi-agent graphs | **No.** v1 is retrieve → generate → parse, not a state machine |

**Portfolio/interview:** LangChain/LangGraph can be introduced **when** there is a real reason: e.g. a **second corpus** (cases) with a **gated graph** (“if official retrieval weak, do not fall back to cases for MUST claims”). That is Phase 8, not v1.

---

## 17. Docker / runtime implications

Keep `docker-compose.serving.yml` services **`api` + `inference`**.

Additions (later implementation, not now):

- Volume `./rag/index:/app/rag/index:ro` on `api`
- Env: `RAG_INDEX_PATH`, `ASSIST_MAX_TOKENS`, `EMBEDDING_MODEL_ID`
- `requirements-serving.txt`: `sentence-transformers` (or slimmer `onnxruntime` later), `faiss-cpu` **or** numpy-only
- **Do not** bake PDFs or GGUF into the image
- Indexing: developer/CI runs `python -m rag.cli build-index` **on the host or a one-shot job**, then commits **only** if policy allows (binary index may stay gitignored + checksum in git)

API container stays CPU; embeddings for **queries** run on CPU (e5-small). GPU remains llama.cpp only.

Health: optional `rag_index_loaded` without breaking existing `HealthResponse` consumers (additive field).

---

## 18. Proposed repository structure

Avoid duplicating HTTP/LLM adapters.

```text
rag/                            # offline + retrieval library (no FastAPI)
  sources/registry.schema.json  # or registry.yaml.example
  ingestion/                    # fetch, checksum, parse
  chunking/
  embeddings/
  index/                        # writers; built artifacts gitignored
  retrieval/                    # load index, search
  evaluation/                   # gold JSONL + metrics scripts
  prompts/                      # assist system template (versioned)

serving/api/routes_assist.py    # POST /v1/assist
serving/api/schemas.py          # add Assist* models; keep Predict* untouched
serving/services/assist.py      # orchestrate retrieve + generate + parse
serving/parsing/assist_output.py
serving/adapters/llamacpp_client.py   # reuse as-is
serving/config.py               # additive assist/RAG settings

tests/test_assist_api.py        # mocked retrieval + llama
tests/test_rag_retrieval.py     # tiny fixture index
docs/rag-architecture-assessment.md   # this file
```

**Boundary:** `rag/` must not import FastAPI. `serving` may import `rag.retrieval`. Research `teleconsultations/` stays out of RAG ingestion.

---

## 19. Phased implementation plan

| Phase | Deliverable | Likely files | Tests | Acceptance |
| --- | --- | --- | --- | --- |
| **0** | This assessment (done when approved) | `docs/rag-architecture-assessment.md` | n/a | Product + scientific boundary agreed |
| **1** | Source registry schema + empty DB/YAML; **no downloads** until allowlist signed off | `rag/sources/` | Schema validation | All metadata fields present; `source_type` constrained |
| **2** | Parse + section-aware chunk CLI on the three approved PDFs | `rag/parsing`, `rag/chunk` | Fixture PDF / synthetic text → headings, RATC span | Chunks have `section_path` + `document_id` |
| **3** | Embed + write SQLite/FAISS | `rag/embeddings`, `rag/index` | Dimensionality + round-trip search | Manifest pins model revision |
| **4** | Retrieval gold set + Recall@k | `rag/evaluation/` | CI on fixture index | Gate metric met |
| **5** | `POST /v1/assist` + Qwen + parser | `serving/api/routes_assist.py`, … | Mocked llama + fake chunks; predict tests still green | `/v1/predict` unchanged |
| **6** | Human grounding rubric on 10–20 items | evaluation sheets | Safety unittests | Citation/faithfulness notes filed |
| **7** | Compose volume + env + README runbook | `docker-compose.serving.yml`, `serving/README.md` | `compose config` | Index ro-mounted; no GGUF in git |
| **8** | Optional hybrid BM25 / e5-base / LangChain **only if** metrics demand it | TBD | A/B Recall@k | Written justification |

**Ordering note:** Phase 4 **before** 5 is intentional: do not generate against a retriever that cannot find the right section.

---

## 20. Risks / unresolved decisions

1. **Which exact official URLs** enter the allowlist (legal + scope)? Not chosen here; no downloads yet.  
2. **PDF layout quality** may force per-document parse rules.  
3. **4096 context** may truncate assist prompts; measure before raising ctx.  
4. **Qwen JSON** for nested suggestions may be brittle; may flatten schema.  
5. **Specialty filter** vs missing cross-cutting manuals — merge strategy needs gold-set evidence.  
6. **Whether indexes are gitignored** vs published (size + license of embeddings of official text).  
7. **UFAM/Telessaúde AM local protocols** vs national manuals — jurisdiction metadata must be correct or suggestions will over-claim.  
8. **Portuguese e5-small quality** on bureaucratic Portuguese — may need e5-base.  
9. **Superseded documents** — `status` must be maintained or citations will be stale.

---

## 21. Explicit Phase-1 implementation recommendation

**Next implementation phase (after this document is approved): Phase 1 only.**

- Create `rag/sources/` registry **schema** and an empty `registry.yaml.example` (no live URLs required, or placeholders clearly marked `TODO_URL`).
- Document allowlist process (human approval of `authority` + `source_url`).
- Do **not** fetch PDFs, do **not** add FastAPI routes, do **not** add sentence-transformers to `requirements-serving.txt` yet, do **not** change `/v1/predict`, do **not** touch result tables.

**Stop condition for Phase 1:** a reviewer can fill a registry row for a real official document without changing the schema.

**Phase 1 delivered:** registry schema + [`docs/rag-source-registry.md`](rag-source-registry.md).  
**Acquisition and parse:** local PDF import + [`docs/rag-parsing-quality-audit.md`](rag-parsing-quality-audit.md).  
**Chunking (`chunk_v1`) delivered:** `rag/chunk/`, `python -m rag.chunk`, [`docs/rag-chunking-quality-audit.md`](rag-chunking-quality-audit.md).  
**Offline retrieval eval delivered:** frozen 27-query gold set; supported lexical TF-IDF; experimental E5 and hybrid RRF. [`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md).

**Next implementation phase (historical):** request-style retrieval was evaluated on 18 synthetic serving-shaped scenarios ([`docs/rag-request-retrieval-quality-audit.md`](rag-request-retrieval-quality-audit.md)). Lexical Any-evidence@5 is 0.78 and coverage@5 is 0.69 — **not** enough to start `/v1/assist`. Keep lexical TF-IDF; keep explicit empty-field encoding. E5/hybrid remain experimental.

**Later phases delivered (supersede the “next phase” line above):** two-track evidence assembly, criterion-aware packing, assessment vs generation-policy split, token-aware context selection, and offline grounded generation through **v4**. Terminal recommendation **B** — evidence works; generator not reliable enough. **`/v1/assist` remains unimplemented.** Detailed audits: [`docs/rag-evidence-assembly-quality-audit.md`](rag-evidence-assembly-quality-audit.md), [`docs/rag-evidence-packing-quality-audit.md`](rag-evidence-packing-quality-audit.md), [`docs/rag-context-selection-quality-audit.md`](rag-context-selection-quality-audit.md), [`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md).

---

## Chat summary (for the following message)

See the concise summary in the companion chat reply: architecture, embedding, store, framework, endpoint, first phase, open questions.
