# Official source registry (RAG Phase 1)

This document describes **repository-level source governance** for a future
RAG assistant that helps structure telehealth requests using **official
guidance**. It is **not** part of the reported Master’s specialty-classification
results and does **not** change `/v1/predict`.

Phase 1 implements the registry and allowlist only. **No documents are
downloaded. No embeddings, FAISS indexes, or `/v1/assist` endpoint exist yet.**

## Why v1 uses official sources only

The specialty classifier is trained on historical teleconsultations. Those
cases are **not** independently validated as a gold standard for request
quality and may carry institutional or process bias. They must not be treated
as normative clinical guidance.

RAG v1 therefore retrieves from **authoritative public documents** (ministry
manuals, official request/teleregulation protocols, official information
models, official referral/access protocols, and similarly scoped SUS /
public-health guidance). Historical cases, if ever used, will be a **separate
corpus** with a different `source_type` — never mixed into this allowlist.

Framing: grounded assistance for structuring telehealth requests using official
telehealth/referral guidance. The professional decides whether to change a
request. Retrieved text is not “mandatory” unless the cited source says so.

## Authority vs jurisdiction

Keep these fields separate. They answer different questions.

| Field | Meaning | Examples |
| --- | --- | --- |
| `authority` | Who published the document | `Ministério da Saúde`, `SES-AM` |
| `jurisdiction` | Where the guidance applies | `BR-national`, `AM` |

`jurisdiction` is a closed vocabulary: `BR-national`, `SUS-national`, or a
Brazilian UF/DF code (`AM`, `SP`, `DF`, …). Do not encode the publisher in
`jurisdiction`.

## Registry format

The allowlist is **YAML** at [`rag/sources/registry.yaml`](../rag/sources/registry.yaml).

| Format | Fit |
| --- | --- |
| **YAML** (chosen) | Diff-friendly, comments, nested fields, Git review of governance |
| JSON | Strict, no comments, noisier diffs |
| CSV | Awkward for nullable fields and long URLs; weak for nested policy |

`registry.yaml` is committed. Runtime artifacts are gitignored.

Validate without network access:

```text
python -m rag.sources
python -m unittest tests.test_rag_source_registry -v
```

PyYAML is already pinned in `requirements.txt`. This package is **not** added
to `requirements-serving.txt` (classification serving stays independent).

## Schema fields

Required on every document:

| Field | Notes |
| --- | --- |
| `document_id` | Stable slug: `^[a-z][a-z0-9-]*[a-z0-9]$` |
| `title` | Human-readable title |
| `authority` | Publisher |
| `jurisdiction` | Closed vocabulary (see above) |
| `source_url` | Canonical **https** URL (no userinfo) |
| `document_type` | `manual`, `protocol`, `information_model`, `referral_protocol`, `teleregulation_protocol`, `teleconsultation_request_protocol`, `other_official` |
| `status` | `active` \| `superseded` \| `unknown` |
| `source_type` | v1: `official_guidance` only |
| `approved` | Boolean allowlist flag |

Optional until known / until acquisition:

| Field | Notes |
| --- | --- |
| `specialty` | Null unless the document is specialty-scoped |
| `publication_date` | `YYYY-MM-DD` |
| `effective_date` | `YYYY-MM-DD` |
| `retrieved_at` | Set **after** download (`YYYY-MM-DD` or ISO datetime) |
| `version` | Publisher version string; required to distinguish same-URL revisions |
| `supersedes_document_id` | Must reference another `document_id` in the same file |
| `notes` | Reviewer notes |
| `sha256` | Set **after** acquisition (64 hex chars) |
| `local_path` | Relative path under `rag/raw/` **after** download (gitignored) |
| `approved_by` | **Required when `approved: true`** (name/handle, not app auth) |
| `approval_note` | Why this URL is in scope |
| `approved_at` | `YYYY-MM-DD` |

Do not invent dates, versions, authorities, or status for documents that have
not been verified. Leave those fields null (or omit them).

The committed registry currently has **`documents: []`**. Official URLs must be
verified before they are added.

### Example row (not a real source — do not acquire)

```yaml
registry_version: 1
documents:
  - document_id: example-placeholder-do-not-ingest
    title: "EXAMPLE ONLY — not an official document"
    authority: "EXAMPLE — not an official authority"
    jurisdiction: BR-national
    source_url: https://example.invalid/placeholder
    document_type: manual
    specialty: null
    publication_date: null
    effective_date: null
    retrieved_at: null
    version: null
    status: unknown
    supersedes_document_id: null
    source_type: official_guidance
    notes: "Schema illustration only. Not approved for acquisition."
    sha256: null
    local_path: null
    approved: false
    approved_by: null
    approval_note: null
    approved_at: null
```

`example.invalid` is a reserved documentation name; it is not a guessed
ministry URL.

## Allowlist workflow

Ingestion **must not** accept arbitrary URLs. The future acquisition CLI
should:

1. Load `rag/sources/registry.yaml`.
2. Refuse any id/URL not present in the registry.
3. Download **only** rows where `eligible_for_acquisition` is true:
   `approved is true` **and** `status != superseded`.
4. Record `retrieved_at`, `sha256`, and `local_path` (local/runtime metadata
   may live beside gitignored files; the Git registry remains the allowlist).

Adding a source:

1. Open a Git change to `registry.yaml` with `approved: false` and verified
   `source_url` / `authority` / `jurisdiction`. Leave unknown dates null.
2. Reviewer confirms the document is official, in-scope, and public.
3. Set `approved: true`, `approved_by`, optional `approval_note` / `approved_at`.
4. Merge. Acquisition is still a **later phase**.

This is **source governance in Git**, not user login or API authorization.

## Versioning and change detection

Re-ingestion should run when a document’s **content identity** changes, not
merely because someone re-ran a download.

`SourceDocument.reingestion_key()` is:

```text
(document_id, canonical source_url, version, sha256)
```

| Change | Expected later behaviour |
| --- | --- |
| New `version` on the same URL | New row **or** updated row → re-chunk / re-embed |
| Same URL + same version + **new sha256** | Publisher edited bytes without a version bump → re-ingest |
| `status: superseded` + `supersedes_document_id` | Keep the old id for provenance; stop acquiring it |
| `retrieved_at` only | Do **not** re-index if sha256 is unchanged |

Same canonical `source_url` on two rows is allowed **only** when each row has a
**distinct non-empty `version`**. Trailing slashes and host case are normalized
before comparison.

## Committed vs generated artifacts

| Committed | Generated (gitignored; do not add) |
| --- | --- |
| `rag/sources/registry.yaml` | `rag/raw/` downloaded PDFs/HTML |
| `rag/sources/schema.py` | `rag/parsed/` extract caches |
| `rag/sources/validation.py` | `rag/index/` FAISS / numpy / SQLite |
| `docs/rag-source-registry.md` | embedding arrays (`.npy` / `.npz`) |
| this policy | runtime `*.sqlite` / `*.db` under `rag/` |

## How future acquisition will consume the registry

Planned (not implemented):

```text
rag/sources/registry.yaml
        ↓  load_registry()  — local YAML, no HTTP
acquisition_eligible()
        ↓  only approved, non-superseded rows
GET source_url  (allowlisted URL only)
        ↓  write rag/raw/<document_id>/  + sha256
parse → chunk → embed → rag/index/
```

`serving/` stays the classification API until a later phase adds
`POST /v1/assist`. The registry package must not import FastAPI.

## Scientific boundary

Do not describe this registry as evidence that classification Accuracy or
Macro-F1 improved. Holdout tables remain unchanged.
