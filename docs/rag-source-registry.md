# Official source registry and local acquisition

This document describes **repository-level source governance** for an
**offline** RAG experiment over **official guidance**. It is **not** part of the
reported Master’s specialty-classification results and does **not** change
`/v1/predict`.

**Implemented now**

- Git-reviewed allowlist of **three** official sources
- Local PDF import for registered, approved, non-superseded ids
- SHA-256 + sidecar provenance under gitignored `rag/raw/`
- PDF page-text parse (`pypdf`) plus **structure-aware chunking** (`python -m rag.chunk`)
- Offline lexical retrieval evaluation, including a **request-style** gold set
  (`python -m rag.eval request-retrieval`)
- Offline grounded-generation **evaluation** (no HTTP route)

**Not implemented:** HTTP download of official PDFs, FAISS / vector databases as a
product dependency, `POST /v1/assist`, LangChain / LlamaIndex / LangGraph,
specialty-aware retrieval.

Framing: grounded assistance for structuring telehealth requests using official
telehealth/referral guidance. After evaluation, the assistive endpoint was
**withheld** (recommendation **B**). The system must not diagnose, prescribe,
autonomously route patients, or treat historical cases as normative evidence.
The professional decides whether to change a request.

## Why v1 uses official sources only

The specialty classifier is trained on historical teleconsultations. Those
cases are **not** independently validated as a gold standard for request
quality and may carry institutional or process bias. They must not be treated
as normative clinical guidance.

The first RAG corpus is this curated official set only. Do not expand it
without a new registry review.

## Initial three-source corpus

| `document_id` | Role | Year | Type |
| --- | --- | --- | --- |
| `gm-ms-portaria-10341-2026-ratc` | **normative** (highest priority) | 2026-03-12 | RATC information model (Portaria GM/MS 10.341) |
| `ms-ufrgs-manual-telessaude-solicitacao-2013` | complementary | 2013 | Teleconsultation request protocol |
| `ms-ufrgs-manual-telessaude-telerregulacao-2013` | complementary | 2013 | Teleconsultation telerregulation protocol |

All three are `source_type: official_guidance`, `status: active`, `approved: true`,
`approved_by: gabrielqueeiroz`, `jurisdiction: BR-national`.

### 1. RATC — current normative source

- **Title:** Portaria GM/MS nº 10.341, de 12 de março de 2026
- **Authority:** Ministério da Saúde
- **Authoritative `source_url`:** `https://bvsms.saude.gov.br/bvs/saudelegis/gm/2026/prt10341_16_03_2026.html` (BVS HTML of the Portaria)
- **Local artifact:** a PDF reproduction of the Diário Oficial da União may be imported; **do not replace** `source_url` with a mirror
- Concepts in scope (do not invent extras): principal question should be direct, clear and specific; clinical case report should be objective, clear and technically grounded; relevant information may include signs, symptoms, clinical history, examination results, ongoing treatments, clinical evolution and other pertinent observations; teleconsultor guidance should support professional decision-making and **not** constitute direct prescription to the patient

### 2. Request protocol (complementary)

- **Title:** Manual de Telessaúde para a Atenção Básica / Atenção Primária à Saúde: Protocolo de Solicitação de Teleconsultorias
- **Authority:** Ministério da Saúde / Universidade Federal do Rio Grande do Sul
- **Publication:** Brasília: Ministério da Saúde, 2013, 36 p., ISBN 978-85-334-2010-6
- **`source_url`:** official Ministry/SAPS publication page on gov.br (not a guessed BVS PDF filename)
- Concepts: assembling the request, motivation, primary/secondary focus, scope, approach, synchronous vs asynchronous format, clarity and objectivity

### 3. Telerregulation protocol (complementary)

- **Title:** Manual de Telessaúde para a Atenção Básica / Atenção Primária à Saúde: Protocolo de Telerregulação de Teleconsultorias
- **Authority:** Ministério da Saúde / Universidade Federal do Rio Grande do Sul
- **Publication:** Brasília: Ministério da Saúde, 2013, 42 p., ISBN 978-85-334-2012-0
- **`source_url`:** `https://hdl.handle.net/10183/143220` (persistent handle from the UFRGS institutional catalog of this MS/UFRGS manual; no guessed BVS PDF path was recorded)
- Concepts: evaluation of request scope, format, requester/professional context, primary/secondary focus, classification/telerregulation flow

The 2013 manuals remain `status: active` because they are still usable **complementary** guidance. They are **not** superseded rows and they are **not** equal in authority to the 2026 Portaria.

## Authority vs jurisdiction vs guidance role

| Field | Meaning | Examples |
| --- | --- | --- |
| `authority` | Who published | `Ministério da Saúde`, `Ministério da Saúde / Universidade Federal do Rio Grande do Sul` |
| `jurisdiction` | Where it applies | `BR-national` |
| `guidance_role` | How to rank on conflict | `normative` (RATC) vs `complementary` (2013 manuals) |

`jurisdiction` is a closed vocabulary: `BR-national`, `SUS-national`, or a Brazilian UF/DF code.

**Temporal / conflict rule:** `guidance_role` is **not** a retrieval pre-filter.
Semantically relevant **normative and complementary** passages may both be
retrieved. When they **conflict**, **normative** (RATC 2026) wins. Complementary
2013 manuals may still add detail when they do not conflict. Never drop a
highly relevant complementary passage solely because a normative document
exists. Do not silently rewrite the 2013 texts.

`SourceDocument.retrieval_precedence_key()` is for conflict ranking / grounding,
not for excluding complementary documents from the candidate set.

`publication_date` may be `YYYY` or `YYYY-MM-DD` so a year-only imprint (2013) is not given a fabricated day.

## Registry format

YAML at [`rag/sources/registry.yaml`](../rag/sources/registry.yaml). Chosen for Git review (comments, diffs). JSON/CSV were rejected for this governance file.

```text
python -m rag.sources
python -m rag.chunk --all
python -m unittest tests.test_rag_source_registry tests.test_rag_acquire tests.test_rag_parsing tests.test_rag_chunking -v
```

PyYAML is in `requirements.txt`. RAG extras (pypdf) are in [`requirements-rag.txt`](../requirements-rag.txt). Nothing RAG-specific is added to `requirements-serving.txt`.

## Schema fields

Required: `document_id`, `title`, `authority`, `jurisdiction`, `source_url`,
`document_type`, `status`, `source_type`, `approved`.

Optional: `specialty`, `publication_date` (`YYYY` or `YYYY-MM-DD`), `effective_date`,
`retrieved_at`, `version`, `supersedes_document_id`, `notes`, `sha256`,
`local_path`, `approved_by` (required when `approved: true`), `approval_note`,
`approved_at`, **`guidance_role`** (`normative` \| `complementary`).

`sha256` and `local_path` in Git stay **null** for this corpus. After local
import they live in the **gitignored sidecar** `rag/raw/<document_id>/manifest.json`
so importing a PDF does not dirty `registry.yaml`.

## Allowlist and local acquisition

Ingestion **must not** fetch arbitrary URLs. This phase has **no HTTP client**.

```text
python -m rag.acquire --document-id gm-ms-portaria-10341-2026-ratc --file C:\path\to\verified.pdf
```

The importer:

1. Loads `registry.yaml` (local YAML only).
2. Rejects unknown, unapproved, or superseded `document_id`.
3. Rejects `http(s)://` as `--file`.
4. Accepts PDF only (`%PDF-` magic + `.pdf` suffix).
5. Copies to `rag/raw/<document_id>/source.pdf` (deterministic name).
6. Computes SHA-256; refuses to overwrite a **different** hash unless `--force`.
7. Writes `manifest.json` linking artifact → `document_id`, official `source_url`, role, hash, size.
8. Prints JSON metadata (id, destination, hash, size, status). Does **not** print PDF text.

`source_url` remains provenance of the **official** publication (HTML for RATC).
The acquired file may be a PDF even when that URL is HTML.

## Parsing then chunking

`rag.parsing.parse_pdf` extracts **per-page text** with **pypdf** and attaches
registry provenance (`document_id`, `source_url`, `guidance_role`, …).
Limitations: no OCR; scanned or figure-only pages may be empty.

`rag.chunk` is a **separate** layer:

1. Conservative normalize (whitespace, line endings, safe `-\n` dehyphenation).
2. Deterministic header/footer strip.
3. Skip empty and figure-only pages.
4. RATC-only span filter: keep `PORTARIA GM/MS Nº 10.341` through Anexo I (RATC);
   stop before Anexo II / Portaria 10.342. Mentions of RELC **inside** 10.341 stay.
5. Structural segmentation (RATC `Art.` / `ANEXO I`; manuals’ numbered headings).
6. Character-based assembly (`chunk_v1`: target 1200–2000, hard max 3000). Starting
   defaults, not claimed optima.

Every chunk stores `chunk_id` (deterministic hash, no UUID), `document_id`,
`guidance_role`, `title`, `jurisdiction`, `source_url`, `publication_date`,
`page_start` / `page_end`, `section`, `section_path`, and `text`. Heading context
for split sections lives in metadata (`section_path`), not as duplicated body
preambles.

```text
python -m rag.chunk --document-id <id>
python -m rag.chunk --all
```

Operates only on already acquired PDFs. Does **not** fetch URLs.

Quality notes: [`docs/rag-parsing-quality-audit.md`](rag-parsing-quality-audit.md),
[`docs/rag-chunking-quality-audit.md`](rag-chunking-quality-audit.md),
[`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md).

## Committed vs generated

| Committed | Generated (gitignored) |
| --- | --- |
| `rag/sources/registry.yaml` | `rag/raw/<id>/source.pdf` |
| schema / validation / acquire / parsing / chunking code | `rag/raw/<id>/manifest.json` |
| `docs/rag-source-registry.md` | `rag/parsed/<id>/chunks.jsonl` |
| `docs/rag-chunking-quality-audit.md` | `rag/parsed/<id>/chunk_summary.json` |
| `docs/rag-retrieval-quality-audit.md` | `rag/index/<index_id>/` (`vectors.npy`, metadata, manifest) |
| `rag/eval/retrieval_gold.yaml` | Hugging Face model cache (outside the repo) |
| `rag/eval/request_retrieval_gold.yaml` | |
| `rag/raw/.gitkeep`, `rag/parsed/.gitkeep` | FAISS / sqlite if ever added |

## Reproducibility

```text
pip install -r requirements-rag.txt
python -m rag.sources
python -m rag.acquire --document-id <id> --file <local.pdf>
python -m rag.chunk --all
python -m rag.retrieve "Como deve ser descrito o caso clínico?"
python -m unittest discover -s tests -p "test_*.py"
```

Embeddings (optional local E5; first run may download weights from Hugging Face):

```text
pip install -r requirements-rag-embeddings.txt
python -m rag.index build
python -m rag.eval request-retrieval
```

Retrieval quality: [`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md).
Grounded generation (offline, terminal v4): [`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md).
`/v1/assist` is still not implemented.

Official PDFs are **not** in Git. Each developer imports their verified local
copy. Compare `manifest.json` SHA-256 across machines after import.

Extraction quality of the imported three-source corpus:
[`docs/rag-parsing-quality-audit.md`](rag-parsing-quality-audit.md).
Chunk quality: [`docs/rag-chunking-quality-audit.md`](rag-chunking-quality-audit.md).

## Scientific boundary

Do not describe this corpus or importer as evidence that classification
Accuracy or Macro-F1 improved. Holdout tables remain unchanged.
`serving/` (`/v1/predict`) is unchanged.
