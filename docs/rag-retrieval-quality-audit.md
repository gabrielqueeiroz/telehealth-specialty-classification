# RAG retrieval quality audit (three official PDFs, `chunk_v1`)

**Date:** 2026-09-01  
**Scope:** offline semantic retrieval over the existing `chunk_v1` JSONL corpus, evaluated
against a manually labeled gold set.  
**Not in scope:** generation, `POST /v1/assist`, FastAPI exposure, historical clinical
requests as retrieval evidence, embedding fine-tuning, vector databases.

This is a **development benchmark** (27 queries / 71 chunks). The gold set is
**frozen** (`gold_version: 1`). It is not a statistically definitive retrieval
study and must not be cited as holdout classification evidence.

No teleconsultation PHI was indexed. Commands below never download official PDFs.
The first E5 index build may download `intfloat/multilingual-e5-small` from Hugging Face
into the local cache; later retrieve/eval use that cache plus gitignored
`rag/index/e5_small_v1/`.

**Supported retriever:** lexical TF-IDF (`python -m rag.retrieve "…"`).
E5 and hybrid RRF remain experimental.

```text
pip install -r requirements-rag.txt
python -m rag.retrieve "Como deve ser descrito o caso clínico?" --top-k 5
python -m rag.eval retrieval --skip-e5

pip install -r requirements-rag-embeddings.txt
python -m rag.index build
python -m rag.retrieve "…" --method e5
python -m rag.retrieve "…" --method hybrid --candidate-depth 20 --rrf-k 60
python -m rag.eval retrieval --output <utf8.json>
```

---

## 1. Gold-set construction

Tracked file: [`rag/eval/retrieval_gold.yaml`](../rag/eval/retrieval_gold.yaml)
(`gold_version: 1`, `chunking_config_id: chunk_v1`).

Labels were assigned from known document structure (RATC Anexo I articles; numbered
2013 manual headings) and then checked against local `rag/parsed/*/chunks.jsonl`
`section_path` values. They were **not** produced by the embedding model and are not
auto-relabeled at eval time.

Primary target = the section that actually states the requirement or procedure.
Supporting = genuinely related complementary or extra normative context.
Complementary manuals are never marked wrong solely because RATC also exists.
Queries about **current** normative record requirements list RATC as primary.

Where a label was weaker than the others (`tel-fluxo`: figure-only flow pages were
skipped at chunking), the query is marked `review: true`.

Primary gold grain is `(document_id, section_path)`. Optional `chunk_id` was **not**
used as the main label because IDs change with chunk text/config.

### Size and categories

| Category | Queries | Typical information need |
| --- | ---: | --- |
| `ratc_normative` | 11 | Principal question, case report items, teleconsultor guidance, no direct prescription |
| `solicitation` | 9 | How to assemble a request (clarity, focus, scope, approach, format) |
| `telerregulation` | 7 | How a request is evaluated (scope, format, requester, classification, flow) |
| **Total** | **27** | Portuguese formulations a professional or downstream app might ask |

Out of scope by design: diagnosis/treatment questions that would need clinical
guidelines absent from this corpus.

---

## 2. Embedding model and configuration

| Setting | Value |
| --- | --- |
| Model | `intfloat/multilingual-e5-small` |
| Pinned revision | `fd1525a9fd15316a2d503bf26ab031a61d056e98` |
| Dimension | 384 |
| Normalization | L2 (`normalize_embeddings=True`); inner product = cosine |
| Fine-tuning | none |
| External embedding APIs | none |
| Index id | `e5_small_v1` |
| Embedding-text template | `title_section_body_v1` |

Prefixes follow the model’s retrieval convention:

- chunks: `passage: …`
- queries: `query: …`

Exact template (`rag.embed.text.build_passage_text`):

```text
passage: {title}
{section_path}

{body}
```

Queries (`build_query_text`): `query: {whitespace-normalized query}`.

Not embedded: source URL, SHA hashes, chunk IDs, jurisdiction codes. Those remain
structured metadata on the hit.

Dependencies: `requirements-rag-embeddings.txt` (`sentence-transformers==3.4.1` plus
`requirements-rag.txt`). **Not** added to `requirements-serving.txt`. No LangChain,
LlamaIndex, or LangGraph.

---

## 3. Index implementation

Local numpy only. No FAISS, Chroma, pgvector, Pinecone, or Weaviate.

Gitignored directory: `rag/index/e5_small_v1/` (the Python package `rag/index/*.py`
is tracked).

| File | Role |
| --- | --- |
| `vectors.npy` | float32 matrix `(71, 384)`, L2-normalized |
| `metadata.jsonl` | row index → chunk provenance |
| `manifest.json` | `model_id`, `model_revision`, `embedding_dim`, `chunking_config_id`, template id, chunk ids, SHA-256 fingerprint |

Load fails if current `chunk_v1` chunk IDs or template id disagree with the manifest
(stale vectors are not used silently).

This run: **71 chunks**, vectors file **109 184 bytes**, metadata **37 851 bytes**,
manifest **5 902 bytes**. Build on this machine took about **55 s** including the
first Hugging Face download; later gold eval of E5 + lexical was about **14 s**.

Internal API only: `retrieve(query, top_k=5) -> list[RetrievalHit]` with rank, score,
`chunk_id`, `document_id`, `guidance_role`, `publication_date`, section / `section_path`,
page range, and text. Not exposed through FastAPI. No answer generation.

`guidance_role` is **not** a pre-filter. Normative and complementary chunks are both
retrieved. There is **no** global normative boost. Authority remains a future
generation/conflict concern.

---

## 4. Front-matter policy

Chunks with `section == front-matter` stay in the corpus (covers, catalogs, ISBN
pages can identify a document). After scoring, those rows receive a configurable
penalty (`RetrieveConfig.front_matter_penalty`, default **0.08**) so they do not
dominate ordinary topical queries.

On this 27-query gold set, **overall E5 metrics were identical** with penalty 0.08
and with penalty 0.0 (13 top-3 primary misses in both cases). Front-matter did not
appear in the inspected E5 top-3 failures. The knob is kept as the smallest
transparent policy; it is not a tuned optimum.

---

## 5. Metrics (section-level)

Hit if any retrieved chunk matches a gold `(document_id, section_path)`. Multiple
relevant sections are allowed. **Primary** = primary labels only. **Any** = primary
or supporting.

### Overall (27 queries, 71 chunks, penalty 0.08)

| System | Recall@1 P | Recall@3 P | Recall@5 P | MRR P | Recall@1 any | Recall@3 any | Recall@5 any | MRR any |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E5** | 0.407 | 0.519 | 0.704 | 0.493 | 0.481 | 0.704 | 0.889 | 0.619 |
| **Lexical TF-IDF** | 0.630 | 0.889 | 0.926 | 0.744 | 0.741 | 0.963 | 1.000 | 0.836 |

Lexical baseline: tiny numpy TF-IDF cosine in `rag.retrieve.lexical` (Portuguese-aware
token regex, no scikit-learn, no BM25). Same gold set, same front-matter penalty.

**Finding:** `multilingual-e5-small` did **not** improve retrieval over this lexical
baseline. Cosine scores among E5 top hits were tightly clustered (~0.85–0.90), so
ranking among near-duplicate bureaucratic sections is weak. Lexical overlap with
heading terms (foco, escopo, formato, sinais, histórico) is strong on this corpus.

### E5 by category (primary)

| Category | n | R@1 | R@3 | R@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ratc_normative` | 11 | 0.455 | 0.545 | 0.727 | 0.545 |
| `solicitation` | 9 | 0.333 | 0.444 | 0.556 | 0.393 |
| `telerregulation` | 7 | 0.429 | 0.571 | 0.857 | 0.540 |

### Lexical by category (primary)

| Category | n | R@1 | R@3 | R@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ratc_normative` | 11 | 0.818 | 0.909 | 0.909 | 0.849 |
| `solicitation` | 9 | 0.556 | 0.889 | 0.889 | 0.704 |
| `telerregulation` | 7 | 0.429 | 0.857 | 1.000 | 0.631 |

RATC as current-normative source: E5 Recall@3 primary **0.545** vs lexical **0.909**.
Semantic retrieval did **not** naturally prefer RATC before an authority boost.
That is a reason **not** to add a global normative boost yet; it would hide a
ranking problem rather than fix it. Lexical already finds Anexo I Art. 2º/3º more
reliably for several of these queries.

---

## 6. Top-3 primary failure analysis (E5)

Thirteen of 27 queries missed every primary section in the top 3. Heuristic tags
from `rag.eval.failures` were a starting point; categories below are from manual
inspection. Chunking was **not** changed because of these misses.

Short RATC **Portaria** articles (body Art. 2º/3º/4º, 94–140 characters) were kept
atomic and were **not** concatenated. Gold targets for record content are the longer
**Anexo I** articles (Art. 2º = 837 characters; Art. 3º = 2399). Poor E5 rank for
Anexo I Art. 3º is therefore not explained by extreme shortness.

| query_id | Expected primary | Top-3 (abbrev.) | Category | Notes |
| --- | --- | --- | --- | --- |
| `ratc-pergunta-principal` | RATC Anexo I Art. 2º | telerreg 2.2.3; solicitation INTRODUÇÃO; telerreg 2.1.4 | competing similar section; lexical/semantic mismatch | “dúvida principal” never reached Art. 2º in top 5 |
| `ratc-resultados-exames` | RATC Anexo I Art. 2º | telerreg 2.2.2; AVALIAÇÃO DA RESPOSTA; auditoria 3.9 | lexical/semantic mismatch | Art. 2º at rank 4. “Anexar exames” is a list item, not a heading |
| `ratc-evolucao-clinica` | RATC Anexo I Art. 2º | solicitation 2.1.1; telerreg 2.2.3; telerreg 2.1.2 | competing similar section | Art. 2º at rank 4. Manual “casos pessoais” outranks the legal list |
| `ratc-apoio-decisao` | RATC Anexo I Art. 3º | AVALIAÇÃO DA RESPOSTA; telerreg 2.1.4; solicitation 2.1.1 | competing similar section | Art. 3º absent from top 5. Manuals discuss “resposta” at length |
| `ratc-sem-prescricao-direta` | RATC Anexo I Art. 3º | AVALIAÇÃO DA RESPOSTA; solicitation 2.1.1; auditoria 3.7 | competing similar section | Same pattern; Art. 3º is long, not a short-chunk failure |
| `sol-clareza-objetividade` | solicitation 2.2 | auditoria 3.8; auditoria 3.7; solicitation 2.1 | competing similar section | “objetiva” matches **response** audit items, not request focus |
| `sol-foco-principal` | solicitation 2.2 | telerreg 2.1.5; telerreg 2.1.4; solicitation 2.2.1 | competing similar section | Rank 1 is gold **supporting**. Child section 2.2.1 at rank 3 |
| `sol-pergunta-ampla` | solicitation 2.2 | telerreg 2.2.2; INTRODUÇÃO; solicitation 2.1.1 | lexical/semantic mismatch | Paraphrase of “pergunta ampla” did not hit 2.2 |
| `sol-enfoque` | solicitation 2.3 | solicitation 2.2.1; telerreg 2.1.4; solicitation 2.1 | competing similar section | Expected 2.3 at rank 5; supporting telerreg 2.1.4 at rank 2 |
| `sol-formato-sincrono` | solicitation 2.4 | INTRODUÇÃO; telerreg 2.1.3; telerreg 2.1.5 | competing similar section | Supporting telerreg “Formato” at rank 2; solicitation 2.4 missing |
| `tel-escopo` | telerreg 2.1.1 | telerreg 2.1 (parent); 2.2.1; 2.2.4 | competing similar section | Expected leaf at rank 4; parent 2.1 at rank 1 |
| `tel-classificacao` | telerreg 2.1.6 | telerreg 2.2.2; parent 2.1; 2.2.4 | competing similar section | Expected 2.1.6 at rank 5 |
| `tel-fluxo` | telerreg chapter `TELERREGULAÇÃO` | 2.1; 2.1.5; 2.1.1 | gold-label ambiguity | `review: true`; flow figures were skipped; 2.1 is supporting |

Lexical top-3 primary misses were only three: `ratc-pergunta-principal`,
`sol-formato-sincrono`, `tel-fluxo`.

No failure was attributed to front-matter interference.

---

## 7. Representative successful E5 retrievals (primary at rank 1)

Queries that name RATC list items almost verbatim retrieve Anexo I Art. 2º at rank 1,
for example:

- how to write the clinical case report
- which clinical information may be relevant
- signs and symptoms
- clinical history
- additional observations

That is useful, but it is the easy lexical-overlap subset. It does not offset the
misses on “dúvida principal”, prescription limits, or sibling protocol sections.

---

## 8. Known limitations

- 27 queries / 71 chunks: ranking comparisons can flip with a handful of labels.
- Gold is section-level; a parent vs leaf miss is counted as a miss even when the
  parent is thematically close (`tel-escopo`, `tel-classificacao`).
- One reviewed flow label (`tel-fluxo`) is weaker than the rest.
- Shared titles in the embedding template may collapse nearby chunks (not ablated).
- E5-small vs e5-base was not compared.
- Hybrid lexical + dense fusion was not implemented (recommended next, not done).
- `sentence-transformers==3.4.1` currently pulls `transformers` 4.x; keep it out of
  the serving image so classification serving can keep its own stack.
- Windows console redirection can mangle JSON encoding; use `--output` for UTF-8.

---

## 9. Historical telehealth requests — future evaluation only

**Not implemented.** Historical clinical requests must **not** become retrieval
evidence or index content.

They can later be used as **inputs**: given a past request, does an assistant
(once it exists) flag completeness/clarity problems that official guidance would
support? Possible retrospective **proxies** (not ground-truth completeness labels):

- association with historical pendency / complement requests
- returns / devolutions
- progression without pendency
- missing or empty structured clinical fields

Human review remains the stronger validation layer. Do not train or retrieve from
those cases for MUST claims about official procedure.

---

## 10. Hybrid RRF experiment (same frozen gold set)

Question: does rank fusion of lexical + E5 improve on lexical without degrading it?

Gold labels, `chunk_v1`, and the E5 embedding template were **not** changed.
No normative boost. No LLM rerank. No body-only E5 ablation (degradations are
sibling-section competition, not title-prefix collapse).

### RRF configuration

| Knob | Default | Role |
| --- | --- | --- |
| Formula | `sum(1 / (k + rank_i))` over retrievers that returned the chunk | ranks only; no cosine addition |
| `rrf_k` | **60** | conventional; not selected by maximizing this benchmark |
| Candidate depth | **20** | each retriever contributes its top-20 independently; fusion is not top-3-only |
| Served `top_k` | 5 | Recall@k / MRR use this prefix (same metric definition as §5) |
| Tie-break | `(-rrf, chunk_id)` | deterministic |
| `guidance_role` | metadata only | not a pre-filter |

Hits keep `lexical_rank` / `lexical_score` / `e5_rank` / `e5_score` for debugging.

Sensitivity (same 20-deep pools, served metrics): **k = 20, 60, and 100 produced identical** primary Recall@1/3/5 and MRR. k was not tuned against the gold set.

### Aggregate primary metrics (served top-5)

| System | Recall@1 P | Recall@3 P | Recall@5 P | MRR P |
| --- | ---: | ---: | ---: | ---: |
| Lexical TF-IDF | 0.630 | **0.889** | 0.926 | 0.744 |
| E5 | 0.407 | 0.519 | 0.704 | 0.493 |
| Hybrid RRF (k=60, depth=20) | 0.593 | 0.815 | 0.815 | 0.691 |

Primary vs supporting (“any”) is unchanged in definition. Hybrid any-Recall@3 is 0.852 vs lexical 0.963.

### Per-category primary Recall@3

| Category | n | Lexical | E5 | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| RATC / current normative | 11 | **0.909** | 0.545 | 0.727 |
| Solicitation | 9 | **0.889** | 0.444 | 0.778 |
| Telerregulation | 7 | 0.857 | 0.571 | **1.000** |

Hybrid helps telerregulation and hurts RATC and solicitation.

### Hybrid vs lexical (primary rank at depth 20)

5 improved, 16 unchanged, 6 degraded.

Hybrid **lost a lexical top-3 hit** on four queries:
`ratc-apoio-decisao` (1→11), `ratc-sem-prescricao-direta` (3→11),
`sol-clareza-objetividade` (3→10), `sol-pergunta-ampla` (1→16).
In each case E5 did not retrieve the primary target in the top 20 and ranked a
sibling (auditoria “objetiva?”, “avaliação da resposta”, “área profissional”)
highly. RRF **reinforces the agreed wrong neighbor** and pushes the correct
lexical hit down.

Mild degradation still inside top-3: `sol-enfoque` 1→2.

Improvements: `sol-focos-secundarios` 2→1, `sol-formato-sincrono` 8→3,
`tel-avaliacao-solicitacao` 3→1, `tel-classificacao` 3→2, `tel-fluxo` 4→3.

Net top-3 primary hits: lexical 24/27, hybrid 22/27.

### 27-query primary-rank comparison

`null` means the primary section was absent from that retriever’s candidate pool (depth 20).

| query_id | lexical | e5 | hybrid | vs lexical |
| --- | ---: | ---: | ---: | --- |
| ratc-pergunta-principal | 9 | — | 17 | degraded |
| ratc-relato-caso | 1 | 1 | 1 | unchanged |
| ratc-informacoes-relevantes | 1 | 1 | 1 | unchanged |
| ratc-sinais-sintomas | 1 | 1 | 1 | unchanged |
| ratc-historico-clinico | 1 | 1 | 1 | unchanged |
| ratc-resultados-exames | 1 | 4 | 1 | unchanged |
| ratc-tratamentos-curso | 1 | 2 | 1 | unchanged |
| ratc-evolucao-clinica | 1 | 4 | 1 | unchanged |
| ratc-observacoes-adicionais | 1 | 1 | 1 | unchanged |
| ratc-apoio-decisao | 1 | — | 11 | degraded |
| ratc-sem-prescricao-direta | 3 | — | 11 | degraded |
| sol-boa-solicitacao | 1 | 3 | 1 | unchanged |
| sol-clareza-objetividade | 3 | — | 10 | degraded |
| sol-foco-principal | 2 | 6 | 2 | unchanged |
| sol-focos-secundarios | 2 | 1 | 1 | improved |
| sol-pergunta-ampla | 1 | — | 16 | degraded |
| sol-escopo | 1 | 1 | 1 | unchanged |
| sol-enfoque | 1 | 5 | 2 | degraded |
| sol-formato-sincrono | 8 | 6 | 3 | improved |
| sol-montagem | 1 | 1 | 1 | unchanged |
| tel-avaliacao-solicitacao | 3 | 1 | 1 | improved |
| tel-escopo | 1 | 4 | 1 | unchanged |
| tel-formato | 1 | 1 | 1 | unchanged |
| tel-profissional-solicitante | 2 | 3 | 2 | unchanged |
| tel-foco-principal-secundario | 1 | 1 | 1 | unchanged |
| tel-classificacao | 3 | 5 | 2 | improved |
| tel-fluxo | 4 | 6 | 3 | improved |

### The three known lexical top-3 misses

TF-IDF parameters were not tuned. Gold labels were not changed.

**`ratc-pergunta-principal`** — competing sibling, not a vocabulary hole.
Query tokens `dúvida` / `principal` overlap the expected Anexo I Art. 2º body
and also the telerregulation “foco principal” heading. Lexical rank 9 (Art. 1º
at rank 3). E5 never placed Art. 2º in the top 20. Hybrid made this worse (17).
E5 did **not** contribute a useful candidate.

**`sol-formato-sincrono`** — competing sibling plus split 2.4 chunks (2894 + 706
chars). Query tokens `síncrona` / `assíncrona` appear in Art. 3º, INTRODUÇÃO, and
“resposta … assíncrona” more accessibly than solicitation §2.4. E5 rank 6 vs
lexical 8. Hybrid rank 3: this is the one known miss where E5 helped.

**`tel-fluxo`** — `review: true`; figure-only flow pages were skipped at chunking.
Lexical rank 4 (supporting 2.1 at rank 1). E5 rank 6. Hybrid rank 3. Caveat
unchanged: the textual chapter is a weak surrogate for a diagram.

### Did E5 add unique useful evidence?

Rarely, and not enough to pay for the damage. Among known lexical misses, only
`sol-formato-sincrono` has a better E5 rank than lexical. The four lost top-3
hits all have **E5 rank = null** for the primary target: fusion injects
semantically plausible siblings that lexical had ranked below the gold section.

### Retriever recommendation

**A. lexical-only.**

Hybrid is more sophisticated and is **not** better. It matches lexical on most
easy queries, fixes two of three known misses, and simultaneously drops four
queries that lexical already had in the top 3. Primary Recall@3 falls 0.889 →
0.815. Architectural simplicity on a 71-chunk corpus favors TF-IDF.

E5 is kept as an experimental retriever and benchmark. Hybrid RRF remains in
the codebase (`--method hybrid`) but is not the supported default.

Do **not** implement `/v1/assist` yet. Lexical Recall@3 of 0.89 is the best
current selector on this development set, but request-assistance still needs a
generation/grounding design and a written gate beyond 27 queries.

Unresolved: the three lexical misses (especially “dúvida principal” vs “foco
principal”); no query expansion in this phase; `tel-fluxo` remains a weak label.

---

## 11. Recommendation for the next phase

1. Treat **lexical TF-IDF** as the supported offline retriever.
2. Do not promote hybrid or E5 without a new evaluation (new queries or a
   larger corpus), not by retuning RRF k on these 27 items.
3. Do **not** add a global normative boost.
4. Keep `chunk_v1` unless a later eval shows a structural defect (not one miss).
5. Keep `serving/` and `requirements-serving.txt` unchanged until assist has a
   retriever plus a grounding policy.
6. Historical telehealth requests remain **future evaluation inputs**, never
   retrieval evidence (see §9).
7. Request-shaped inputs are a **separate** benchmark:
   [`docs/rag-request-retrieval-quality-audit.md`](rag-request-retrieval-quality-audit.md).
   Do not retune this frozen 27-query set.

Generation is still not justified.
