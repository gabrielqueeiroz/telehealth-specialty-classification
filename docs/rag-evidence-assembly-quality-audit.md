# RAG evidence-assembly quality audit (two-track retrieval)

**Date:** 2026-09-01  
**Criteria set:** `criteria_v1` ([`rag/retrieval/criteria.yaml`](../rag/retrieval/criteria.yaml))  
**Corpus:** existing `chunk_v1` JSONL only (71 chunks; no new documents)  
**Gold:** frozen [`rag/eval/request_retrieval_gold.yaml`](../rag/eval/request_retrieval_gold.yaml) (18 synthetic scenarios; **not modified**)  
**Retriever:** lexical TF-IDF (supported v1 path; **not retuned** on these 18 scenarios)  
**Not in scope:** generation, `/v1/assist`, historical requests, medical correctness, specialty routing, `chunk_v1` changes.

This is a **development benchmark of evidence acquisition**, not clinical validation
and not a generation-quality study.

```text
python -m rag.eval evidence-assembly --output <utf8.json>
```

The frozen 27-query document-style gold set was **not** modified.

---

## 1. Why request-content retrieval alone fails on missing information

A request cannot lexically express information that is absent from the request.

Track A (the current default) turns the five serving fields into labeled Portuguese
lines, with empty values written as `não informado`, then runs one TF-IDF query.
That can recover RATC Anexo I Art. 2º when *some* clinical tokens plus empty
labels overlap the information-model wording. It has no reliable reason to
retrieve:

- clinical-evolution guidance when evolution was never written;
- focus / secondary-focus guidance when the professional asked one vague question;
- scope guidance when the request never says “escopo”;
- telerregulation evaluation guidance when the request is a clinical note, not a
  question about how the núcleo evaluates submissions.

The previous request-style audit measured this directly (explicit empty fields,
lexical only):

| | Any@3 | Cov@3 | Any@5 | Cov@5 |
| --- | ---: | ---: | ---: | ---: |
| Track A (this rerun) | 0.611 | 0.556 | 0.778 | 0.694 |

Those numbers match the frozen request-style benchmark. A single generic
completeness-query ablation helped Art. 2º and still left focus/scope/telerreg
gaps. This document evaluates a **deterministic two-track policy** instead of
that ad-hoc union.

---

## 2. Two-track architecture

| Track | Question | Input | Runtime |
| --- | --- | --- | --- |
| **A — request content** | What official guidance is relevant to what the professional wrote? | Structured request with explicit empty fields | lexical TF-IDF |
| **B — criteria** | What official criteria are needed to assess completeness/structure? | Generic probes from the criteria registry | lexical TF-IDF per applicable criterion |
| **Policy (variant C only)** | What stable completeness rule is always required for this task? | RATC Anexo I Art. 2º by `document_id` + `section_path` | load, not search |

No LLM chooses what to retrieve. Scores from different queries are **not** added.
Evidence is merged by `chunk_id`, keeping every retrieval origin.

```text
origin ∈ { request_content, criterion:<criterion_id>, universal_policy }
```

### Retrieval vs policy context

**Retrieval** finds context-dependent evidence (focus, scope, format, telerreg
leaves) that may or may not matter for a given request.

**Stable universal policy** may be loaded as policy context when a section is
required for every completeness assessment. On this corpus that candidate is
RATC Anexo I Art. 2º (837 characters).

Universal inclusion of that section is **not** a normative retrieval boost:
`guidance_role` still does not change TF-IDF scores. Conflict policy is
unchanged (RATC 2026 current; 2013 manuals complementary; current normative
text wins when guidance actually conflicts). Policy load only guarantees that
the information-model section is present in the evidence set.

---

## 3. Criteria registry v1 (8 probes)

Probes represent **criteria categories**, not scenario-specific answers. Wording
is taken from official RATC Art. 2º/3º lists and 2013 heading language. The
registry stores **no chunk IDs**. `expected_sections` exist for development
validation and failure analysis; the application path still **retrieves**.

| `criterion_id` | Official source justification | Applicability |
| --- | --- | --- |
| `request_information_model` | RATC Anexo I Art. 2º solicitation record; solicitation 2.1 Motivação as complementary assembly guidance | always |
| `principal_question_clarity` | Art. 2º item I (dúvida principal direta, clara e específica); solicitation 2.2 on clarity/objectivity | always |
| `clinical_case_information` | Art. 2º item II (sinais, histórico, exames se houver, tratamentos em curso, evolução) | always |
| `focus_primary_secondary` | Solicitation 2.2; telerregulation 2.1.5 | ≥2 `?`, or ≥2 numbered items, or dúvida ≤ 80 characters |
| `request_scope` | Solicitation 2.2.1 Escopo; telerregulation 2.1.1 Escopo | ≥2 `?` / numbered items, or dúvida ≥ 120 characters, or ≥3 empty clinical fields |
| `request_format` | Solicitation 2.4; telerregulation 2.1.3 | request text contains formato / síncrona / assíncrona (folded) |
| `telerregulation_evaluation` | Telerregulation 2.1 Avaliação da Solicitação | format tokens, or the same multi/long-question cues as scope |
| `teleconsultor_response_boundaries` | RATC Anexo I Art. 3º item IV (apoio à decisão, sem prescrição direta ao paciente) | always |

Applicability uses only observable structure: empty vs non-empty fields, dúvida
length, question-mark count, numbered items, and explicit format tokens. It does
**not** infer whether an exam was medically necessary, whether a treatment should
have been prescribed, whether a diagnosis is correct, or whether referral is
appropriate.

Example of the allowed distinction: `clinicalexam` empty may justify retrieving
the official “relevant clinical information” criterion. It must not produce
“physical examination was medically required for this patient.”

Isolated probe check (lexical top-3, not used as a lookup table): every v1 probe
retrieves at least one `expected_section` at rank 1.

---

## 4. Evidence budget

Configurable character budget, default **8000** characters (`default_max_evidence_chars`).
No tokenizer. Approximate generation window used only for reporting:
`approx_generation_chars = 16384` (~4096 tokens × 4 characters).

Rules:

- whole chunks only (a legal section is never truncated mid-text);
- core / `universal_policy` items are preserved;
- remaining items kept in assembly order until the budget is exceeded, then skipped.

Assembly order: policy (C) → applicable Track B probes in registry order → Track A.

This budget was **not** tuned to maximize the 18-scenario score.

---

## 5. Variants compared

| Variant | Composition |
| --- | --- |
| **A** | Track A only (current baseline) |
| **B** | Track A + applicable criteria probes |
| **C** | Track A + always-include core RATC Art. 2º as policy + other criteria probes |

---

## 6. A / B / C results (18 frozen scenarios)

Track A ranked metrics are identical across variants (the request query is
unchanged). B/C are **evidence-set** systems; Any-evidence@k is not their
primary score.

### Ranked Track A (all variants)

| | Any@3 | Cov@3 | Any@5 | Cov@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| lexical explicit | 0.611 | 0.556 | 0.778 | 0.694 | 0.465 |

### Assembled evidence sets

**Full evidence-set coverage** = fraction of all primary gold labels present
(micro-average over 23 primary labels).  
**Complete-scenario rate** = fraction of scenarios where **all** primary gold
is present.

| Variant | When | Full-set coverage | Mean scenario coverage | Complete-scenario rate | Any-evidence rate |
| --- | --- | ---: | ---: | ---: | ---: |
| A | before budget | 0.609 | 0.694 | 0.611 | 0.778 |
| A | after 8000 chars | 0.609 | 0.694 | 0.611 | 0.778 |
| **B** | **before budget** | **0.913** | **0.944** | **0.889** | **1.000** |
| B | after 8000 chars | 0.696 | 0.778 | 0.722 | 0.833 |
| **C** | **before budget** | **0.913** | **0.944** | **0.889** | **1.000** |
| C | after 8000 chars | 0.696 | 0.778 | 0.722 | 0.833 |

B and C are **identical** on this gold set. Track B already retrieves Anexo I
Art. 2º on every scenario, so loading it as policy does not add new labels.

### Context / budget

| Variant | Mean chunks after | Mean chars before | Mean chars after | Max chars after |
| --- | ---: | ---: | ---: | ---: |
| A | 3.94 | 9717 | 7095 | 7967 |
| B / C | 7.00 | 25063 | 7693 | 7951 |

Before budget, B/C assemble ~25k characters (~6.3k rough tokens). That does not
fit a 4096-token generation window. After 8000 characters (~2k rough tokens),
context pressure vs 16384 is about 0.47.

---

## 7. Per-scenario coverage (variant B/C)

Complete after budget unless noted.

| Scenario | Before | After | Remaining miss (after budget) |
| --- | ---: | ---: | --- |
| `req-vague-case` | 1.0 | 1.0 | — |
| `req-weak-symptoms` | 1.0 | 1.0 | — |
| `req-missing-history` | 1.0 | 1.0 | — |
| `req-missing-exam` | 1.0 | 1.0 | — |
| `req-exam-referenced` | 1.0 | 1.0 | — |
| `req-missing-treatment` | 1.0 | 1.0 | — |
| `req-missing-evolution` | 1.0 | 1.0 | — |
| `req-almost-empty` | 0.5 | 0.5 | solicitation 2.1 Motivação |
| `req-vague-question` | 1.0 | 1.0 | — |
| `req-overly-broad-question` | 0.5 | 0.0 | 2.2 retrieval miss; 2.2.1 Escopo budget eviction |
| `req-multiple-questions` | 1.0 | 0.5 | telerreg 2.1.5 budget eviction |
| `req-clear-question-thin-exam` | 1.0 | 1.0 | — |
| `req-poor-scope` | 1.0 | 0.0 | both Escopo leaves budget eviction |
| `req-enfoque-format` | 1.0 | 1.0 | — |
| `req-telerreg-eval` | 1.0 | 0.0 | telerreg 2.1 parent budget eviction |
| `req-well-formed-hypertension` | 1.0 | 1.0 | — |
| `req-well-formed-skin` | 1.0 | 1.0 | — |
| `req-well-formed-thyroid` | 1.0 | 1.0 | — |

Track A had recovered none of the primary evidence at top-5 for
`req-well-formed-skin`, `req-overly-broad-question`, `req-poor-scope`, and
`req-telerreg-eval`. Criteria probes recover those **before budget**, except
`req-overly-broad-question` still missing solicitation 2.2 and
`req-almost-empty` still missing parent 2.1 Motivação.

---

## 8. Failure analysis (remaining misses)

`chunk_v1` was **not** changed.

### Before budget (evidence acquisition)

Only two primary labels are missing (2 of 23):

1. **`req-almost-empty` → solicitation 2.1 Motivação**  
   `clinical_case_information` is applicable and retrieves the **sibling**
   `2.1.1 Casos pessoais / teleconsulta` rather than the parent 2.1 chunk.
   Classification: **criterion retrieval miss** (competing sibling), with a
   **source/chunk limitation** (parent vs leaf). A new probe was **not** added
   to repair this one miss.

2. **`req-overly-broad-question` → solicitation 2.2 Foco**  
   Focus applicability did not fire: one long question, not two `?`, not numbered,
   and longer than 80 characters. `principal_question_clarity` (always on)
   retrieved Art. 2º / Art. 3º, not 2.2. Scope *did* fire and retrieved 2.2.1.
   Classification: **criterion applicability failed** for focus, plus
   **criterion retrieval miss** for 2.2 via the always-on clarity probe.
   Applicability was **not** widened to catch this single long question.

### After budget (packing)

Four additional complete-scenario failures are **budget eviction** of
complementary gold that had already been retrieved:

| Scenario | Evicted gold | Why it fell off the 8000-char prefix |
| --- | --- | --- |
| `req-overly-broad-question` | 2.2.1 Escopo (1154) | Art. 2º + Art. 3º (2399) + other RATC siblings consumed the prefix |
| `req-multiple-questions` | telerreg 2.1.5 (2370) | focus hits sit after always-on RATC / Art. 3º |
| `req-poor-scope` | both Escopo leaves | same packing order |
| `req-telerreg-eval` | telerreg 2.1 parent (373) | retrieved at Track B rank 1, but assembled after Art. 3º / format chunks that overflow |

Always-on `teleconsultor_response_boundaries` contributes Anexo I Art. 3º
(2399 characters) to every B/C set. That is official response-boundary text,
not request-completeness gold, and it is expensive in this budget. It was kept
in v1 because later grounded generation must not invent a prescription; it is
**not** treated as a retrieval boost.

Telerreg 2.1 parent is a short, figure-heavy chunk (373 characters, “Figura 3”).
When it is present before budget and dropped after, the tag is budget eviction
rather than figure-only. Figure-only remains a corpus limitation if generation
later needs that heading’s diagram.

No remaining miss was classified as gold ambiguity. Gold labels were not edited.

---

## 9. Leakage review

The 18 synthetic scenarios did **not** define the probes.

- `criteria.yaml` contains no `req-` ids and none of the distinctive scenario
  strings (`O que fazer?`, `Como manejar esse caso`, holter, municipal scale
  reorganization, etc.).
- Each probe is a generic Portuguese request about official request structure.
  It would still be a reasonable completeness probe if the 18 fixtures were
  deleted.
- No probe was added to repair a single benchmark miss (Motivação parent; 2.2
  on the long territorial question).
- Historical clinical requests were not used as retrieval evidence, probe text,
  or applicability rules.
- Isolated top-1 hits match official headings (Art. 2º, 2.2, Escopo, Formato,
  telerreg 2.1, Art. 3º), which is expected for source-derived probes and is
  **not** a chunk-id lookup at runtime.

---

## 10. Should core RATC evidence be universal policy context?

**Yes, as architecture; not because variant C won these 18 labels.**

Anexo I Art. 2º is the current solicitation information model. It is 837
characters, cheap, and required to *assess* completeness even for well-formed
controls. Loading it by stable `document_id` + `section_path` states that
requirement honestly, instead of pretending a search discovered a universal
rule.

On this benchmark C did not beat B: Track B already retrieves that section.
The policy load is still the right product distinction (policy context vs
context-dependent retrieval) and a guard if a future request’s clinical
vocabulary drowns the Art. 2º probe.

It remains **not** a normative score boost.

---

## 11. Is the evidence layer sufficient to begin grounded generation?

**No. Do not implement `/v1/assist`.**

Two-track retrieval is a real acquisition gain: complete-scenario rate
0.611 → **0.889 before budget**, and every scenario has at least one primary
hit. That is still not a complete evidence set for generation:

- two primary labels remain missing before packing;
- the assembled pre-budget set is ~25k characters, too large for a 4096-token
  window;
- the conservative 8000-character **naive** budget drops complementary
  focus/scope/telerreg evidence (complete-scenario rate falls to 0.722).
  Criterion-aware evidence-unit packing is evaluated separately in
  [`docs/rag-evidence-packing-quality-audit.md`](rag-evidence-packing-quality-audit.md).

Generation quality was not measured. This audit must not be cited as clinical
validation.

If evidence packing / context selection later becomes satisfactory on synthetic scenarios, the
previously stated order still applies:

1. implement grounded generation;
2. evaluate generation on synthetic cases;
3. only then design privacy-safe retrospective evaluation on historical
   requests as **inputs**, never as retrieval evidence;
4. compare flags with operational pendency/devolution proxies;
5. obtain human review where feasible.

---

## 12. Unresolved issues

- Packing (naive 8000-char prefix): always-on Art. 3º and RATC sibling hits
  occupy budget before complementary gold. Criterion-aware evidence units
  improve this without changing retrieval; see
  [`docs/rag-evidence-packing-quality-audit.md`](rag-evidence-packing-quality-audit.md).
- Parent vs leaf: 2.1 Motivação vs 2.1.1; telerreg 2.1 vs 2.1.x. `chunk_v1`
  unchanged.
- Conservative focus applicability misses a long single multi-topic question.
- 18 synthetic scenarios only; architecture-selection set, not a published IR
  study.
- No historical requests in the corpus or the registry.
