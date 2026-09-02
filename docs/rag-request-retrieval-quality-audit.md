# RAG request-style retrieval audit (synthetic serving-shaped requests)

**Date:** 2026-09-01  
**Retriever (main):** lexical TF-IDF (supported v1 path)  
**Corpus:** existing `chunk_v1` JSONL only (71 chunks; no new documents)  
**Gold:** [`rag/eval/request_retrieval_gold.yaml`](../rag/eval/request_retrieval_gold.yaml)  
**Not in scope:** generation, `/v1/assist`, E5/hybrid as the main metric, historical
patient requests, medical correctness, specialty routing.

This is a **development benchmark** (18 synthetic scenarios). It is not clinical
validation and must not be cited as holdout classification evidence.

The frozen 27-query **document-style** gold set
([`rag/eval/retrieval_gold.yaml`](../rag/eval/retrieval_gold.yaml)) was **not**
modified. The two benchmarks answer different questions and must stay separate.

```text
python -m rag.eval request-retrieval --output <utf8.json>
```

---

## 1. Why this benchmark is different

| | Document-style (frozen 27) | Request-style (this file) |
| --- | --- | --- |
| Input | A person asking *about the manuals* | A *telehealth request* the manuals are meant to assess |
| Example | “O que a dúvida principal deve conter?” | Five serving fields, some empty |
| What success means | Find the section that *states* the rule | Find the section needed to *judge* that request |
| Query | Natural-language information need | Deterministic labeled field dump |

A system can do well on document-style questions (lexical Recall@3 0.889) and still
fail when the query is a messy clinical request that never mentions “Art. 2º” or
“relato do caso”.

---

## 2. Synthetic scenario methodology

18 hand-written scenarios. No real patients, no historical rows, no PHI (no names,
CPF/CNS, addresses, phones, or emails). Fields follow the serving contract:

`doubts`, `casedescription`, `clinicalexam`, `diagnostichypothesis`, `medicalprescription`.

Labels were assigned from **document meaning** (RATC Anexo I Art. 2º as the current
solicitation record model; 2013 solicitation/telerregulation headings for focus,
scope, format, and evaluation). They were **not** taken from TF-IDF output.

The corpus cannot support judgments about diagnosis, medication choice, or
specialty. Gold targets are completeness/structure/scope/format only.

Well-formed controls still list Art. 2º as primary: assessing completeness requires
the information model even when the scenario is **not** assumed defective.

### Category coverage (tags may overlap)

| Pattern | Scenario ids |
| --- | --- |
| Weak/missing clinical context | `req-vague-case`, `req-weak-symptoms`, `req-missing-history`, `req-missing-exam`, `req-exam-referenced`, `req-missing-treatment`, `req-missing-evolution`, `req-almost-empty`, `req-clear-question-thin-exam` |
| Question quality | `req-almost-empty`, `req-vague-question`, `req-overly-broad-question`, `req-multiple-questions`, plus clear-question / well-formed controls |
| Focus / scope | `req-multiple-questions`, `req-poor-scope`, `req-overly-broad-question`, identifiable-focus controls |
| Format / construction | `req-enfoque-format`, `req-telerreg-eval` |
| Well-formed controls | `req-well-formed-hypertension`, `req-well-formed-skin`, `req-well-formed-thyroid` |

---

## 3. Query construction

Deterministic function `rag.eval.request_query.build_request_query` (no LLM):

```text
Dúvida principal: …
Descrição do caso: …
Exame clínico: …
Hipótese diagnóstica: …
Prescrição/tratamento informado: …
```

Not a bare concat of field values. Not `serving.primary_text` (that skips empty
fields and uppercases for classification).

### Empty-field policy

Two policies were implemented and **both** were measured. The default was chosen
for the product question (can absence be seen?), not by picking the higher score
after the fact.

| Policy | Behaviour | Role |
| --- | --- | --- |
| **`explicit` (default)** | Empty fields stay, value `não informado` | Main evaluation |
| `omit` | Drop empty fields | Controlled comparison |

Rationale for defaulting to `explicit`: the critical experiment is recovering RATC
completeness guidance when `clinicalexam` / treatment / evolution are absent.
Omitting those lines removes the only non-clinical signal that a field was empty.
Field *labels* (`Exame clínico`, `Prescrição/tratamento informado`) also inject
category words that exist in Art. 2º; that is intentional representation of
structure, not query expansion.

---

## 4. Retrieval and metrics

Lexical TF-IDF only for the main numbers. No query expansion, no synonyms, no
normative boost, no `chunk_v1` change. `guidance_role` is not a pre-filter.

| Metric | Meaning |
| --- | --- |
| Any-evidence Recall@k | ≥1 primary section in top-k |
| Evidence coverage@k | fraction of that scenario’s primary sections in top-k |
| MRR | 1 / rank of the first primary hit |

k ∈ {3, 5}. A scenario with two primaries is **not** fully covered if only one
appears.

---

## 5. Aggregate results (lexical, 18 scenarios)

| Condition | Any@3 | Cov@3 | Any@5 | Cov@5 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| **explicit (default)** | 0.611 | 0.556 | **0.778** | **0.694** | 0.465 |
| omit | 0.611 | 0.556 | 0.667 | 0.583 | 0.468 |
| explicit + completeness aux (ablation) | 0.778 | 0.722 | 0.833 | 0.750 | 0.752 |
| omit + completeness aux (ablation) | 0.778 | 0.722 | 0.833 | 0.750 | 0.752 |

`omit` loses two extra missing-field scenarios at top-5 (`req-vague-case`,
`req-clear-question-thin-exam`) that `explicit` recovers. That supports keeping
`explicit` as the request-to-query default.

---

## 6. Missing-field experiment (RATC Art. 2º)

When the request still contains *some* clinical tokens plus explicit empty labels,
lexical retrieval **does** often find Anexo I Art. 2º at rank 1–2:

`req-missing-history`, `req-missing-exam`, `req-missing-treatment`,
`req-missing-evolution`, `req-exam-referenced`, `req-weak-symptoms`.

When almost nothing is filled (`req-almost-empty`, doubt = “O que fazer?”):
Art. 2º is rank **4** under `explicit` (inside top-5) and competing auditoria /
formato chunks sit above it. Coverage is 0.5 because solicitation 2.1 Motivação
is also primary and is missed (a child 2.1.1 appears at rank 5).

**Limitation measured, not fixed:** TF-IDF cannot reliably surface completeness
guidance from absence alone. Empty markers and field labels help; they are not a
substitute for a structure-aware second query. No LLM “fix” was added.

---

## 7. Completeness-query ablation (not default)

Generic auxiliary query (same for every scenario, not gold-tailored):

> Quais informações o registro de solicitação de teleconsultoria deve conter:
> dúvida principal direta, clara e específica; relato do caso clínico objetivo;
> sinais e sintomas; histórico clínico; resultados de exames; tratamentos em
> curso; evolução clínica.

Merge: **best (lowest) rank union** of the request ranking and the auxiliary
ranking, then re-number. Transparent; not a learned fusion.

Effect: Any@5 0.778 → 0.833; coverage@5 0.694 → 0.750; MRR 0.465 → 0.752.
It recovered `req-well-formed-skin` (clinical vocabulary had drowned Art. 2º)
and did **not** fix focus/scope/format misses.

Kept as an ablation. Not the supported default until a later design review.

---

## 8. Incomplete evidence coverage at top-5 (`explicit`)

| id | Cov@5 | First primary | Missing primary | Failure |
| --- | ---: | ---: | --- | --- |
| `req-almost-empty` | 0.5 | 4 (Art. 2º) | solicitation 2.1 Motivação | multiple evidence requirements |
| `req-vague-question` | 0.5 | 1 (Art. 2º) | solicitation 2.2 | multiple evidence / competing sibling (formato, telerreg 2.1.5) |
| `req-overly-broad-question` | 0.0 | — | 2.2 and 2.2.1 Escopo | competing sibling (2.4 Formato, Art. 2º as supporting at rank 2) |
| `req-multiple-questions` | 0.5 | 3 (solicitation 2.2) | telerreg 2.1.5 | multiple evidence requirements |
| `req-poor-scope` | 0.0 | — | both Escopo leaves | competing sibling (formato, Art. 2º, parent 2.2 at rank 5) |
| `req-telerreg-eval` | 0.0 | — | telerreg 2.1 parent | competing sibling / parent vs leaf (2.1.3 at rank 2; Art. 2º at 1) |
| `req-well-formed-skin` | 0.0 | — | Art. 2º | overly generic clinical text vs bureaucratic headings (auditoria, formato) |

Parent vs leaf (`req-telerreg-eval`, `req-poor-scope`) is a gold-grain issue as
well as a retriever issue. Labels were **not** changed after seeing ranks.

Successful Art. 2º retrieval on incomplete clinical records is the easy lexical
overlap subset (the request still says “histórico”, “exame”, “tratamento”,
“evolução”). Focus, scope, and “how telerregulation evaluates a request” remain
weak when those words are not in the request text.

---

## 9. Limitations

- 18 scenarios: architecture-selection set, not a published IR study.
- Synthetic Portuguese, not live Telessaúde AM traffic.
- Coverage treats parent and leaf `section_path` as distinct.
- Completeness auxiliary query paraphrases Art. 2º; that is the diagnostic, not
  a hidden gold leak into the default path.
- 2013 manuals remain complementary; no authority boost was applied.

Historical requests are **not** used here. Later they may be evaluation **inputs**
only, with privacy-safe handling, never retrieval evidence, never committed to
the public repo. Pendency/devolution remain proxies. Human review remains
necessary.

---

## 10. Is retrieval ready for grounded generation?

**No.** Document-style lexical Recall@3 of 0.889 does not carry over.

On realistic request-shaped inputs, default lexical Any-evidence@5 is 0.78 and
mean evidence coverage@5 is 0.69. Several product-relevant cases (broad question,
scope, telerregulation evaluation, a well-formed dermatology control) retrieve
**none** of the primary evidence in the top 5.

A generic completeness query helps the information-model hit rate but does not
repair focus/scope retrieval. That is a possible later multi-query design, not
a license to ship `/v1/assist`.

Supported v1 retriever remains **lexical TF-IDF**. Default request encoding
should keep **explicit empty fields**. Do not implement generation until request-
style coverage is addressed (generic multi-query, or a written decision to
assist only on Art. 2º-style completeness, not focus/scope).

The next measured experiment is two-track evidence assembly (request-content
retrieval plus a versioned criteria registry). See
[`docs/rag-evidence-assembly-quality-audit.md`](rag-evidence-assembly-quality-audit.md).
The frozen 18-scenario gold set was **not** changed for that work.
