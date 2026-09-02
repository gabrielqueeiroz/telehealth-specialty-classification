# RAG evidence-packing quality audit

**Date:** 2026-09-01  
**Packing set:** `packing_v1` ([`rag/packing/config.yaml`](../rag/packing/config.yaml))  
**Acquired evidence:** two-track retrieval + universal RATC Anexo I Art. 2º (assembly variant C, **before** packing)  
**Gold:** frozen 18 synthetic scenarios / 23 primary labels (not modified)  
**Not in scope:** generation, `/v1/assist`, `chunk_v1` changes, TF-IDF retuning, criteria-registry patches, historical requests.

This is a **development benchmark of evidence packing**, not clinical validation.

> **Later status:** packing conclusions in this document are frozen. Generation-time context used token-aware selection rather than shipping the 8000-character mixed blob. Offline generation was evaluated; `/v1/assist` remains unimplemented.

```text
python -m rag.eval packing --token-report --output <utf8.json>
```

Declared character budgets (frozen, not chosen after the fact): **6000, 8000, 10000, 12000**.

---

## 1. Acquisition is no longer the main bottleneck

Two-track retrieval already recovers most primary gold **before packing**:

| | Full-set coverage | Complete-scenario rate | Any-evidence rate | Mean raw chars |
| --- | ---: | ---: | ---: | ---: |
| Track A only, naive 8000-char pack | 0.609 | 0.611 | 0.778 | ~7,095 |
| Two-track + Art. 2º **before packing** | **0.913** | **0.889** | **1.000** | **~25,063** |
| Two-track + naive 8000-char prefix | 0.696 | 0.722 | 0.833 | ~7,693 |

The raw acquired set is ~25k characters (~6.3k Qwen tokens of evidence alone). That cannot be dumped into a 4096-token llama.cpp context. Packing is the remaining engineering problem.

Two labels were **never acquired** and cannot be recovered by packing:

- `req-almost-empty` → solicitation **2.1 Motivação**
- `req-overly-broad-question` → solicitation **2.2 Foco**

Those stay classified as **acquisition misses** in every packing run.

---

## 2. Retrieval chunks vs packing evidence units

`chunk_v1` remains the retrieval unit. Packing may derive smaller **evidence units** from a retrieved chunk without rewriting it.

| Field | Role |
| --- | --- |
| `evidence_unit_id` | `{chunk_id}:{start:05d}-{end:05d}` |
| `text` | contiguous substring of the source chunk (no paraphrase) |
| `span` | character offsets; optional `governing_prefix` copied from the same chunk |
| `origins` / `criterion_ids` | why it was retrieved |
| `packed_text` | prefix + span when the heading is not already inside the span |

Art. 2º stays **one atomic unit** (I–IV and the a–f case-report list must not be split). Art. 3º may be split on Roman-numeral clauses, keeping lettered items with their governing clause.

---

## 3. Universal RATC Art. 2º policy

Only Anexo I Art. 2º is loaded as universal policy context (`document_id` + `section_path`, not a chunk-id table). It is the current solicitation information model (~837 characters). Other RATC articles are **not** auto-included.

This is not a TF-IDF score boost. Provenance origin is `universal_policy`.

---

## 4. Packing strategies (same acquired set)

| Code | Strategy |
| --- | --- |
| **A** `naive_prefix` | Current behaviour: preserve Art. 2º, then take acquired chunks in assembly order until the character budget |
| **B** `criterion_whole_chunk` | Criterion-aware allocation, whole `chunk_v1` chunks |
| **C** `criterion_evidence_unit` | Same allocation after deterministic paragraph/legal-list splits |

Criterion-aware allocation (B/C), in order:

1. Reserve universal Art. 2º (never truncated).
2. One strongest unit per **active** criterion (registry order). Completeness criteria that RATC already covers prefer a **normative** unit for that breadth slot.
3. Drop same-chunk overlapping spans / same-section near-copies. Parent/child sections are **not** treated as duplicates.
4. Fill remaining budget: non-redundant parents first, smaller supporting units first among similar rank.

Parent/child rule: a parent is **deprioritized** only if a descendant is also acquired, the parent is a short figure caption or largely overlapping in tokens, **and** it has no unique criterion origin. Distinct focus vs scope material is kept.

Complementary 2013 manuals are not globally discarded. They remain the expected evidence for focus, scope, format, and telerregulation.

The packer does not see scenario IDs, gold paths, or expected chunk IDs.

---

## 5. Token measurement

Exact counts use the local **Qwen2.5-7B-Instruct** `tokenizer.json` via the Hugging Face `tokenizers` library (`requirements-rag-packing-eval.txt`). No Hub download. Not a serving image dependency. Unit tests inject a fake counter.

Declared placeholders (not an implemented prompt):

| Piece | Tokens |
| --- | ---: |
| System/instruction scaffold placeholder | 400 |
| Reserved output | 768 |
| llama.cpp `--ctx-size` | 4096 |

Estimated total = request tokens + 400 + packed-evidence tokens + 768.

---

## 6. Results (18 scenarios, 23 primary labels)

Acquisition reference: full-set **0.913**, complete-scenario **0.889**, any-evidence **1.000**.

### Naive prefix (A)

| Budget | Full-set | Complete | Any | Mean chars | Mean evid. tokens | Mean est. total | Fits 4096 | Packing gold losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6000 | 0.696 | 0.722 | 0.833 | 5663 | 1622 | 2941 | 18/18 | 5 |
| 8000 | 0.696 | 0.722 | 0.833 | 7693 | 2178 | 3496 | 18/18 | 5 |
| 10000 | 0.783 | 0.722 | 0.889 | 9825 | 2783 | 4102 | 9/18 | 3 |
| 12000 | 0.870 | 0.833 | 1.000 | 10766 | 3054 | 4373 | 0/18 | 1 |

### Criterion-aware whole-chunk (B)

| Budget | Full-set | Complete | Any | Mean chars | Mean evid. tokens | Mean est. total | Fits 4096 | Packing gold losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6000 | 0.565 | 0.611 | 0.722 | 5974 | 1677 | 2996 | 18/18 | 8 |
| 8000 | 0.696 | 0.722 | 0.833 | 7803 | 2218 | 3537 | 18/18 | 5 |
| 10000 | 0.826 | 0.778 | 0.944 | 9724 | 2736 | 4054 | 15/18 | 2 |
| 12000 | 0.783 | 0.778 | 0.944 | 11622 | 3280 | 4599 | 0/18 | 3 |

Whole-chunk B is **not** better than naive at 6–8k: always-on Art. 3º (~2399 chars) occupies a breadth slot as one block.

### Criterion-aware evidence units (C)

| Budget | Full-set | Complete | Any | Mean chars | Mean evid. tokens | Mean units | Mean sections | Comp. preserve | Fits 4096 | Packing gold losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6000 | 0.739 | 0.722 | 0.889 | 5880 | 1677 | 8.3 | 6.6 | 0.390 | 18/18 | 4 |
| **8000** | **0.826** | **0.778** | **1.000** | **7908** | **2265** | **10.2** | **7.3** | **0.491** | **18/18** | **2** |
| 10000 | 0.870 | 0.833 | 1.000 | 9856 | 2804 | 10.6 | 7.7 | 0.508 | 8/18 | 1 |
| 12000 | 0.870 | 0.889 | 0.944 | 11860 | 3350 | 12.7 | 8.3 | 0.543 | 0/18 | 1 |

Complementary preservation is the fraction of acquired complementary *sections* still present after packing (not gold coverage). Normative section preservation at 8k units is 0.622 because Art. 3º is split and some RATC siblings are deprioritized; Art. 2º itself is reserved in every packed set.

At 8000 characters, C keeps Art. 2º, splits Art. 3º, and raises full-set coverage 0.696 → 0.826 versus naive packing of the **same** acquired set. Mean estimated total **3584** tokens (median 3576, max 3729) fits 4096 for every scenario.

Evidence efficiency (primary gold labels / packed characters) is an engineering diagnostic only: about **1.3×10⁻⁴** at 8k units (~1 primary label per 8k characters on average, given 23 labels over 18 scenarios).

---

## 7. Was 8k unnecessarily restrictive?

**For a 4096-token generation envelope, no.** 10k/12k improve complete-scenario rate toward the 0.889 acquisition ceiling, but estimated totals frequently exceed 4096 once the 400+768 placeholders are included.

**For coverage alone, yes.** Naive packing at 8k and 6k is identical (0.696 / 0.722): the extra 2k mostly absorbs RATC siblings, not complementary gold. Unit packing **does** use the extra 2k (6k → 8k: full-set 0.739 → 0.826).

Recommended **generation evidence budget** if `/v1/assist` is implemented later: **8000 characters, strategy C (evidence units)**. That is the largest predeclared budget that still fitted 4096 on all 18 synthetic scenarios.

> **Superseded by later evaluation.** Character budgets (6000–12000) remain a **historical packing experiment**. Generation-time envelope enforcement uses **exact rendered Qwen ChatML token accounting** (`token_budget_v1`, safety margin 64, output reserve 384, ctx 4096), not this 8000-character recommendation and not the 400-token scaffold placeholder. `/v1/assist` was **not** implemented. See [`docs/rag-context-selection-quality-audit.md`](rag-context-selection-quality-audit.md) and [`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md).

---

## 8. Packing-induced losses at recommended 8k / C

Acquisition misses (unchanged): Motivação parent; 2.2 Foco on the long territorial question.

Packing evictions (budget; complementary leaves that were acquired):

| Scenario | Missing after packing | Tag |
| --- | --- | --- |
| `req-multiple-questions` | telerreg 2.1.5 (~2370 chars) | budget eviction |
| `req-poor-scope` | solicitation 2.2.1 Escopo | budget eviction |

`req-telerreg-eval` (naive miss at 8k) is complete under unit packing. `req-enfoque-format` is complete at 8k units (not at 6k units).

Greedy first-fit is not strictly monotonic in every label when the budget grows (a larger supporting unit can occupy space that a later gold leaf used at a smaller budget). Example: at 12k characters, C reaches the acquisition complete-scenario ceiling (0.889) but drops `req-overly-broad-question` 2.2.1 (kept at 8k/10k), so any-evidence falls to 0.944. That is documented, not gold-tuned.

---

## 9. Leakage

Packing runtime (`rag/packing/pack.py` and friends) does not import the gold YAML, scenario IDs, or expected chunk IDs. Tests guard that separation. Ordinary unit tests do not download a tokenizer.

---

## 10. Generation readiness

**No. Do not implement `/v1/assist` from this packing audit alone.**

Unit packing at 8k is a real packing gain versus naive prefix and fits the declared Qwen envelope as a **mixed** assessment+Art. 3º blob. It is still not a complete request-assessment set while Art. 3º shares that budget:

- complete-scenario rate 0.778 vs acquisition ceiling 0.889;
- two complementary gold leaves still evicted at 8k (telerreg 2.1.5; solicitation 2.2.1 on `req-poor-scope`);
- two acquisition misses remain.

The follow-on split (Art. 3º as generation policy + budget-aware assessment selection) is in [`docs/rag-context-selection-quality-audit.md`](rag-context-selection-quality-audit.md). Historical requests still must not become retrieval evidence.

---

## 11. Unresolved

- Always-on Art. 3º still competes with complementary gold in **greedy C** even after Roman-numeral splits. Treated as generation-policy context in the follow-on selection audit.
- Parent 2.1 Motivação vs sibling 2.1.1 remains an acquisition/`chunk_v1` grain issue.
- Greedy first-fit can trade one complementary leaf for another as the budget grows.
- 18 synthetic scenarios only.
