# RAG context-selection quality audit

**Date:** 2026-09-01  
**Selection set:** `selection_v1` ([`rag/packing/selection.yaml`](../rag/packing/selection.yaml))  
**Responsibilities:** `responsibilities_v1` ([`rag/retrieval/criteria.yaml`](../rag/retrieval/criteria.yaml), registry_version 2; probes unchanged from `criteria_v1`)  
**Acquired evidence:** same two-track set as packing (Track A + Track B + universal Art. 2º). Retrieval was not retuned.  
**Gold:** frozen 18 synthetic scenarios / 23 primary labels (not modified). **No gold label is Anexo I Art. 3º.**  
**Not in scope:** generation, `/v1/assist`, `chunk_v1`, TF-IDF, criteria-probe wording, historical requests.

This is a **development benchmark of context grouping and budget-aware selection**, not clinical validation.

> **Later status:** Art. 2º vs Art. 3º responsibility split in this document remains in force. The combined 4096-token envelope for **generation** is enforced with **real rendered Qwen tokens** (`token_budget_v1`), not the 400-token scaffold placeholder used here as an estimate. Full Art. 3º was kept. Offline generation v4 is terminal; `/v1/assist` remains unimplemented.

```text
python -m rag.eval context-selection --token-report --output <utf8.json>
```

Declared assessment-character budgets (frozen): **6000, 8000, 10000, 12000**.

---

## 1. Why this experiment

Criterion-aware evidence-unit packing at 8000 characters still dropped two **acquired** complementary gold leaves (telerreg 2.1.5; solicitation 2.2.1) because RATC Anexo I Art. 3º competed for the same budget used to **assess the request**.

Those are different jobs:

| Group | Role |
| --- | --- |
| `assessment_policy` | RATC Anexo I **Art. 2º** — solicitation information model |
| `assessment_evidence` | Context-dependent request-construction evidence (clarity, case fields, focus, scope, format, telerregulation of the *request*) |
| `generation_policy` | How a **future assistant / teleconsultor record** must respond |

Retrieval chunks stay `chunk_v1`. Packing still derives evidence units. Generation-policy text is **preserved**, not deleted, and is **not** packed into the request-assessment budget.

---

## 2. Criteria responsibility table

Classified from source meaning. Probe text, applicability, and expected-section validation lists were not rewritten to chase the 18 scenarios.

| Criterion | Responsibility | Why |
| --- | --- | --- |
| `request_information_model` | request_assessment | Art. 2º fields of the **solicitation** record; complementary Motivação explains why a well-formed request is needed |
| `principal_question_clarity` | request_assessment | Art. 2º item I (dúvida principal direta, clara e específica) plus solicitation 2.2 on poorly focused questions |
| `clinical_case_information` | request_assessment | Art. 2º item II (relato do caso) |
| `focus_primary_secondary` | request_assessment | How to **construct** the request’s foci (solicitation 2.2; telerreg 2.1.5) |
| `request_scope` | request_assessment | Whether the **request** stays in telessaúde/APS scope |
| `request_format` | request_assessment | Synchronous vs asynchronous as a **request-construction** choice |
| `telerregulation_evaluation` | request_assessment | First-step **evaluation of the solicitation**, not the teleconsultor’s clinical answer |
| `teleconsultor_response_boundaries` | generation_policy | Anexo I **Art. 3º** is the **recommendation record** (identifiers, teleconsultor, diagnoses evaluated, orientations without direct prescription) |

No criterion is `both`. Telerregulation evaluates the incoming request; it does not govern the assistant’s later wording. Response boundaries do not tell you whether the request is complete.

---

## 3. Art. 2º vs Art. 3º

**Art. 2º stays assessment policy.** It is the current solicitation information model (~837 characters). Universally relevant to completeness. Kept inside the assessment budget.

**Art. 3º is generation/safety policy**, from document meaning, not because it is long:

- The article’s object is *“registro das recomendações do teleconsultor”*, not the solicitation.
- Items I–III are response-record metadata (person/request identifiers, teleconsultor identification, problems/diagnoses evaluated).
- Item IV is the safety boundary: support the requesting professional’s decision; no direct prescription to the patient.

Only **Anexo I** Art. 3º is listed. The portaria-body Art. 3º (annex in force, 138 characters) is a different article and is not generation policy for this task.

The frozen request gold **does not** include Art. 3º as primary or supporting. The benchmark was already a request-assessment set; mixing Art. 3º into the assessment budget was an architecture error, not a gold requirement. Gold labels were **not** retagged.

Art. 3º is still retrieved (Track B `teleconsultor_response_boundaries` remains always-on). Packing routes it to `generation_policy`.

---

## 4. Budget-aware objective (frozen before comparison)

Declared in `selection.yaml`. Utility uses only runtime signals (active assessment criteria, origin, rank, score, role, hierarchy, cost, redundancy). No gold coverage term.

1. Partition by **source identity** (Art. 2º / Anexo I Art. 3º / else).
2. Always include assessment policy. Never truncate a unit.
3. **Covering phase:** exact enumeration of covering units (cap 18, else documented greedy fallback). Maximize lexicographically: criterion coverage of criteria **not** already represented by Art. 2º, complementary section count, retrieval strength, fewer deprioritized parents, then lower cost as a last tie-break, then unit ids.
4. Prefer one unit that hits several still-uncovered criteria over several near-copies of one criterion.
5. **Remainder:** 0/1 knapsack on leftover characters (new section, complementary role, rank, extra active criteria, parent penalty).
6. Normative precedence is a **conflict** rule only. Complementary focus/scope/format/telerregulation is not globally demoted.
7. Independent re-optimization per budget. **Subset monotonicity is not claimed.** Nested-budget replacements are reported.

---

## 5. Token accounting

Exact Qwen2.5-7B-Instruct `tokenizer.json` via `tokenizers` (offline; `requirements-rag-packing-eval.txt`). Placeholders unchanged: scaffold **400**, reserved output **768**, `--ctx-size` **4096**.

Reported separately: request, assessment policy, assessment evidence, generation policy, estimated assessment total, estimated combined total (assessment total + generation-policy tokens). Combined totals are **not** hidden by moving Art. 3º out of the assessment metric.

---

## 6. Acquisition reference (unchanged)

| | Full-set | Complete | Any |
| --- | ---: | ---: | ---: |
| Before packing | **0.913** | **0.889** | **1.000** |

Acquisition misses (not packing, not selection):

- `req-almost-empty` → solicitation **2.1 Motivação**
- `req-overly-broad-question` → solicitation **2.2 Foco**

---

## 7. Greedy C vs budget-aware (same acquired set)

### A. Existing strategy C (`criterion_evidence_unit`, Art. 3º inside the assessment budget)

| Budget | Full-set | Complete | Any | Mean chars | Mean evid. tokens | Est. total | Fits 4096 | Packing gold losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6000 | 0.739 | 0.722 | 0.889 | 5880 | 1677 | 2996 | 18/18 | 4 |
| **8000** | **0.826** | **0.778** | **1.000** | **7908** | **2265** | **3584** | **18/18** | **2** |
| 10000 | 0.870 | 0.833 | 1.000 | 9856 | 2804 | 4123 | 8/18 | 1 |
| 12000 | 0.870 | 0.889 | 0.944 | 11860 | 3350 | 4669 | 0/18 | 1 |

C@8000 still incomplete on the two acquisition misses **plus** `req-multiple-questions` (2.1.5) and `req-poor-scope` (2.2.1). Mean active-criterion coverage 1.000 at 8k (runtime metric; not gold).

### B. Responsibility-separated + budget-aware assessment

Generation policy is **2399 characters / 656 Qwen tokens** on every scenario (whole Anexo I Art. 3º chunk). Assessment-policy Art. 2º is **837 characters** on every scenario.

| Budget | Full-set | Complete | Any | Mean assess. chars | Mean assess. tokens | Est. assess. total | Combined total | Fits 4096 assess. | Fits 4096 combined | Packing gold losses |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **6000** | **0.913** | **0.889** | **1.000** | **5864** | **1682** | **3001** | **3657** | **18/18** | **18/18** | **0** |
| 8000 | 0.913 | 0.889 | 1.000 | 7901 | 2254 | 3573 | 4229 | 18/18 | 1/18 | 0 |
| 10000 | 0.913 | 0.889 | 1.000 | 9862 | 2803 | 4122 | 4778 | 6/18 | 0/18 | 0 |
| 12000 | 0.913 | 0.889 | 1.000 | 11855 | 3359 | 4678 | 5334 | 0/18 | 0/18 | 0 |

Incomplete IDs at every aware budget: **only** `req-almost-empty`, `req-overly-broad-question`.

Mean active-criterion coverage: **1.000** at all four budgets.

Complementary section preservation at 8000: C **0.491** → aware **0.560**. Normative preservation falls (0.622 → 0.356) because Art. 3º and extra RATC siblings are no longer counted inside the assessment packed set. That is the intended split, not lost Art. 2º (Art. 2º is reserved).

### C@8000 vs aware@8000

| | C greedy units | Aware assessment |
| --- | ---: | ---: |
| Full-set gold coverage | 0.826 | **0.913** (acquisition ceiling) |
| Complete-scenario rate | 0.778 | **0.889** (acquisition ceiling) |
| Packing-induced gold losses | 2 | **0** |
| Mean estimated assessment total | 3584 | 3573 |
| All 18 fit 4096 (assessment) | yes | yes |
| All 18 fit 4096 if Art. 3º is concatenated | n/a (already mixed in) | **no** (1/18) |

---

## 8. Generation-policy cost

| | Value |
| --- | --- |
| Whole Anexo I Art. 3º | **2399** characters, **656** Qwen tokens |
| Present in | 18/18 acquired sets (always-on Track B) |
| Packed into assessment budget? | No |
| Entire article necessary now? | Not decided. I–III are response-record fields; IV is the safety clause (~624 characters as an extractive Roman unit, plus a copied heading if split). A later generator may keep IV (and maybe the Art. 3º heading) without paraphrasing. **Not optimized here.** |

Adding the full 656-token Art. 3º to **8000-character assessment** exceeds 4096 for 17/18 scenarios (mean combined **4229**, max **4388**).

Adding it to **6000-character assessment** still fits all 18 (mean combined **3657**, max **3812**). Gold coverage at 6000 aware is already the acquisition ceiling.

---

## 9. Nested-budget diagnostics

Independent re-optimization is **not** subset-monotonic:

| Step | Scenarios that stayed a subset | Replacements |
| --- | ---: | ---: |
| 6000 → 8000 | 5/18 | 13 |
| 8000 → 10000 | 4/18 | 14 |
| 10000 → 12000 | 14/18 | 4 |

Replacements are supporting RATC siblings / extra complementary sections, **not** gold-label swaps. Example: 6k→8k may drop ementa/Art. 1º to add introdução. One case (`req-almost-empty`) replaces one extractive **unit** of 2.2 with another unit of the same section. Gold coverage stays at the acquisition ceiling at every declared budget, so these replacements are not packing failures on this benchmark.

---

## 10. Lost-evidence attribution

Aware selector, all four budgets:

| Tag | Count |
| --- | ---: |
| acquisition miss | 2 (same two labels) |
| assessment-budget eviction | 0 |
| responsibility reclassification | 0 (no gold Art. 3º) |
| redundancy suppression | 0 |
| criterion-selection failure | 0 |

Greedy C@8000 still has two **budget evictions** of acquired complementary gold. Those recover automatically once Art. 3º leaves the assessment budget; they were not patched as special cases.

---

## 11. Leakage review

Runtime selector (`rag/packing/select.py`, `responsibilities.py`, `selection.yaml`) does not import gold, scenario IDs, or expected chunk IDs. Criterion responsibilities and generation-policy identity use the same document_id + section_path style as universal Art. 2º. Tests guard that the four known benchmark misses are not named in runtime config. Ordinary tests do not download a tokenizer.

The architecture remains defined if the 18 fixtures are deleted: Art. 2º assesses requests; Art. 3º governs answers; complementary manuals still supply focus/scope/format/telerregulation.

---

## 12. Generation readiness — recommendation

**A. The request-assessment evidence layer is stable enough to begin a limited grounded-generation experiment**, with conditions. Not B (packing is no longer dropping acquired gold). Not C (a single assessment context already represents every active request-assessment criterion; splitting generation by assessment dimension is unnecessary for coverage).

Conditions:

1. Do **not** implement `/v1/assist` yet as a product API.
2. Do **not** concatenate 8000-character assessment evidence **plus** full Art. 3º into one 4096-token prompt. That combined envelope fails on this set.
3. Preferred first experimental envelope, still without gold-tuning: **6000-character budget-aware assessment** (already at the acquisition gold ceiling; mean assess. total ~3001) **plus** whole Anexo I Art. 3º as a separate generation-policy block (656 tokens). Combined max **3812** on these 18 scenarios.
4. 8000-character assessment remains valid if generation policy is a **second** stage or the llama.cpp context grows.
5. Two acquisition misses remain. Generation cannot cite Motivação / 2.2 Foco when retrieval never returned them.
6. Historical requests stay inputs only, never retrieval evidence.
7. This is not clinical validation. Measure generation quality on synthetic cases first.

> **Superseded for generation-time envelope accounting.** Conditions 2–3 used character budgets plus a 400-token scaffold **estimate**. The generation experiment replaced that with exact ChatML token accounting (safety margin 64, reserved output 384, ctx 4096; 18/18 preflight; compact serialization; full Art. 3º). Character packing results above remain valid as a packing study. Terminal generation recommendation is **B** ([`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md)). Do not implement `/v1/assist`.

Unresolved: greedy nested-budget replacements of supporting sections; parent 2.1 vs 2.1.1 acquisition grain; whether later prompts need only Art. 3º item IV; 18 synthetic scenarios only.
