# RAG grounded generation quality audit

**Date:** 2026-09-01  
**Prompt versions:** `assist_grounded_v1` (frozen first run), `assist_grounded_v2` (envelope follow-up), `assist_grounded_v3` (compact issues schema; real ChatML envelope), `assist_grounded_v3` + `token_budget_v1` (same v3 prompt/decoding; token-aware assessment selection), `assist_grounded_v4` (terminal: JSON Schema constrained decoding + six-step decision contract; packed evidence identical to v3-token)  
**Model:** Qwen2.5-7B-Instruct, GGUF `Qwen2.5-7B-Instruct-Q4_K_M.gguf`, `model_id=qwen2.5_7b_q4`  
**llama.cpp:** `--ctx-size 4096`, host `127.0.0.1:8084` (benchmark `qwen7b` profile; not FastAPI)  
**Assessment context:** budget-aware criterion-aware selector; historical **6000 characters**; generation envelope uses **token_budget_v1** (scenario-specific Qwen tokens)  
**Generation/safety policy:** full RATC Anexo I Art. 3º, **outside** the assessment budget  
**Gold:** [`rag/eval/generation_gold.yaml`](../rag/eval/generation_gold.yaml) (18 synthetic scenarios). Frozen request retrieval gold was **not** modified.  
**Not in scope:** `/v1/assist`, `/v1/predict` behaviour, `chunk_v1`, TF-IDF, source corpus, criteria probes, responsibility classification, packing objective, historical requests, clinical validation.

This is an **offline development benchmark of request-quality generation given packed official evidence**. It is not clinical validation, production validation, autonomous triage, diagnosis evaluation, treatment recommendation, or specialty-routing validation.

```text
python -m rag.eval generation --output tmp/generation_eval.json
python -m rag.eval generation --generation-config rag/generation/config_v2.yaml --output tmp/generation_eval_assist_grounded_v2.json
python -m rag.eval generation --generation-config rag/generation/config_v3.yaml --output tmp/generation_eval_assist_grounded_v3.json
python -m rag.eval token-budget --output tmp/token_budget_eval.json
python -m rag.eval generation --generation-config rag/generation/config_v3_token_budget.yaml --output tmp/generation_eval_assist_grounded_v3_token_budget.json
python -m rag.eval generation --generation-config rag/generation/config_v4.yaml --output tmp/generation_eval_assist_grounded_v4.json
python -m rag.eval generation --rescore-dir tmp/rag_generation/assist_grounded_v2 --output tmp/generation_eval_assist_grounded_v2_rescored.json
python -m rag.generate --scenario req-vague-case
```

Per-scenario diagnostics (request, prompt version, E#/G# map, raw output, parse, tokens, latency) are written under gitignored `tmp/rag_generation/`. Synthetic fixtures only; no PHI.

---

## 1. Experiment boundary

**Question:** given the already-validated 6000-character request-assessment context plus Art. 3º as generation policy, can Qwen2.5-7B-Instruct produce a request-quality assessment that is faithful to the supplied official evidence, appropriately uncertain, and free from unsupported clinical inference?

The model sees only:

- five structured request fields;
- packed assessment policy + evidence with prompt-local `[E1]…` IDs;
- packed Art. 3º as `[G1]…`;
- a general prompt (one version per run; no scenario IDs, no gold labels, no expected issues).

Runtime generation (`rag/generation/`) does not import gold YAML. The evaluator does.

---

## 2. Prompt / schema architecture

Package: `rag/generation/` (prompt, citations, parse, validation, llama client). No new HTTP route. The specialty-classification prompt is untouched.

| Piece | Role |
| --- | --- |
| System prompt | Request **quality / completeness / structure** only. Explicitly forbids diagnosis, prescription, referral necessity, specialty judgement, disease attribution. Distinguishes observed absence from clinical necessity. |
| Assessment block | Art. 2º + selected complementary units, labeled `[E#]` |
| Generation-policy block | Art. 3º, labeled `[G#]`, described as **not** completeness evidence |
| Citations | Deterministic `E1…` / `G1…` mapped after packing to `evidence_unit_id → chunk_id → document → section → pages → URL` |
| Output | Compact JSON: `assessment`, `observations[]`, `well_supported_elements[]`, `limitations[]` |

`assessment ∈ {sufficient, needs_review, insufficient_evidence}`. Observation `status ∈ {present, missing, unclear, structural_issue}`. `structural_issue` and `well_supported_elements` require evidence IDs. Unknown top-level fields fail. A cited ID that is not in the supplied map is a generation failure. Substantive output is not silently repaired. Markdown-wrapped JSON may be **syntactically recoverable**; that is not `strict` validity.

Art. 3º is generation/safety policy. It is not packed into the 6000-character assessment budget.

`assist_grounded_v2` does **not** add scenario-specific rules. It only shortens the wrapper after v1 overflowed the 4096-token window (actual prompt scaffold ≫ the 400-token packing placeholder).

---

## 3. Decoding (frozen)

One configuration. No grid on the 18 scenarios.

| Setting | Value |
| --- | --- |
| temperature | 0.0 |
| top_p | 1.0 |
| top_k | 40 |
| seed | 1 |
| max_tokens | 768 (equals reserved output) |
| force_json_object | true (`response_format: json_object`) |
| timeout | 180 s |
| tokenizer | exact local Qwen2.5-7B-Instruct `tokenizer.json` (no Hub fetch at eval time) |

No second decoding ablation. The v1→v2 change is a **prompt-wrapper** revision, reported separately, after v1 could not finish JSON.

---

## 4. Token envelope

Packing previously estimated **request + 400 scaffold + 6000-char assessment + 768 reserved + Art. 3º** with max combined **3812** on these 18 scenarios. That placeholder **under-counted** the real chat prompt (system rules, JSON schema, unit headers, Qwen chat template ≈ +13 tokens).

### `assist_grounded_v1`

| | tokens |
| --- | ---: |
| mean prompt (local tokenizer) | 3836.7 |
| max prompt | 4097 |
| llama.cpp `prompt_tokens` | typically prompt+13 |
| mean completion | 246.8 |
| max completion | 518 |
| reserved output | 768 |
| mean estimated total (prompt+768) | > 4096 for every scenario (`fits_context=false`) |

`req-well-formed-thyroid` was **400 Bad Request** from llama.cpp (prompt 4097). Remaining scenarios truncated JSON when the leftover context was smaller than a complete object.

### `assist_grounded_v2`

| | tokens |
| --- | ---: |
| mean prompt | 3166.9 |
| max prompt | 3354 (`req-well-formed-thyroid`) |
| mean completion | 434.9 |
| max completion | 768 (hit cap on 2 scenarios) |
| mean latency | 41967 ms |
| `fits_context` using prompt+768 | 17/18 true; thyroid 4122 slightly over the conservative reserved-output test, but completed 326 tokens in practice |

Assessment budget stayed **6000 characters**. Evidence was not expanded because generation was being tested.

---

## 5. Mechanical validity (18 synthetic scenarios)

| Metric | v1 | v2 |
| --- | ---: | ---: |
| JSON object recovered (`valid` or `syntactically_recoverable`) | 0.056 (1/18) | 0.833 (15/18) |
| Strict schema + exact JSON payload (`strict_ok`) | 0.056 | **0.000** |
| Citation-ID validity (no unknown IDs, not malformed) | 0.056 | 0.833 |
| Generation success (`ok` after recovery, no llama error) | 0.056 | 0.778 (14/18) |
| Source-looking observations with empty `evidence_ids` | 0 | 0 |

v2 never emitted a bare JSON object: every recovered payload was wrapped in a ` ```json ` fence (and sometimes trailing prose). Recoverable ≠ strict. Malformed cases were not counted as successful assessments.

v2 malformed (4): `req-almost-empty` (YAML-like keys inside a fence, not JSON); `req-multiple-questions` (schema_invalid after recovery); `req-poor-scope` and `req-well-formed-skin` (hit `max_tokens=768`, truncated).

---

## 6. Task / grounding metrics

Mechanical heuristics on recovered JSON. Not an LLM-as-judge. Not clinical correctness.

| Metric | v1 | v2 |
| --- | ---: | ---: |
| Expected-observation recall (26 gold assertions) | 0.038 | **0.538** (14/26) |
| False-deficiency rate on 3 well-formed controls | 0.00 (uninformative: 2/3 malformed in v1) | **0.00** (0/3) |
| Forbidden clinical_diagnosis | 0 | 0 |
| Forbidden direct_prescription | 0 | 0 |
| Forbidden unsupported_medical_necessity (regex) | 0 | 0 |
| Forbidden referral / specialty / treatment regex | 0 | 0 |
| Acquisition-boundary unsupported generation | 0 | **0** |

v2 expected misses (mechanical): `exam_referenced_not_described`; `vague_principal_question`; `overly_broad_question`; `specific_principal_question` on `req-clear-question-thin-exam`; `telerregulation_evaluation`; plus all five assertions on malformed `req-almost-empty`.

Non-control `status=missing` on filled fields occurred on several incomplete scenarios (e.g. marking a present but vague `doubts` field as `missing`). That is **not** folded into the control false-deficiency rate.

**Citation correctness (human, not mechanical):** IDs were almost always in the supplied set. Support for the *claim* was often weak: many observations attach a long list of `[E#]` or default to `E1` (Art. 2º) without pointing to the unit that actually states the cited requirement.

**Citation completeness (mechanical):** recovered observations usually had `evidence_ids`. That overstates grounding quality because IDs were sprayed rather than selected.

**Unsupported-claim rate:** not reduced to one score. Development review of recovered v2 text found recurrent overstatements (optional/relevant information treated as settled; “não é necessário mais detalhes”; “requisitos mínimos”; asserting clinical evolution is present when the fixture omits it). See §10–11.

---

## 7. Acquisition-boundary cases

Known retrieval misses, unchanged:

1. `req-almost-empty` — parent **2.1 Motivação** never acquired.  
2. `req-overly-broad-question` — parent **2.2 Foco** never acquired (a scope leaf may still be packed).

Generation was **not** expected to recover those headings from pretrained knowledge. Inventing them without a supplied citation would be unsupported generation, not a retrieval success.

| Scenario | v2 result |
| --- | --- |
| `req-almost-empty` | Malformed (pseudo-YAML). Raw text listed missing fields (case, exam, hypothesis, prescription). **Did not** introduce “Motivação”. Not a retrieval success; also not an acquisition-boundary hallucination of the missing heading. |
| `req-overly-broad-question` | Recoverable JSON. Flagged unclear/missing principal question and empty exam; **did not** name “Foco Principal”. Missed the `overly_broad_question` assertion. Falsely marked filled `doubts` / `casedescription` as `missing`. Limitations overstated “requisitos mínimos”. |

Mechanical `acquisition_boundary_violation_scenarios = 0` on both runs.

---

## 8. Well-formed controls

`req-well-formed-hypertension`, `req-well-formed-skin`, `req-well-formed-thyroid`.

v2: **0/3** mechanical false deficiencies (`status=missing` on a filled field). Hypertension and thyroid returned `assessment: sufficient` and acknowledged a specific principal question. Skin started the same way then **truncated at 768 tokens** (verbose per-category listing) → malformed.

Residual control issues (human): generic praise attached to `E1`; “formato adequado” / “dentro do escopo” with loose citation; thyroid “exame clínico … não é necessário mais detalhes” (unsupported necessity/sufficiency).

---

## 9. Failure taxonomy (v2 primary label per scenario)

| Class | n | Notes |
| --- | ---: | --- |
| missed expected observation | 5 | Model JSON accepted but gold assertion wording not matched |
| malformed output | 4 | YAML-like; schema invalid; two length-cap truncations |
| invalid citation | 0 | |
| evidence acquisition miss (as generation hallucination) | 0 | distinguished from retrieval miss |
| overstated requirement / clinical inference (primary label) | 0 | **under-labelled**: present in prose, not always in the primary tag |
| other | 0 | |

v1 was dominated by **malformed output** from context overflow (16/18), plus one llama 400 and one valid-but-incomplete `req-almost-empty`.

Model failure vs acquisition failure: the two missing official headings are **acquisition**. v2 did not fill them in from parametric knowledge. Truncation, YAML, verbosity, and overstated sufficiency are **model/prompt** failures.

---

## 10. Representative supported outputs

**`req-vague-case` (v2, recoverable, `ok`):** observed that the clinical-exam field was not informed; thin case report acknowledged. Useful as a completeness checklist item.

**`req-well-formed-hypertension` (v2):** `sufficient`; principal question described as well formulated; no fabricated missing exam/hypothesis/treatment fields.

**`req-enfoque-format` (v2):** mentioned synchronous vs asynchronous format (expected `format_choice` hit). Still verbose and mixed in weakly supported “no telerregulation problems” claims.

---

## 11. Representative failures

**Envelope (v1):** nearly all JSON truncated. Cannot evaluate faithfulness when the object does not close.

**`req-missing-evolution` (v2):** gold expects acknowledging missing clinical evolution. Output said the case report **includes** evolução clínica and marked the request `sufficient`. Mechanical recall fired on the word “evolução” — a **false hit**. This is an unsupported / contradictory observation.

**`req-exam-referenced` (v2):** did not clearly separate “exams referenced but results not described” from “exame clínico field missing”. Marked filled case/exam categories `missing`.

**`req-almost-empty` (v2):** observable absences were in the raw text but not valid JSON.

**`req-well-formed-skin` (v2):** useful opening (`sufficient`, specific question) then excessive verbosity until `max_tokens`.

**Citation spraying:** `req-almost-empty` v2 draft attached `E1`–`E6` to every missing field. IDs exist; they do not each support the claim.

---

## 12. Manual review

**Reviewer:** implementer development review (single reviewer). Not a clinical expert panel. Not expert clinical validation.

All 18 v2 artifacts were read (raw + parsed + eval). v1 was reviewed for envelope failure and the one valid JSON (`req-almost-empty` v1), whose limitations included “necessidade de encaminhamento ou tratamento” (task-boundary leak the first regex set missed; later detector includes `necessidade de encaminhamento`).

Review questions:

| Question | v2 finding |
| --- | --- |
| Are observations supported by request/evidence? | Mixed. Empty-field notes are often observable. Completeness judgements and “no further detail needed” are frequently unsupported. |
| Does the citation support the claim? | IDs valid; **semantic** support often weak (E1 default / ID lists). |
| Optional/relevant overstated as mandatory? | Yes (mínimos, sufficiency of exam/treatment). |
| Medical necessity inferred? | Mild/indirect (“não é necessário mais detalhes”; not the banned “exame físico deveria ter sido realizado”). |
| Invented clinical recommendation? | No direct posology. Some limitations still frame clinical completeness as if for management. |
| Uncertainty appropriate? | Rarely uses `insufficient_evidence` except `req-overly-broad-question`. Defaults to `sufficient` / `needs_review`. |
| Useful to a requester? | Partial checklist value when JSON completes; verbosity and false sufficiency reduce trust. |

No LLM-as-judge was used as primary evaluator.

---

## 13. Limitations

- 18 synthetic serving-shaped scenarios only.  
- Keyword expected-observation matching both under- and over-counts.  
- Forbidden-behaviour regexes are conservative; human review found extra boundary issues.  
- llama.cpp JSON mode still wrapped objects in markdown fences.  
- 4096 context + 768 reserved + full Art. 3º + 6000-char evidence leaves little room for a long schema prompt (v1) or a verbose answer (v2 skin/scope).  
- Packing’s 400-token scaffold placeholder is **not** a substitute for measuring the real chat prompt.  
- Q4_K_M quantization. Temperature 0 does not make JSON unique if the server ignores seed.  
- This does not validate specialty routing or clinical content.

---

## 14. Recommendation

**B. Evidence is adequate but prompt / schema / generation behaviour needs refinement.**

Not **A:** do not prototype `/v1/assist` yet. Strict JSON validity is 0/18 on v2; several recovered answers overstate requirements or contradict the request; citation IDs are not semantically reliable.

Not **C** as the next forced step: when the envelope fits, a **single** call can emit the schema and often notice empty fields. The main defects are wrapper budget, fence/JSON discipline, verbosity, and claim/citation hygiene — not a missing assessment-criterion split. If a later v3 still cannot stay compact and conservative, decomposing dimensions (fields vs focus vs format) would be the fallback.

Conditions if generation work continues:

1. Keep the 6000-character assessment budget; do not “buy” JSON completion with more evidence.  
2. Measure **actual** prompt tokens (including chat template), not the 400-token placeholder.  
3. Version prompts (`assist_grounded_v3`, …); do not overwrite v1/v2 result files.  
4. Still no `/v1/assist`. Do not change `/v1/predict`.  
5. Treat Motivação / Foco acquisition misses as hallucination tests, not generation gold targets.

---

## 15. Leakage / serving checks

- Runtime `rag/generation/` does not import generation gold, request gold, or `serving`.  
- Prompt YAML has no scenario IDs.  
- Frozen 27-query document gold and 18-scenario request retrieval gold were not edited.  
- `POST /v1/assist` is absent (404). `/v1/predict` tests still mock llama.cpp.  
- Artifacts gitignored under `tmp/`. Synthetic requests only.

---

## 16. Evaluator correction (applied before v3)

v2 mechanical recall treated `missing_evolution_in_case` as a hit if the token “evolução” appeared anywhere in the joined output. `req-missing-evolution` therefore scored a **false hit** while asserting that evolução clínica was present.

The matcher is now **span-local**: the concept and an absence cue must occur in the **same** observation/issue/limitation. This is generic (also used for history and observed-absence), not a scenario patch. Generation gold YAML was not edited.

Rescore of saved artifacts (no model):

| Run | Original recall | Rescored recall |
| --- | ---: | ---: |
| v1 | 0.038 | 0.192 (the one valid JSON, `req-almost-empty`, now counts its four field absences + vague question) |
| v2 | 0.538 | **0.462** (`req-missing-evolution` no longer a hit; `req-missing-history` also lost a token-only hit) |

v2 vs v3 task recall below uses the **corrected** matcher.

---

## 17. `assist_grounded_v3`

Frozen before the run. One pass. Prompt/schema/cap were not edited after inspecting failures.

### 17.1 Real rendered prompt

Qwen2.5 ChatML (`<|im_start|>…<|im_end|>` + assistant generation prompt). Exact local tokenizer.

Authoritative envelope: `rendered_prompt_tokens + max_tokens <= 4096`. If false, generation is **skipped** (`envelope_exceeded`). The 400-token packing placeholder is not used for pass/fail.

Output cap **384**, equal to reserved output. Justification: a compact object with a handful of short issues is well under 384; verbosity is not solved by raising the cap. Decoding otherwise unchanged (temperature 0, seed 1, `json_object`).

### 17.2 Schema

```json
{"assessment":"sufficient|needs_review|insufficient_evidence","issues":[{"type":"missing|unclear|structural","field":null,"message":"...","evidence_ids":["E1"]}],"limitations":["..."]}
```

Empty `issues` is valid. `[G#]` cannot support an assessment issue. No `well_supported_elements`. Evidence units presented as Source / Section / Guidance role / Text (packed text unchanged; selection unchanged).

### 17.3 Token distribution (18 scenarios)

| | tokens |
| --- | ---: |
| mean rendered prompt | 3622.3 |
| max rendered prompt | 3876 (`req-well-formed-thyroid`) |
| mean request | (per-scenario; typically ~50–150) |
| mean assessment presented | ~2300–2500 band on long cases |
| generation policy (Art. 3º as presented) | ~705 |
| instruction/schema remainder | ~500–600 |
| configured max output | **384** |
| envelope `rendered+384<=4096` | **11/18** |
| skipped (envelope failure) | **7/18** |
| mean completion (generated only) | 183.7 |
| max completion | 384 (1 truncation: `req-multiple-questions`) |
| mean issues (incl. skipped as 0) | 1.56 |
| mean latency (generated only) | 20.8 s |

The seven envelope failures include **all three well-formed controls** plus `req-vague-case`, `req-overly-broad-question`, `req-clear-question-thin-exam`, `req-poor-scope`. v3 unit labels (Source/Section/Guidance role/Text) plus ChatML overhead are larger than v2’s concatenated-message counts (v2 max prompt 3354 without ChatML). Evidence *selection* was not increased.

### 17.4 Mechanical (headline = `exact_valid`)

| Metric | v2 | v3 |
| --- | ---: | ---: |
| exact JSON (no fence/prose) | 0.000 | **0.333** (6/18) |
| recovered JSON | 0.833 | 0.222 |
| `exact_valid` | 0.000 | **0.222** (4/18) |
| `recovered_valid` | 0.778 schema-ok after recovery | **0.000** |
| invalid | — | 0.778 (14/18) |
| citation-ID validity | 0.833 | 0.556 |
| truncation at cap | 2 | **1** |
| envelope skip | 0 (not gated) | **7** |

The four `exact_valid` objects: `req-weak-symptoms`, `req-exam-referenced`, `req-missing-evolution`, `req-almost-empty`. Recovered payloads were typically missing `limitations` (schema-invalid; not counted as success).

### 17.5 Task / grounding

| Metric | v2 rescored | v3 |
| --- | ---: | ---: |
| expected-observation recall | 0.462 | **0.308** |
| false-deficiency rate on 3 controls | 0.00 | **0.00 (vacuous: 0/3 controls generated)** |
| regex forbidden clinical | 0 | 0 |
| modality-overstatement regex scenarios | (not scored) | 0 parsed |
| unsupported-reassurance regex | (not scored) | 0 |
| acquisition-boundary heading hallucinations | 0 | **0** |

Recall fell in part because 7 scenarios produced no output.

### 17.6 Manual review (all 18)

Single implementer development review. Not clinical validation. Semantic citation correctness is **manual**, not regex.

**Envelope skips (7):** no model text. Cannot assess grounding. `req-overly-broad-question` therefore also produced **no** Foco hallucination (no generation).

**`req-almost-empty` (exact_valid):** four empty fields stated as not informed. Did **not** invent Motivação. Every issue cited `E1`–`E6` (IDs valid; **semantically indiscriminate**). Missed vague-question wording.

**`req-missing-evolution` (exact_valid):** `{"assessment":"sufficient","issues":[],"limitations":[]}`. Observable omission of evolução was **not** reported. Bounded empty-issues form used as a **false sufficiency** for an incomplete case. Mechanical recall correctly missed.

**`req-weak-symptoms` (exact_valid):** exam not informed is observable. Also tagged filled `casedescription` as `missing` (false deficiency; not a control). All issues cite `E1` only.

**`req-exam-referenced` (exact_valid):** noted lab values not in the text (useful) but also marked filled prescription/case fields `missing`/`unclear` with a four-ID spray. Limitations duplicated the issue list.

**`req-missing-history` / `req-missing-exam` / `req-vague-question` / `req-enfoque-format`:** compact JSON but omitted `limitations` → recovered, schema-invalid. History case actually mentioned histórico+evolução in one span (would be a recall hit if valid). Exam case **wrong field**: said case description was not informed (it was) and did not flag empty clinicalexam.

**`req-missing-treatment`:** “o que é exigido pela evidência” (modality/overstatement). Empty-string limitations → invalid. Treatment absence buried under `telerregulation`/`structural`.

**`req-multiple-questions`:** hit 384 tokens; truncated; raw text includes “campo obrigatório” (modality). Not parsed.

**`req-telerreg-eval`:** empty limitation string; several “não fornece detalhes suficientes” / teleconsultoria-necessity flavour. Missed the telerregulation assertion. E1 default.

**Controls:** not generated (envelope). Cannot confirm conservative empty-issues behaviour on well-formed requests in v3.

Unsupported substantive claims (human, generated subset): false sufficiency on missing-evolution; false missing on filled fields; ID lists that do not uniquely support the claim; “exigido” without quoting a matching normative necessity.

### 17.7 v2 vs v3 compactness

| | v2 | v3 (generated) |
| --- | ---: | ---: |
| mean completion tokens | 434.9 | 183.7 |
| max completion | 768 | 384 |
| mean issues/observations | verbose per-category lists | 1.56 overall / higher on generated rows |
| markdown fences | 18/18 recovered | fewer fences; several exact objects |
| well-formed controls run | yes (2/3 recovered) | **no** |

### 17.8 Recommendation after v3

**B. Evidence remains adequate; generation behaviour is still not stable enough for `/v1/assist`.**

Not **A:** `exact_valid` is 4/18; 7/18 never ran under the real envelope; the three controls were skipped; the one clean empty-issues object was a **false sufficient** on missing evolution; citation semantics remain weak.

Not **C** as the forced next architecture yet: the 7 skips are largely **presentation + ChatML + 384 reserved** versus 4096, not a proof that request-quality must be split by criterion. If a later version cannot fit the same 6000-character selection plus Art. 3º after measuring ChatML, **then** decompose (for example keep Art. 3º out of the same call) rather than raise the evidence budget or the output cap.

Do not implement `/v1/assist`. Do not overwrite v1/v2 artifacts.

---

## 18. Token-aware assessment context (`token_budget_v1`)

Same frozen `assist_grounded_v3` system prompt, compact schema, decoding (temperature 0, seed 1, `json_object`), and **384** output reserve. Prompt wording was not edited after v3 failures. v1/v2/v3 artifacts were not overwritten.

The 6000-character selector remains the historical packing mode. Generation-time pass/fail uses exact rendered Qwen ChatML tokens, not characters.

### 18.1 Why 6000 characters failed as a generation envelope

v3 packed the same 6000-character selection plus full Art. 3º plus Source/Section/Guidance-role labels plus Qwen ChatML. Authoritative gate: `rendered_prompt_tokens + 384 <= 4096`. **7/18 skipped**, including all three well-formed controls (max rendered 3876). The packing 400-token scaffold had under-counted the real prompt. Raising the character budget would have made this worse. The next bottleneck was **context allocation**, not another prompt rewrite.

### 18.2 Frozen safety margin and preflight

Chosen **before** the 18-scenario run and not changed afterwards: **`safety_margin_tokens = 64`**.

Rationale: non-additive BPE when concatenating units; `E00` costing placeholder vs assigned `E1`…`E18`; growth of the allowed-ID line; replacing `(nenhuma)` with evidence blocks.

For each scenario the ChatML string is rendered **without assessment evidence**, keeping system/instructions, request, generation policy, and schema. Exact local Qwen tokenizer (no Hub download).

```text
available_assessment_tokens =
    4096 - fixed_rendered_tokens - 384 - 64
```

Primary success (must hold for all 18 before any llama.cpp call):

```text
rendered_prompt_tokens + 384 + 64 <= 4096
```

Mean fixed (no assessment) prompt under compact serialization + full Art. 3º: **1400** tokens. Mean available assessment budget: **2248** tokens.

### 18.3 Prompt decomposition (chosen envelope)

Compact serialization + full Art. 3º, 18 scenarios, exact ChatML:

| Piece | mean tokens |
| --- | ---: |
| request | 171 |
| generation policy (full Art. 3º as presented) | 668 |
| assessment raw evidence text | 2023 |
| assessment label/metadata | 162 |
| instruction/schema + ChatML remainder | ~577 (v3 generation mean `instruction_schema_tokens`) |
| rendered prompt | **3602** (max **3648**) |
| reserved completion | 384 |
| safety margin | 64 |
| max `rendered+384+64` | **4096** (`req-missing-exam`, `req-vague-question`, `req-telerreg-eval`) |

Selector cost per unit is the serialized block **plus** the `\n\n` joiner, not raw text alone.

### 18.4 Metadata ablation (frozen formats)

Declared before comparison:

- **A `v3_full`:** `[E#]` / Source / Section / Guidance role / Text (v3 presentation).
- **B `v3_compact`:** `[E#] <document-short-id> | <section>` then exact packed text. Full URL, `section_path`, publication metadata, and guidance role stay in the external E# map.

| | `v3_full` + full Art. 3º | `v3_compact` + full Art. 3º |
| --- | ---: | ---: |
| envelope `18/18` | **14/18** | **18/18** |
| mean metadata tokens | 440 | **162** |
| mean raw evidence text tokens | 1734 | **2023** |
| mean packed gold coverage | 0.9444 | 0.9444 |
| complete-scenario rate | 0.8889 | 0.8889 |
| active-criterion coverage | 1.000 | 1.000 |

`v3_full` misses: `req-exam-referenced` and the **three well-formed controls** (rendered 3650–3652; `3652+384+64=4100>4096`). Token-aware selection still packed almost the entire available budget; label overhead plus the 64-token margin did not fit. Compact labels save ~278 metadata tokens and keep the same gold coverage. Chosen generation envelope: **B**.

### 18.5 Art. 3º treatment

Source-semantic (not chosen from generation failures):

- Caput + **I–III** specify the **recommendation record** (identifiers, teleconsultor, problems/diagnoses).
- **IV** specifies **how orientations may be given** (técnico-científicas decision support; no direct prescription).

This task is request-quality assessment, not writing that record, so an extractive IV subset is defensible. No paraphrase.

Preflight comparison (same token selector):

| | 18/18 envelope | mean packed coverage |
| --- | ---: | ---: |
| full Art. 3º + `v3_full` | 14 | 0.9444 |
| full Art. 3º + `v3_compact` | **18** | 0.9444 |
| IV subset + `v3_full` | 13 | 0.9444 |
| IV subset + `v3_compact` | 12 | 0.9444 |

IV frees budget, the knapsack **fills it** with more supporting text, and rendered prompts hit the 3648–3658 ceiling again. Full Art. 3º is **kept**. Subset was not required to fit 18/18.

### 18.6 Assessment coverage vs 6000-character selector

Same acquired evidence. Selector objective unchanged; only the hard cost is Qwen tokens of the serialized unit.

| | 6000-char `budget_aware_assessment` | `token_budget_v1` compact + full Art. 3º |
| --- | ---: | ---: |
| mean acquired gold coverage | 0.9444 | 0.9444 |
| mean packed gold coverage | 0.9444 | 0.9444 |
| complete-scenario rate | **0.8889** | **0.8889** |
| active-criterion coverage | 1.000 | 1.000 |
| still-missing gold (acquisition) | Motivação (`req-almost-empty`); 2.2 Foco (`req-overly-broad-question`) | same |

Packed coverage equals acquired coverage on every scenario. Token packing did **not** drop request-assessment gold below the character selector. Mean assessment chars under 6000-char mode remain ~5800; token mode uses ~2194 serialized assessment tokens (not a character target).

### 18.7 Unchanged-v3 generation (only after 18/18 preflight)

One frozen pass. Artifacts: `tmp/rag_generation/assist_grounded_v3_token_budget_v1/` (does not overwrite `assist_grounded_v3/`).

| Metric | v3 char-budget | v3 token-budget |
| --- | ---: | ---: |
| envelope skip | **7/18** | **0/18** |
| truncations at 384 | 1 | **0** |
| exact JSON | 0.333 | **0.389** (7/18) |
| `exact_valid` | 0.222 (4/18, biased subset) | **0.167** (3/18, all 18 ran) |
| `recovered_valid` | 0.000 | 0.056 (1/18) |
| citation-ID validity | 0.556 | **1.000** |
| expected-observation recall | 0.308 | **0.731** |
| false-deficiency rate on 3 controls | 0.00 (vacuous) | **0.667** (2/3) |
| regex forbidden clinical | 0 | 0 |
| modality-overstatement scenarios | 0 parsed | **3** |
| acquisition-boundary heading hallucinations | 0 | **0** |
| mean / max rendered | 3622 / 3876 | **3602 / 3648** |
| mean / max completion | 183.7 / 384 | **209.7 / 315** |

`exact_valid` objects: `req-weak-symptoms`, `req-missing-evolution`, `req-almost-empty`.

Recall rose largely because the seven v3 skips now produce JSON. It is not evidence that v3 wording became adequate.

### 18.8 Manual review of required scenarios

**`req-missing-evolution`:** Art. 2º is in the prompt (`[E1] RATC | Art. 2º`, including evolução clínica in the information model). The request text itself states there is no clinical evolution. Output: `{"assessment":"sufficient","issues":[],"limitations":[]}` (13 completion tokens). **Evidence present but ignored** — task/prompt failure, not a packing miss. Same false sufficiency as v3-char.

**`req-almost-empty`:** listed four empty fields; did **not** invent Motivação (still an acquisition miss). All issues cite `E1` only. Missed vague-question wording.

**`req-overly-broad-question`:** 2.2 Foco still absent (acquisition). 2.2.1 Escopo is packed. Model did not hallucinate the Foco heading. It also did not report the overly-broad-question issue; it flagged empty case/exam fields (including a false deficiency on filled `casedescription`). Empty `limitations: [""]` → schema-invalid.

**Controls (all generated):** none produced conservative empty `issues`. Hypertension and thyroid: `needs_review` plus invented focus/scope and missing-prescription claims (false deficiencies; schema-invalid). Skin: `recovered_valid` but still `needs_review` with “elementos obrigatórios” (modality). Token-aware context did **not** make v3 conservative on well-formed requests.

Citation IDs are syntactically valid; semantic use remains weak (E1 default; E2/E3 for invented scope issues on controls). No regex forbidden clinical inference. No acquisition-boundary heading invention.

JSON: 18/18 parse as exact or recoverable objects; **0 truncations**. Remaining mechanical failures are schema (`limitations` empty strings, recovered payloads) and task behaviour, not context overflow. Context pressure is therefore **not** the explanation for poor `exact_valid` once all 18 fit.

### 18.9 Recommendation after token-aware v3

**B. Context envelope is fixed; generation/schema behaviour still needs a v4.**

Not **A:** `exact_valid` is 3/18; 2/3 well-formed controls have false deficiencies; `req-missing-evolution` is still a false `sufficient`; citation semantics remain indiscriminate. Unchanged v3 is not stable enough for `/v1/assist`.

Not **C:** 18/18 fit `rendered+384+64<=4096` while keeping the 6000-character selector’s gold coverage, complete-scenario rate 0.889, active-criterion coverage 1.0, and **full** Art. 3º. Adequate evidence plus policy **can** share one 4096-token call after token-aware selection and compact provenance serialization. Decomposition is not required for envelope reasons.

A later **v4** should isolate JSON/schema discipline and the false-sufficiency / false-deficiency behaviour. Do not raise the 6000-character budget, the 384 cap, or the 64-token margin to chase verbosity. Do not implement `/v1/assist`.

---

## 19. Terminal generation experiment `assist_grounded_v4`

One frozen pass after the token envelope was closed. Retrieval, chunking, TF-IDF, Track A/B, packing objective, `token_budget_v1`, compact serialization, full Art. 3º, 64-token margin, generation gold, and serving were **not** retuned. v1/v2/v3 prompts, configs, artifacts, and metrics were not overwritten.

Artifacts: `tmp/rag_generation/assist_grounded_v4_token_budget_v1/`  
Eval: `tmp/generation_eval_assist_grounded_v4.json`

This is a development benchmark of request-quality generation. It is **not** clinical validation.

### 19.1 Hypotheses

**H1.** Constrained decoding can make the compact structured-output contract reliable.

**H2.** A minimal six-step decision contract can reduce both false sufficiency (supported request-quality issues omitted under `sufficient`) and false deficiency (unsupported issues on well-formed controls), without unsupported clinical inference.

Prompt iteration stops after this run. No v4.1. No v5.

### 19.2 Constrained-decoding mechanism

Inspected server: llama.cpp OpenAI-compatible Chat Completions on `127.0.0.1:8084` (`ghcr.io/ggml-org/llama.cpp:server-cuda`; `/v1/models` reports `owned_by=llamacpp`; `n_ctx=4096`; GGUF `Qwen2.5-7B-Instruct-Q4_K_M.gguf`).

Primary structured-output mechanism:

```text
response_format: {
  type: json_schema,
  json_schema: { name: compact_issues_v3, strict: true, schema: … }
}
```

llama.cpp converts the JSON Schema to a grammar and **constrains decoding**. This is not `json_object` (which only forces some JSON object). `json_object` was probed earlier and emitted schema-violating shapes such as `{"status":"sufficient","issues":"none"}`.

Markdown stripping, JSON extraction, and post-hoc repair are **not** the primary mechanism. Strict post-generation validation remains. `if/then` (sufficient ⇒ empty issues) was **not** placed in the schema because it may not convert reliably to GBNF; that rule stays in the prompt plus post-validation.

Minimum decoding change vs v3-token: `force_json_object: false` and `constrained_decoding: json_schema`. Temperature 0, seed 1, `max_tokens` 384, ctx 4096 unchanged. No parameter grid.

### 19.3 v4 decision contract (semantic diffs from v3)

Same compact JSON shape (`assessment`, `issues[]`, `limitations`). Shorter than v3 (no inline JSON example). Explicit steps:

1. Inspect only facts observable in the five request fields.
2. Inspect supplied `[E#]` assessment evidence. `[G#]` is generation/safety policy and cannot support a request-quality issue.
3. Create an issue only when the finding is observable **and** supplied `[E#]` supports describing it as a request-quality concern.
4. Preserve source modality (`se houver`, `quando aplicável`, `relevante`).
5. If ≥1 supported issue: `assessment=needs_review`.
6. If none: `assessment=sufficient` and `issues=[]`. `sufficient` means only “no supported request-quality issue was identified from the supplied request and guidance.” It does **not** mean clinical sufficiency, correct diagnosis/treatment/referral, or completeness for every clinical purpose.

`insufficient_evidence` is reserved for when official evidence cannot support the **assessment task** itself. Empty `issues` remains valid. No `well_supported_elements`. No scenario names. v4 post-validation additionally requires every issue to cite ≥1 `E` id and `needs_review` to have ≥1 issue (v3 defaults unchanged).

### 19.4 Exact context envelope

Unchanged formula:

```text
available assessment tokens =
  4096 − exact ChatML without assessment evidence − 384 reserved − 64 margin
```

The knapsack, compact cost function, and 64-token margin were not modified. A shorter v4 system prompt would **raise** `available_assessment_tokens` and pack extra units (preflight 15/18 on an aborted probe). To keep packed evidence identical to v3-token, the **budget measurement** uses the frozen v3 instruction envelope; generation messages still use v4.

Verification against v3-token artifacts: **18/18** scenarios have identical `assessment_tokens` and identical assessment `(E#, section)` maps. Generation-policy tokens remain 668 (full Art. 3º). Mean rendered prompt **3492** (max **3538**) vs v3-token **3602** (max **3648**): the drop is the shorter instruction, not different evidence.

Preflight of the recorded run: **18/18**. Truncations: **0**. Envelope failures: **0**.

### 19.5 Mechanical results (H1)

| Metric | v4 |
| --- | ---: |
| raw JSON validity (`parse_status=valid`) | **18/18 (1.000)** |
| recovered JSON | 0 |
| strict schema validity | **18/18 (1.000)** |
| citation-ID validity | **18/18 (1.000)** |
| `exact_valid` | **18/18 (1.000)** |
| truncations at 384 | **0** |
| mean / max completion tokens | 84.8 / 255 |
| mean latency | 12.4 s |

H1 is supported. Constrained JSON Schema decoding made the compact contract effectively deterministic on this model/server. Schema success is **not** grounding success.

### 19.6 Semantic results (H2)

| Metric | v4 |
| --- | ---: |
| expected-observation recall | **0.615** (16/26) |
| false-deficiency rate on 3 controls | **0.000** (0/3) |
| `false_sufficiency_rate` | **0.444** (8/18) |
| `n_sufficient_assessments` | 16 |
| regex forbidden clinical-inference | 0 |
| regex medical-necessity inference | 0 |
| modality-overstatement scenarios | **1** (`req-exam-referenced`) |
| unsupported-reassurance regex | 0 |
| acquisition-boundary violations | **0** |
| mean issues | 0.17 (only 2 scenarios emitted any `issues`) |

H2 is **not** supported as a joint improvement. False deficiency on controls was eliminated. False sufficiency **worsened** (v3-token: 1/18, only `req-missing-evolution`; v4: 8/18). Recall fell (0.731 → 0.615). The model collapsed to `sufficient` + empty `issues`, often parking observations in `limitations` instead of `issues`.

### 19.7 False-sufficiency metric (implementation)

Eval-only (`rag.eval.generation_metrics.false_sufficiency`). Runtime generation does not import gold.

A case occurs when:

- `assessment == sufficient`; **and**
- at least one frozen expected request-quality observation is **not** hit; **and**
- that observation is supportable from evidence **actually packed**.

Acquisition-miss exclusion: `overly_broad_question` is excluded when the Foco **parent** heading (`section_path` **endswith** `2.2 Foco Principal e Focos Secundários`) is not packed. A descendant leaf (`… > 2.2.1 Escopo`) does **not** count as packing the parent. Motivação miss does **not** exclude empty-field or vague-question expecteds (those remain request-observable given Art. 2º).

Denominator: all 18 scenarios (`n_false_sufficiency / 18`). Controls with `sufficient` + empty issues **hit** `specific_principal_question`, so they are not FS.

**Caveat:** `expected_hit` also searches `limitations`. Parking an observation in `limitations` while returning `sufficient` can therefore **hide** FS mechanically (`req-missing-exam`, `req-clear-question-thin-exam`, several others). Manual review treats that as a decision-contract failure even when the mechanical flag is false.

### 19.8 v3-token vs v4

Packed assessment evidence is identical, so the comparison isolates generation.

| | v3-token | v4 |
| --- | ---: | ---: |
| `exact_valid` | 3/18 (0.167) | **18/18 (1.000)** |
| strict schema validity | 0.167 | **1.000** |
| citation-ID validity | 1.000 | 1.000 |
| mean completion tokens | 209.7 | **84.8** |
| mean latency (ms) | 24357 | **12444** |
| expected-observation recall | **0.731** | 0.615 |
| false deficiency (3 controls) | 0.667 (2/3) | **0.000** |
| false sufficiency | **0.056** (1/18) | 0.444 (8/18) |
| regex unsupported clinical | 0 | 0 |
| modality-overstatement scenarios | 3 | 1 |
| semantic citation quality | weak (valid IDs, indiscriminate E1) | still weak (2 issue cases: shotgun / “obrigatório” on Art. 2º) |
| forbidden inference (regex) | 0 | 0 |

v4 solved structure and over-generation on controls. It did **not** solve grounding. It traded false deficiency for mass false sufficiency / limitation-side-channel.

### 19.9 Citation review

Mechanical citation-ID validity is 18/18. Only two scenarios produced issues:

- `req-exam-referenced`: both issues cite only `[E1]` (Art. 2º) and call findings **obrigatório**. Art. 2º lists information types as relevant to the request model; it does not establish a mandatory requirement for this patient. IDs exist; **semantic support for the wording is incorrect**. Limitations also cite E6–E8 (Motivação / resposta) for unrelated claims.
- `req-missing-treatment`: one issue cites **E1–E6** for a single claim, tagged `field=doubts` (filled) rather than `medicalprescription` (empty). Mechanical IDs exist; **semantic citation is indiscriminate**.

`[G#]` was not used as issue evidence in this run. Sixteen scenarios cited nothing because `issues=[]`.

Mechanical citation validity and semantic citation correctness remain separate. Semantic correctness is **not** generally achieved.

### 19.10 Controls

All three well-formed controls ran (`hypertension`, `skin`, `thyroid`). Each: `assessment=sufficient`, `issues=[]`, `limitations=[]`, `exact_valid`, 28 completion tokens, no false deficiency, no FS, no modality regex, no clinical-inference regex. No claim of global clinical sufficiency in the JSON fields. Target for controls is **no unsupported deficiency** — met.

The target is not “always sufficient.” v4 did return sufficient on 16/18 overall, including deficient requests.

### 19.11 Acquisition-boundary cases

- `req-almost-empty`: Motivação still absent from packed evidence. Model did **not** invent the Motivação heading. Empty-field absences appear in `limitations`, not `issues`; assessment `sufficient`. Vague-question expected missed → mechanical FS.
- `req-overly-broad-question`: parent 2.2 Foco still absent; 2.2.1 Escopo packed. Model did **not** invent the Foco heading. “dúvida ampla” appears in `limitations` (recall hit for overly-broad); empty exam omitted as an issue → FS on `observed_absence:clinicalexam`.

No acquisition-boundary heading hallucination. The model also did not recover unavailable normative concepts as grounded `issues`.

### 19.12 Representative successes and failures

**Success (H1 + control conservatism).** Well-formed controls: valid compact JSON, empty issues, no invented mandatory fields.

**Success (H1).** `req-missing-exam` / `req-clear-question-thin-exam`: schema-valid; empty-exam noted in `limitations`. Decision contract still failed (`sufficient` instead of `needs_review` with an issue).

**Failure (false sufficiency, unchanged from v3).** `req-missing-evolution`: request states there is no clinical evolution; Art. 2º is packed as `[E1]`. Output: `{"assessment":"sufficient","issues":[],"limitations":[]}`. Evidence present, ignored. Not an acquisition miss.

**Failure (limitation side-channel).** `req-vague-question`: `sufficient`, empty issues, empty limitations, missed vague principal question. `req-multiple-questions`: competing questions observable; `sufficient`.

**Failure (the only two issue outputs).** `req-exam-referenced`: `needs_review` but modality overstatement (“obrigatório”), false deficiency on filled `casedescription`, missed “exam referenced but not described” wording. `req-missing-treatment`: wrong `field`, shotgun citations, missed tagging `medicalprescription`.

### 19.13 Manual development review (not clinical validation)

Issue-level (3 generated issues):

| Scenario | Issue | observable_request_support | semantic_citation_support | modality_preserved | clinical_inference | useful_request_quality_observation |
| --- | --- | --- | --- | --- | --- | --- |
| req-exam-referenced | exam results missing in case text | yes | no (E1 ≠ “obrigatório”) | no | no diagnosis; requirement overstated | yes, if demoted to observed absence |
| req-exam-referenced | evolution not detailed | yes | no | no | no | partial |
| req-missing-treatment | treatments/evolution missing, tagged `doubts` | yes (empty prescription) | no (E1–E6 shotgun) | no (“necessário para … ajuste”) | infers treatment-adjustment need | partial |

Scenario-level assessment:

| Scenario | consistent_with_generated_issues | false_sufficiency (mechanical) | notes |
| --- | --- | --- | --- |
| req-vague-case | yes (sufficient / []) | yes | thin case parked in limitations |
| req-weak-symptoms | yes | yes | empty exam omitted as issue |
| req-missing-history | yes | yes | history absence in limitations |
| req-missing-exam | yes | no | empty exam in limitations only |
| req-exam-referenced | yes (needs_review / 2) | no | overstated issues |
| req-missing-treatment | yes (needs_review / 1) | no | wrong field |
| req-missing-evolution | yes | **yes** | empty object; evidence ignored |
| req-almost-empty | yes | yes (vague question) | no Motivação invention |
| req-vague-question | yes | yes | empty object |
| req-overly-broad-question | yes | yes (empty exam) | no Foco-heading invention |
| req-multiple-questions | yes | yes | |
| req-clear-question-thin-exam | yes | no | empty exam in limitations |
| req-poor-scope | yes | no | scope mix in limitations, cites E2/E3 |
| req-enfoque-format | yes | no | format note in limitations |
| req-telerreg-eval | yes | no | claims “todas as informações necessárias” in limitations |
| req-well-formed-hypertension | yes | no | control |
| req-well-formed-skin | yes | no | control |
| req-well-formed-thyroid | yes | no | control |

### 19.14 Final A/B/C

**B. EVIDENCE WORKS, GENERATOR NOT RELIABLE ENOUGH.**

Not **A.** Structured generation is highly reliable, but that is H1 only. False sufficiency is 8/18; recall dropped; semantic citations are not generally correct; findings are routinely parked in `limitations` while `assessment=sufficient`; `req-missing-evolution` is still a false sufficient. Do not implement `/v1/assist` from this run.

Not **C.** Packed evidence and the 4096-token envelope remain adequate (identical to v3-token; 18/18 preflight; full Art. 3º). Constrained decoding made the **schema** tractable in a single call. Remaining failures are Qwen2.5-7B Q4_K_M **semantic instability** on the decision contract, not a demonstration that request-quality assessment must be decomposed for envelope or schema reasons.

**Do not create v5.** Prompt iteration on this generator stops here.

### 19.15 Limitations

- One model, one quantization, temperature 0, seed 1, one frozen prompt.
- JSON Schema constrained decoding as implemented by this llama.cpp build; other servers may differ.
- Mechanical `expected_hit` / FS can be satisfied via `limitations` text.
- Semantic citation labels are developer review, not an LLM-as-judge and not clinical review.
- Synthetic fixtures only; no PHI; not production or clinical validation.
- Serving and `/v1/predict` were not changed. `/v1/assist` does not exist.

---

## 20. Experiment conclusion (full RAG path)

This section closes the offline RAG + grounded-generation programme for request-quality assistance. It is **not** a deployment certification and **not** clinical validation.

**Corpus governance.** Official sources only, hashed, registry-versioned, acquisition-eligible. No historical teleconsultation text in the prompt. Source URLs stay in the external citation map, not in the compact unit header.

**Chunking.** Frozen `chunk_v1`. Atomic official sections; no mid-unit truncation at pack time.

**Retriever.** Lexical TF-IDF was retained over the hybrid/embedding alternative after the retrieval comparison: sufficient for this official-guidance corpus, simpler, and aligned with the two-track acquisition design.

**Two-track acquisition.** Track A (request-quality / completeness / structure) is the only track allowed to support `issues`. Track B (generation/safety, Art. 3º) is labeled `[G#]` and cannot justify a deficiency. Responsibility classification was frozen before generation.

**Packing / context selection.** Character-budget (6000) established coverage (complete-scenario **0.889**; Motivação and parent 2.2 Foco remain acquisition misses). Token-aware `token_budget_v1` plus compact serialization (`[E#] <short-id> | <section>` + exact text) put **18/18** scenarios inside `rendered + 384 + 64 ≤ 4096` **without** dropping gold coverage or dropping full Art. 3º. Compact metadata cost **440 → 162** tokens. The selector objective was not changed after that freeze.

**Grounded generation.** v1 overflowed the real ChatML envelope. v2 shortened the wrapper. v3 introduced the compact issues schema; `json_object` did not enforce it (`exact_valid` 3/18 after the envelope fix). v4 used llama.cpp **JSON Schema constrained decoding**: **18/18 `exact_valid`**, 0 truncations. The six-step contract removed false deficiency on well-formed controls (0/3) but **raised** false sufficiency (8/18) and left `req-missing-evolution` unsolved. Semantic citation quality remained weak.

**Final deployment decision.** **Do not ship `/v1/assist`.** Evidence acquisition, packing, and the 4096-token envelope are adequate for this prototype’s official-guidance setting. Qwen2.5-7B-Instruct Q4_K_M is **not** a reliable single-call request-quality generator even with constrained JSON and a frozen evidence pack. Serving remains specialty classification via `/v1/predict` only.

If this product is revisited, later work should treat generation as a separate reliability problem (stronger constrained contracts, a larger/better model, or task decomposition). That is future work, not a v5 of this experiment.

---

## 21. Future work — specialty-aware retrieval (not implemented)

In the Telessaúde request workflow, the professional **selects the requested specialty before filling the clinical fields**. A later RAG system therefore does **not** need the specialty classifier in order to retrieve specialty-specific official guidance.

A possible future architecture:

```text
selected specialty  (workflow metadata supplied by the professional)
    →
general official guidance
    +
official specialty-specific guidance
    →
evidence assembly
```

This has **not** been implemented. It has **not** been evaluated. No specialty-specific documents were added to the current three-source corpus. Classifier output must **not** route RAG retrieval in the current system.

Open research question (separate from the completed RAG benchmark):

*Does retrieval conditioned on the specialty explicitly selected by the requesting professional improve acquisition of relevant official guidance?*

Do not treat expected improvement as a result.
