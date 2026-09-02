# RAG parsing quality audit (imported official PDFs)

**Date:** 2026-09-01  
**Scope:** local acquisition of the three approved registry sources + `pypdf` extraction quality.  
**Not in scope (this document):** embeddings, retrieval metrics, generation, `/v1/assist`, OCR.
Chunking of these extracts is reported separately in
[`docs/rag-chunking-quality-audit.md`](rag-chunking-quality-audit.md).

These are **public official documents**. No teleconsultation PHI was imported.

## 1. Corpus imported

Allowlisted ids only (`approved: true`, `status: active`). Import via
`python -m rag.acquire --document-id <id> --file <local.pdf>` (no HTTP).

Registry `sha256` / `local_path` were **not** written back to Git.
Runtime state is the gitignored sidecar `rag/raw/<document_id>/manifest.json`.

| `document_id` | `guidance_role` | Artifact (repo-relative) | SHA-256 | Bytes | Pages |
| --- | --- | --- | --- | --- | --- |
| `gm-ms-portaria-10341-2026-ratc` | normative | `rag/raw/gm-ms-portaria-10341-2026-ratc/source.pdf` | `786864a77d8cc6548587d0de41f4916a1410433802e56026354c7d3e6235c8b4` | 188 708 | **2** |
| `ms-ufrgs-manual-telessaude-solicitacao-2013` | complementary | `rag/raw/ms-ufrgs-manual-telessaude-solicitacao-2013/source.pdf` | `77f36dd711c81ecb0ca7861ac5dbb7be2d33b240f25b4b9c103572560bb31a44` | 2 515 640 | **37** |
| `ms-ufrgs-manual-telessaude-telerregulacao-2013` | complementary | `rag/raw/ms-ufrgs-manual-telessaude-telerregulacao-2013/source.pdf` | `8443ee4839455cd4a5c3f61cf55c2b3106c862109bc4fa74ab84d563efd0871b` | 2 511 761 | **44** |

Original filenames recorded in manifests (not Git paths):
`PORT_MS_GM_10341_2026.pdf`,
`687549-manual_telessaude_protocolo_solicitacao_teleconsultorias.pdf`,
`000996575.pdf`.

Catalog page counts (36 / 42) differ from PDF page counts because of covers and
image-only divider pages. Destinations are deterministic (`source.pdf` per id).
PDFs and manifests remain gitignored.

## 2. `guidance_role` vs retrieval (policy)

`guidance_role` is an **authority / conflict** policy, **not** a semantic
relevance filter.

Implemented in the offline retriever: complementary chunks are not pre-filtered.
Conflict ranking / generation is still not built.

- Retrieve **semantically relevant** passages from **both** normative and
  complementary sources.
- When passages **conflict**, prefer **normative / current** guidance (RATC 2026).
- Complementary 2013 manuals may still supply useful structuring detail when
  they do **not** conflict.
- **Do not** drop a highly relevant complementary passage only because a
  normative document exists.

`retrieval_precedence_key()` is for ranking / grounding on conflict, not for
excluding complementary documents from the candidate set.

## 3. RATC 2026 (`gm-ms-portaria-10341-2026-ratc`)

Engine: `pypdf` 6.16.2. Empty pages: 0. Warnings: none. Accents present
(e.g. ç/ã/é counts non-zero; no U+FFFD replacement characters).

### What was found

The local artifact is a **Diário Oficial da União (Seção 1, nº 50, 16 Mar 2026)**
clip, not a standalone Portaria PDF. Page 1 also contains Portarias **10.339**
and **10.340**. Portaria **10.341** starts on the same page. Page 2 continues
RATC Anexo I, then **Anexo II (RELC)**, then unrelated Portaria **10.342**.

Target RATC wording **is extracted and readable**:

| Expected concept | Observed wording | Page |
| --- | --- | --- |
| Title / identification | `PORTARIA GM/MS Nº 10.341, DE 12 DE MARÇO DE 2026` | 1 |
| RATC annex | `ANEXO I` / `MODELO DE INFORMAÇÃO … RATC` | 1 |
| Principal question | `dúvida principal, descrita de forma direta, clara e específica` (not the phrase “pergunta principal”) | 1 |
| Clinical case | `relato do caso clínico` | 1 |
| Signs and symptoms | `sinais e sintomas` | 1 |
| Clinical history | `histórico clínico` (not “história clínica”) | 1 |
| Examination results | `resultados de exames, se houver` | 1 |
| Treatments in progress | `tratamentos em curso` | 1 |
| Clinical evolution | `evolução clínica` | 1 |
| Non-prescriptive support | teleconsultor guidance `sem caráter de prescrição direta ao paciente` | 2 |

### Defects

| Issue | Severity |
| --- | --- |
| Same PDF mixes **unrelated DOU portarias** (10.339, 10.340, 10.342) and RELC annex | **moderate** for retrieval (pollution), not for readability of 10.341 |
| Repeated ICP-Brasil / ISSN / page-number headers | minor |
| Mid-line wraps (`Por` + newline + `taria`, `específicaà` missing space) | minor |
| DOU tables flattened with `.` placeholders | minor (RATC body is not table-dependent) |
| Two-column DOU: occasional hard wraps inside words | minor |

Reading order of the **10.341 articles** is correct. Headings (`Art. 1º`,
`ANEXO I`, lettered items a–f) remain recognizable.

**pypdf sufficient?** Yes, for this artifact, **if chunking/ingestion restricts
the span** from `PORTARIA GM/MS Nº 10.341` through the end of **Anexo I**
(and optionally Anexo II as a separate document type), excluding 10.339/10.340/10.342.
That is a **document-span rule**, not a reason to replace `pypdf` or add OCR.

**Severity overall:** moderate (corpus packaging / DOU mix), not blocking extraction.

## 4. Solicitation protocol 2013

37 pages; **5 empty** (3, 7, 9, 11, 17) — image-only dividers, no OCR needed
for the textual chapters. ISBN `978-85-334-2010-6` extracted. Accents OK.

Required sections are present as numbered headings:

| Heading | Example page |
| --- | --- |
| Cover / catalog metadata | 1, 5 |
| `MONTAGEM DA SOLICITAÇÃO` / Figura 2 | 18 |
| `2.1 Motivação` | 18 |
| `2.2 Foco Principal e Focos Secundários` | 20 |
| `2.2.1 Escopo` | 22 |
| `2.3 Enfoque` | 23 |
| `2.4 Formato` | 24 |

### Defects

| Issue | Severity |
| --- | --- |
| Empty graphic pages | none for text pipeline (skip empties) |
| End-of-line hyphenation (`ges-\ntores`, `Nacio-\nnal`) | minor; safe to join `-\n` later |
| Running headers (`Protocolo de Solicitação a Teleconsultorias`, page numbers) | minor |
| Figure labels flattened (`Montagem da Solicitação Motivação` on one stream) | minor |
| Pedagogical examples in body (not PHI) | n/a |

Body prose is in sensible order. Numbered headings are **good anchors** for
structure-aware chunking.

**pypdf sufficient?** Yes. **Severity:** minor.

## 5. Telerregulation protocol 2013

44 pages; **5 empty** (3, 7, 9, 11, 17), same divider pattern. ISBN
`978-85-334-2012-0` extracted. Accents OK.

| Heading | Example page |
| --- | --- |
| Cover / catalog metadata | 1, 5 |
| `2.1 Avaliação da Solicitação` | 22 |
| `2.1.1 Escopo` | 22 |
| `2.1.3 Formato` | 24 |
| requester / focus (`profissional solicitante`, enfoque) | 21–22, 25 |
| `Foco Principal e Focos Secundários` | 10 (sumário), later body |
| classification / telerregulation flow | 10, 21 (figure), 28+ |

### Defects

| Issue | Severity |
| --- | --- |
| Empty graphic pages | none (skip) |
| Line-break hyphenation | minor |
| Running headers / page numbers | minor |
| Figure text: `fi` ligatures as `Pro/f_issional`, `Classi/f_icação` | **moderate** on **figures only**; body headings are clean |
| Conceptual diagram flattened into a word salad | moderate for that figure; numbered sections remain usable |

**pypdf sufficient?** Yes for body text and numbered sections. Do not rely on
Figure 2 as a chunk source without extra layout work.

**Severity overall:** minor to moderate (figures), not blocking.

## 6. Cross-cutting quality checklist

| Check | RATC DOU | Solicitation 2013 | Telerregulation 2013 |
| --- | --- | --- | --- |
| Reading order of target body | OK (after 10.341 starts) | OK | OK |
| Page boundaries | preserved (2 pages) | preserved | preserved |
| Headings recognizable | `Art.` / `ANEXO I` | `2.1` … `2.4` | `2.1` … |
| Portuguese accents | OK | OK | OK |
| Hyphenation at wraps | some | frequent, regular | frequent, regular |
| Ligature corruption | rare (`específicaà`) | rare | figures only |
| Repeated headers/footers | DOU chrome | yes | yes |
| Column errors | mild DOU wraps | no serious mix-up | no serious mix-up |
| Table flattening | DOU annex tables of *other* portarias | n/a | n/a |
| Page-number pollution | 123/124 in header | yes | yes |
| Enough for structure-aware chunking? | **yes, with span filter** | **yes** | **yes** (skip figures) |

## 7. Parser change before chunking?

**Keep `pypdf`.** Do not add OCR. Do not switch to a layout-ML stack for v1.

Optional **trivial, deterministic** normalizations at chunking time (not done
in this phase):

1. Skip pages whose extracted text is empty/whitespace.
2. Join end-of-line hyphenation: `-\n` → empty string when both sides are letters.
3. Strip known running headers / DOU ICP-Brasil blocks when they prefix a page.

**Document-specific (RATC):** detect start token `PORTARIA GM/MS Nº 10.341`
and end before `PORTARIA GM/MS Nº 10.342`. Treat Anexo I (RATC) and Anexo II
(RELC) as separate logical units if RELC is in-scope at all.

None of these require a new PDF library.

## 8. Recommendation for the chunking phase

Proceed to **structure-aware / section-aware chunking** on these extracts:

- 2013 manuals: split on numbered headings (`2.1`, `2.2.1`, …); copy heading
  path + `document_id` + `guidance_role` onto every chunk; skip empty pages.
- RATC: chunk **only** the 10.341 + Anexo I (and Anexo II iff explicitly wanted);
  attach `guidance_role=normative`.
- Retrieval: dense/lexical search over **all** roles; apply `guidance_role` only
  when **grounding conflicting claims**.
- Retrieval gold evaluation: [`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md).
  Still no `/v1/assist` (architecture Phase 4 before Phase 5).

**pypdf remains appropriate for this three-document corpus.**
