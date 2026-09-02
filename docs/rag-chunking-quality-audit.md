# RAG chunking quality audit (three official PDFs)

**Date:** 2026-09-01  
**Config:** `chunk_v1` (`rag.chunk.config.ChunkingConfig`)  
**Scope:** deterministic structure-aware chunks from already acquired PDFs.  
**Not in scope (this document):** embeddings, retrieval metrics, generation, `/v1/assist`, OCR.

These are **public official documents**. No teleconsultation PHI was chunked. Character
limits below are **starting defaults**, not tuned retrieval optima.

Command (local artifacts only, no HTTP):

```text
python -m rag.chunk --all
```

## Pipeline (implemented)

```text
pypdf page text
  → skip empty pages
  → conservative normalize (line endings, whitespace, safe `-\n` joins)
  → strip known running headers/footers
  → skip figure-only pages (2013 manuals)
  → document-specific span filter (RATC DOU clip only)
  → structural segmentation (RATC articles / numbered manual headings)
  → size-bounded chunk assembly
  → gitignored JSONL under rag/parsed/<document_id>/
```

`guidance_role` is copied onto every chunk for later **conflict/authority** ranking.
It is **not** used as a retrieval pre-filter.

## Chunk configuration (`chunk_v1`)

| Knob | Value | Role |
| --- | --- | --- |
| `target_min_chars` | 1200 | Aspiration; short legal articles are kept whole |
| `target_max_chars` | 2000 | Secondary split trigger for long non-atomic sections |
| `hard_max_chars` | 3000 | Cap except documented atomic legal/list units |
| `overlap_chars` | 120 | Only when a long section is split |
| `min_page_chars` | 20 | Empty/graphic-adjacent skip |

No tokenizer is used. Limits are character-based so this phase has no embedding-model
dependency.

## Persistence

Gitignored (not committed):

| File | Contents |
| --- | --- |
| `rag/parsed/<id>/chunks.jsonl` | One UTF-8 JSON object per chunk, keys sorted |
| `rag/parsed/<id>/chunk_summary.json` | Counts, length stats, skipped pages, warnings |

Each JSONL row includes: `chunk_id`, `document_id`, `guidance_role`, `title`,
`authority`, `jurisdiction`, `source_url`, `publication_date`, `page_start`,
`page_end`, `section`, `section_path`, `text`, `char_count`, `split_index`,
`split_count`, `exceeds_max_atomic`, `config_id`.

`chunk_id` is `{document_id}:{split_index:02d}:{sha256[:20]}` over
`config_id`, `document_id`, `section_path`, `split_index`, and `text`. No random UUIDs.

When a long section is split, later chunks keep `section` / `section_path` as heading
context rather than prepending large duplicated body text. Split chunks **inherit the
parent section’s page span** (not a per-piece character map). That is conservative,
not invented.

## 1. RATC — `gm-ms-portaria-10341-2026-ratc`

| Metric | Value |
| --- | --- |
| Source pages | 2 |
| Meaningful parsed pages after filters | 2 |
| Empty/graphic pages skipped | none |
| Document-specific filtering | DOU span: start at `PORTARIA GM/MS Nº 10.341`; stop before `ANEXO II` / `PORTARIA GM/MS Nº 10.342` |
| Structural sections | 11 |
| Chunks | 11 |
| Char length min / median / max | 94 / 459 / 2399 |
| Sections split into multiple chunks | none |
| Atomic oversize exceptions | none |

**Span filter result:** chunks contain Portaria **10.341**, **ANEXO I**, and **RATC**.
They do **not** contain Portarias **10.339**, **10.340**, or **10.342**, nor Anexo II
RELC body. The token `RELC` still appears inside 10.341’s own ementa (institution of
RATC **and** RELC). That is retained on purpose.

**Structure:** Portaria heading / ementa; Arts. 1º–4º of the Portaria; `ANEXO I`;
RATC Arts. 1º–5º. Lettered lists stay in the article that governs them.

**Representative (abbreviated):** Anexo I Art. 2º is one chunk. It keeps `dúvida
principal`, `relato do caso clínico`, and items `a)`–`f)` (sinais e sintomas, histórico
clínico, exames, tratamentos em curso, evolução clínica, demais observações) together.
Anexo I Art. 3º (teleconsultor recommendations, 2399 characters) is **atomic** because
of nested lettered lists and is kept as one chunk under the 3000 hard max.

**Suitable for retrieval next?** **Yes**, as the normative set. Short Portaria articles
(94–140 characters) are structurally complete but will be weak embedding units; do not
merge them with unrelated DOU text to pad length.

## 2. Solicitation protocol 2013 — `ms-ufrgs-manual-telessaude-solicitacao-2013`

| Metric | Value |
| --- | --- |
| Source pages | 37 |
| Meaningful pages after filters | 30 |
| Empty pages skipped | 3, 7, 9, 11, 17 |
| Figure-only pages skipped | 13, 14 (Figura 1 flow diagram) |
| Document-specific filtering | none beyond empty/figure skip + header strip |
| Structural sections | 16 |
| Chunks | 25 |
| Char length min / median / max | 294 / 1520 / 2997 |
| Sections split | front-matter; INTRODUÇÃO; 2.2; 2.4; 3.1; 3.3 |

**Numbered provenance:** preserved. Examples of `section_path`:

- `MONTAGEM DA SOLICITAÇÃO > 2.1 Motivação`
- `MONTAGEM DA SOLICITAÇÃO > 2.1 Motivação > 2.1.1 Casos pessoais / teleconsulta`
- `MONTAGEM DA SOLICITAÇÃO > 2.2 Foco Principal e Focos Secundários` and `2.2.1 Escopo`
- `MONTAGEM DA SOLICITAÇÃO > 2.3 Enfoque` and `2.4 Formato`
- `LEITURA DA RESPOSTA > 3.1` … `3.5`
- `AVALIAÇÃO DA RESPOSTA`, `REFERÊNCIAS`

The ALLCAPS parent `MONTAGEM DA SOLICITAÇÃO` is heading-only in the PDF (immediately
followed by `2.1`); it is **not** emitted as its own chunk, but children keep it in
`section_path`.

**Representative (abbreviated):** `2.1 Motivação` discusses real clinical doubt in
AB/APS as the reason to request teleconsultoria (not quoted at length here).

**Suitable for retrieval next?** **Yes** for chapters 2–4. Front-matter still mixes
cover/catalog/sumário into a few oversized chunks (limitation below).

## 3. Telerregulation protocol 2013 — `ms-ufrgs-manual-telessaude-telerregulacao-2013`

| Metric | Value |
| --- | --- |
| Source pages | 44 |
| Meaningful pages after filters | 36 |
| Empty pages skipped | 3, 7, 9, 11, 17 |
| Figure-only pages skipped | 13, 14, 21 (flow / conceptual diagrams) |
| Document-specific filtering | same empty/figure/header rules |
| Structural sections | 27 |
| Chunks | 35 |
| Char length min / median / max | 129 / 1501 / 2995 |
| Sections split | front-matter; INTRODUÇÃO; TELERREGULAÇÃO; 2.1.4; 2.1.6; REFERÊNCIAS |

**Numbered provenance:** preserved. Examples:

- `TELERREGULAÇÃO > 2.1 Avaliação da Solicitação`
- `… > 2.1.1 Escopo` through `2.1.6 Classificação`
- `… > 2.2 Escolha do Teleconsultor` and `2.2.1`–`2.2.4`
- `… > 2.3 Considerações de Telerregulação`
- `AUDITORIA > 3.1` … `3.9`
- `REFERÊNCIAS`

**Representative (abbreviated):** `2.1 Avaliação da Solicitação` states that the first
telerregulation step is to evaluate the request so the telerregulador can open a
channel with solicitante and teleconsultor when needed.

**Suitable for retrieval next?** **Yes** for chapters 2–3. Same front-matter caveat.

## Cross-cutting limitations

1. **Front-matter / sumário** is one logical bucket (cover, catalog, TOC). It is not a
   clean “introduction” chunk. Retrieval should down-rank `section == front-matter`
   rather than treating it as protocol guidance.
2. **Chapter titles printed as running footers** (e.g. `INTRODUÇÃO` at the end of
   page 12) mean some intro body stays in the previous bucket until the next heading.
3. **Wrapped headings** can truncate `section` labels (`3.3 … no Contexto do`). Body
   text after the wrap is still in the chunk.
4. **Figures** are skipped when the page is diagram-dominated (`[` labels or ligature
   `/f_` with little prose). Mixed figure+prose pages are kept; leftover figure tokens
   may remain at page bottoms.
5. **Hyphenation:** only lowercase `-\n` letter pairs are joined (`ges-\ntores` →
   `gestores`). Compounds such as `PRÉ-HOSPITALAR` keep the hyphen. No spelling
   “repair”.
6. **Legal wording is not rewritten.** DOU hard wraps and flattened tables from
   unrelated portarias were excluded by span, not edited.
7. **Page provenance on splits** is the parent section range, not a finer character
   map.
8. **No chunk exceeds 3000 characters** in this run. Atomic RATC articles with lists
   were kept intact; none needed the `exceeds_max_atomic` exception.

## Normalization actually applied

- `\r\n` / `\r` → `\n`
- Collapse repeated horizontal whitespace; cap blank lines at two
- Safe linebreak dehyphenation (see above)
- DOU ICP-Brasil / ISSN banner strip
- Manual institution line, running protocol title, stacked ministry/university cover
  lines, lone page numbers, `Brasília – DF`

Not applied: OCR, clinical paraphrase, modernization of 2013 terminology, silent
ligature repair in figure text.

## Tests

Synthetic fixtures in `tests/test_rag_chunking.py` cover deterministic ids/order,
normalization, dehyphenation, empty and figure pages, RATC span (10.339/10.340/10.342
absent; RELC mention inside 10.341 kept), legal list coherence, numbered hierarchy
for both manuals, footnotes/GRADE/`I R B O`/ISBN not treated as headings, long-section
splits, hard-max vs atomic exception, page provenance, no network, gitignored
`rag/parsed/**`.

## Recommendation for the retrieval/embedding phase

Offline embedding and gold-set evaluation are reported in
[`docs/rag-retrieval-quality-audit.md`](rag-retrieval-quality-audit.md).
`chunk_v1` was **not** retuned from that audit. E5-only ranking is **not** a sufficient gate for assist (TF-IDF is the supported retriever after the retrieval audit). Offline grounded generation was later **implemented and evaluated** through v4; **`/v1/assist` remains unimplemented**. See [`docs/rag-grounded-generation-quality-audit.md`](rag-grounded-generation-quality-audit.md).
