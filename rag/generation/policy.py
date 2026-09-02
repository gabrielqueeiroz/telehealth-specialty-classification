"""Generation-policy presentation of RATC Anexo I Art. 3º.

Source-semantic split, not benchmark-tuned:

- Caput + items I–III define the *recommendation record* (identifiers,
  teleconsultor identification, problems/diagnoses evaluated).
- Item IV defines *how orientations may be given*: técnico-científicas
  decision support for the requesting professional, without direct
  prescription to the patient.

This experiment generates a request-quality assessment, not a teleconsultor
recommendation record. A structurally minimal subset is therefore the
extractive Roman item IV (plus the article heading already copied as
``governing_prefix`` by packing extract). No paraphrase. No LLM summary.

If the source chunk cannot be split on Roman clauses, the whole article is
kept rather than inventing a subset.
"""

from __future__ import annotations

from rag.packing.extract import extract_units
from rag.packing.units import EvidenceUnit
from rag.retrieval.evidence import EvidenceItem

POLICY_FULL = "full"
POLICY_ART3_ITEM_IV = "art3_item_iv"
POLICY_MODES = frozenset({POLICY_FULL, POLICY_ART3_ITEM_IV})

ART3_SECTION_MARKER = "ANEXO I (RATC) > Art. 3º"


def _item_from_unit(unit: EvidenceUnit) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=unit.chunk_id,
        document_id=unit.document_id,
        title=unit.title,
        section=unit.section,
        section_path=unit.section_path,
        page_start=unit.page_start,
        page_end=unit.page_end,
        guidance_role=unit.guidance_role,
        publication_date=unit.publication_date,
        text=unit.text if unit.whole_chunk else unit.packed_text,
        char_count=len(unit.text if unit.whole_chunk else unit.packed_text),
        origins=unit.origins,
        lexical=unit.lexical,
    )


def _is_item_iv(unit: EvidenceUnit) -> bool:
    body = unit.text.lstrip()
    return body.startswith("IV ") or body.startswith("IV-") or body.startswith("IV–") or body.startswith("IV—")


def select_generation_policy(
    units: tuple[EvidenceUnit, ...],
    *,
    mode: str,
) -> tuple[EvidenceUnit, ...]:
    if mode not in POLICY_MODES:
        raise ValueError(f"unsupported generation_policy_mode {mode!r}")
    if mode == POLICY_FULL:
        return units
    selected: list[EvidenceUnit] = []
    for unit in units:
        if ART3_SECTION_MARKER not in unit.section_path:
            selected.append(unit)
            continue
        extracted = extract_units(_item_from_unit(unit), source_url=unit.source_url)
        iv = tuple(row for row in extracted if _is_item_iv(row))
        if not iv:
            selected.append(unit)
        else:
            selected.extend(iv)
    return tuple(selected)
