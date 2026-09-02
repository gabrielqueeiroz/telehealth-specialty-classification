"""Transparent parent/child redundancy policy for packing (not retrieval)."""

from __future__ import annotations

from dataclasses import replace

from rag.packing.hierarchy import is_descendant_path
from rag.packing.schema import PackingConfig
from rag.packing.units import EvidenceUnit
from rag.retrieve.lexical import tokenize


def _word_set(text: str) -> set[str]:
    return {tok for tok in tokenize(text) if len(tok) > 2}


def token_overlap_ratio(parent_text: str, child_texts: tuple[str, ...]) -> float:
    parent = _word_set(parent_text)
    if not parent:
        return 0.0
    children: set[str] = set()
    for text in child_texts:
        children.update(_word_set(text))
    return len(parent & children) / len(parent)


def jaccard(a: str, b: str) -> float:
    sa, sb = _word_set(a), _word_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def mark_redundant_parents(
    units: tuple[EvidenceUnit, ...],
    config: PackingConfig,
) -> tuple[EvidenceUnit, ...]:
    """Deprioritize a parent when a retrieved leaf already covers it.

    A parent is deprioritized only when:
    - a descendant section from the same document is also present; AND
    - the parent is a short figure caption, or its tokens largely occur in the
      leaves; AND
    - every criterion origin on the parent also appears on at least one leaf.

    Distinct material (low overlap, unique criterion) keeps the parent.
    """
    by_key: dict[tuple[str, str], list[EvidenceUnit]] = {}
    for unit in units:
        by_key.setdefault(unit.key(), []).append(unit)
    keys = tuple(by_key)
    flagged: set[str] = set()
    for parent in units:
        children_keys = [
            key
            for key in keys
            if key[0] == parent.document_id
            and is_descendant_path(parent.section_path, key[1])
        ]
        if not children_keys:
            continue
        child_units = tuple(u for key in children_keys for u in by_key[key])
        child_criteria = {cid for u in child_units for cid in u.criterion_ids}
        unique = set(parent.criterion_ids) - child_criteria
        if unique:
            continue
        figure_short = (
            "Figura" in parent.text and parent.char_count <= config.figure_parent_max_chars
        )
        overlap = token_overlap_ratio(parent.text, tuple(u.text for u in child_units))
        if figure_short or overlap >= config.parent_token_overlap_suppress:
            flagged.add(parent.evidence_unit_id)
    if not flagged:
        return units
    return tuple(
        replace(unit, deprioritized_parent=True)
        if unit.evidence_unit_id in flagged
        else unit
        for unit in units
    )
