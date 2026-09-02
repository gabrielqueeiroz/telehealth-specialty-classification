"""Classify why assembled evidence still misses a primary gold section."""

from __future__ import annotations

from rag.eval.request_gold import RequestScenario
from rag.retrieval.evidence import EvidenceItem
from rag.retrieval.schema import CriteriaRegistry

FAILURE_TAGS = (
    "criterion absent from registry",
    "criterion applicability failed",
    "criterion retrieval miss",
    "budget eviction",
    "source/chunk limitation",
    "gold ambiguity",
    "figure-only evidence",
    "multiple evidence requirements",
    "other",
)


def _criteria_for_target(
    registry: CriteriaRegistry,
    document_id: str,
    section_path: str,
) -> tuple[str, ...]:
    out: list[str] = []
    for criterion in registry.criteria:
        for expected in criterion.expected_sections:
            if expected.document_id == document_id and expected.section_path == section_path:
                out.append(criterion.criterion_id)
    return tuple(out)


def _item_for_key(
    items: tuple[EvidenceItem, ...],
    document_id: str,
    section_path: str,
) -> EvidenceItem | None:
    for item in items:
        if item.document_id == document_id and item.section_path == section_path:
            return item
    return None


def classify_missing_primary(
    *,
    scenario: RequestScenario,
    document_id: str,
    section_path: str,
    applicable_ids: tuple[str, ...],
    before_budget: tuple[EvidenceItem, ...],
    after_budget: tuple[EvidenceItem, ...],
    registry: CriteriaRegistry,
    chunks_by_key: dict[tuple[str, str], tuple[EvidenceItem, ...]] | None = None,
) -> str:
    if _item_for_key(after_budget, document_id, section_path) is not None:
        return "other"
    if _item_for_key(before_budget, document_id, section_path) is not None:
        return "budget eviction"
    if scenario.review:
        return "gold ambiguity"
    owners = _criteria_for_target(registry, document_id, section_path)
    if not owners:
        source_note = _source_limitation(section_path, chunks_by_key, document_id)
        return source_note or "criterion absent from registry"
    applicable_owners = tuple(cid for cid in owners if cid in applicable_ids)
    if not applicable_owners:
        return "criterion applicability failed"
    source_note = _source_limitation(section_path, chunks_by_key, document_id)
    if source_note:
        return source_note
    if len(scenario.primary()) > 1 and any(
        item.key() in scenario.keys(primary_only=True) for item in after_budget
    ):
        return "multiple evidence requirements"
    return "criterion retrieval miss"


def _source_limitation(
    section_path: str,
    chunks_by_key: dict[tuple[str, str], tuple[EvidenceItem, ...]] | None,
    document_id: str,
) -> str | None:
    if chunks_by_key is None:
        return None
    matches = chunks_by_key.get((document_id, section_path), ())
    if not matches:
        return "source/chunk limitation"
    text = " ".join(item.text for item in matches)
    if "Figura" in text and all(item.char_count < 500 for item in matches):
        return "figure-only evidence"
    return None
