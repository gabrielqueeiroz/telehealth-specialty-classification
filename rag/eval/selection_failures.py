"""Classify assessment-packing gold losses. Eval-only; selector does not import this."""

from __future__ import annotations

from rag.packing.units import EvidenceUnit

SELECTION_LOSS_TAGS = (
    "acquisition_miss",
    "assessment-budget eviction",
    "responsibility reclassification",
    "redundancy suppression",
    "criterion-selection failure",
    "structural extraction limitation",
    "other",
)


def classify_selection_loss(
    *,
    document_id: str,
    section_path: str,
    packed: tuple[EvidenceUnit, ...],
    evicted: tuple[EvidenceUnit, ...],
    eviction_reasons: tuple[tuple[str, str], ...],
    generation_policy: tuple[EvidenceUnit, ...],
    review: bool = False,
) -> str:
    key = (document_id, section_path)
    if any(unit.key() == key for unit in packed):
        return "other"
    if any(unit.key() == key for unit in generation_policy):
        return "responsibility reclassification"
    if review:
        return "other"
    reason_by_id = dict(eviction_reasons)
    matching = [unit for unit in evicted if unit.key() == key]
    if not matching:
        return "structural extraction limitation"
    reasons = {reason_by_id.get(unit.evidence_unit_id, "assessment-budget eviction") for unit in matching}
    if "responsibility reclassification" in reasons:
        return "responsibility reclassification"
    if "redundancy suppression" in reasons:
        return "redundancy suppression"
    if "criterion-selection failure" in reasons:
        return "criterion-selection failure"
    if "assessment-budget eviction" in reasons:
        return "assessment-budget eviction"
    return "other"
