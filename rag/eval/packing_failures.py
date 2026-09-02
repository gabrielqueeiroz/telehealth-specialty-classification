"""Classify packing-induced gold losses. Eval-only; not used by the packer."""

from __future__ import annotations

from rag.packing.units import EvidenceUnit

PACKING_LOSS_TAGS = (
    "budget eviction",
    "redundant-parent policy",
    "evidence-unit extraction failure",
    "criterion allocation",
    "authority preservation displacement",
    "source structure limitation",
    "gold ambiguity",
    "other",
)


def classify_packing_loss(
    *,
    document_id: str,
    section_path: str,
    packed: tuple[EvidenceUnit, ...],
    evicted: tuple[EvidenceUnit, ...],
    eviction_reasons: tuple[tuple[str, str], ...],
    review: bool = False,
) -> str:
    if any(u.document_id == document_id and u.section_path == section_path for u in packed):
        return "other"
    if review:
        return "gold ambiguity"
    reason_by_id = dict(eviction_reasons)
    matching = [u for u in evicted if u.document_id == document_id and u.section_path == section_path]
    if not matching:
        return "evidence-unit extraction failure"
    reasons = {reason_by_id.get(u.evidence_unit_id, "budget eviction") for u in matching}
    if "redundant-parent policy" in reasons:
        return "redundant-parent policy"
    if "near-duplicate" in reasons and all(
        r in {"near-duplicate", "budget eviction"} for r in reasons
    ):
        return "criterion allocation"
    if matching and all(u.deprioritized_parent for u in matching):
        return "redundant-parent policy"
    if "budget eviction" in reasons:
        return "budget eviction"
    if "criterion allocation" in reasons:
        return "criterion allocation"
    if all(u.char_count < 500 and "Figura" in u.text for u in matching):
        return "source structure limitation"
    return "other"
