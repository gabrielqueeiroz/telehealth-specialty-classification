"""Map evidence units to assessment vs generation-policy context groups."""

from __future__ import annotations

from rag.packing.units import EvidenceUnit, unit_is_policy
from rag.retrieval.schema import CriteriaRegistry, UniversalPolicy


ASSESSMENT_POLICY = "assessment_policy"
ASSESSMENT_EVIDENCE = "assessment_evidence"
GENERATION_POLICY = "generation_policy"
GROUPS = (ASSESSMENT_POLICY, ASSESSMENT_EVIDENCE, GENERATION_POLICY)


def policy_keys(rows: tuple[UniversalPolicy, ...]) -> frozenset[tuple[str, str]]:
    return frozenset((row.document_id, row.section_path) for row in rows)


def unit_group(
    unit: EvidenceUnit,
    *,
    assessment_policy_keys: frozenset[tuple[str, str]],
    generation_policy_keys: frozenset[tuple[str, str]],
) -> str:
    """Classify by source identity, not retrieval score and not gold labels."""
    key = unit.key()
    if key in assessment_policy_keys or unit_is_policy(unit):
        return ASSESSMENT_POLICY
    if key in generation_policy_keys:
        return GENERATION_POLICY
    return ASSESSMENT_EVIDENCE


def partition_units(
    units: tuple[EvidenceUnit, ...],
    *,
    assessment_policy_keys: frozenset[tuple[str, str]],
    generation_policy_keys: frozenset[tuple[str, str]],
) -> dict[str, tuple[EvidenceUnit, ...]]:
    buckets: dict[str, list[EvidenceUnit]] = {name: [] for name in GROUPS}
    for unit in units:
        buckets[
            unit_group(
                unit,
                assessment_policy_keys=assessment_policy_keys,
                generation_policy_keys=generation_policy_keys,
            )
        ].append(unit)
    return {name: tuple(buckets[name]) for name in GROUPS}


def active_assessment_ids(
    applicable: tuple[str, ...],
    registry: CriteriaRegistry,
) -> tuple[str, ...]:
    allowed = set(registry.assessment_criterion_ids())
    return tuple(cid for cid in applicable if cid in allowed)


def represented_assessment_criteria(
    units: tuple[EvidenceUnit, ...],
    *,
    assessment_policy_keys: frozenset[tuple[str, str]],
    policy_covers: frozenset[str],
) -> frozenset[str]:
    ids: set[str] = set()
    for unit in units:
        ids.update(unit.criterion_ids)
        if unit.key() in assessment_policy_keys or unit_is_policy(unit):
            ids.update(policy_covers)
    return frozenset(ids)


def active_criterion_coverage_rate(
    packed: tuple[EvidenceUnit, ...],
    *,
    active_assessment: tuple[str, ...],
    assessment_policy_keys: frozenset[tuple[str, str]],
    policy_covers: frozenset[str],
) -> float:
    if not active_assessment:
        return 1.0
    represented = represented_assessment_criteria(
        packed,
        assessment_policy_keys=assessment_policy_keys,
        policy_covers=policy_covers,
    )
    hit = sum(1 for cid in active_assessment if cid in represented)
    return hit / len(active_assessment)
