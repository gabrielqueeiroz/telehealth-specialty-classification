"""Budget-aware assessment selector. No gold. No scenario identifiers."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

from rag.chunk.types import Chunk
from rag.packing.pack import _best_rank_score, _near_duplicate, _query_overlap, items_to_units
from rag.packing.redundancy import mark_redundant_parents
from rag.packing.responsibilities import (
    ASSESSMENT_EVIDENCE,
    ASSESSMENT_POLICY,
    GENERATION_POLICY,
    active_assessment_ids,
    partition_units,
    policy_keys,
)
from rag.packing.schema import PackingConfig
from rag.packing.select_schema import SelectionConfig
from rag.packing.units import EvidenceUnit
from rag.retrieval.evidence import EvidenceItem
from rag.retrieval.schema import CriteriaRegistry

AWARE = "budget_aware_assessment"
TOKEN_BUDGET_V1 = "token_budget_v1"

CostFn = Callable[[EvidenceUnit], int]


@dataclass(frozen=True)
class SeparatedContext:
    strategy: str
    max_chars: int
    assessment_policy: tuple[EvidenceUnit, ...]
    assessment_evidence: tuple[EvidenceUnit, ...]
    generation_policy: tuple[EvidenceUnit, ...]
    evicted_assessment: tuple[EvidenceUnit, ...]
    eviction_reasons: tuple[tuple[str, str], ...]
    used_assessment_chars: int
    max_tokens: int | None = None
    used_assessment_tokens: int | None = None
    cost_kind: str = "chars"

    @property
    def assessment_packed(self) -> tuple[EvidenceUnit, ...]:
        return self.assessment_policy + self.assessment_evidence


def _char_cost(unit: EvidenceUnit) -> int:
    return unit.packed_char_count


def _cost_of(unit: EvidenceUnit, cost_fn: CostFn) -> int:
    return int(cost_fn(unit))


def _fits_cost(used: int, cost: int, max_cost: int) -> bool:
    return used + cost <= max_cost


def _strength_tuple(
    unit: EvidenceUnit,
    *,
    active: tuple[str, ...],
    queries: dict[str, str],
) -> tuple:
    cids = [cid for cid in unit.criterion_ids if cid in active] or list(unit.criterion_ids)
    if not cids:
        rank, score = _best_rank_score(unit, None)
        return (-rank, 0.0, score, unit.evidence_unit_id)
    rank, score = min(
        (_best_rank_score(unit, cid) for cid in cids),
        key=lambda row: (row[0], -row[1]),
    )
    overlap = max(_query_overlap(unit.packed_text, queries.get(cid, "")) for cid in cids)
    return (-rank, overlap, score, unit.evidence_unit_id)


def _subset_compatible(units: tuple[EvidenceUnit, ...], threshold: float) -> bool:
    packed: list[EvidenceUnit] = []
    for unit in units:
        if _near_duplicate(unit, tuple(packed), threshold):
            return False
        packed.append(unit)
    return True


def _covering_score(
    chosen: tuple[EvidenceUnit, ...],
    *,
    remaining: frozenset[str],
    active: tuple[str, ...],
    queries: dict[str, str],
    cost_fn: CostFn,
) -> tuple:
    cover: set[str] = set()
    for unit in chosen:
        cover.update(set(unit.criterion_ids) & remaining)
    complementary_sections = len(
        {unit.key() for unit in chosen if unit.guidance_role == "complementary"}
    )
    strengths = tuple(
        sorted(
            (_strength_tuple(unit, active=active, queries=queries) for unit in chosen),
            reverse=True,
        )
    )
    parent_n = sum(1 for unit in chosen if unit.deprioritized_parent)
    cost = sum(_cost_of(unit, cost_fn) for unit in chosen)
    ids = tuple(sorted(unit.evidence_unit_id for unit in chosen))
    return (len(cover), complementary_sections, strengths, -parent_n, -cost, ids)


def _greedy_cover(
    candidates: tuple[EvidenceUnit, ...],
    *,
    remaining: frozenset[str],
    budget: int,
    threshold: float,
    active: tuple[str, ...],
    queries: dict[str, str],
    cost_fn: CostFn,
) -> tuple[EvidenceUnit, ...]:
    selected: list[EvidenceUnit] = []
    used = 0
    uncovered = set(remaining)
    pool = list(candidates)
    while uncovered and pool:

        def key(unit: EvidenceUnit) -> tuple:
            new = len(set(unit.criterion_ids) & uncovered)
            return (
                new,
                _strength_tuple(unit, active=active, queries=queries),
                -_cost_of(unit, cost_fn),
                unit.evidence_unit_id,
            )

        pool.sort(key=key, reverse=True)
        picked = None
        for unit in pool:
            if len(set(unit.criterion_ids) & uncovered) == 0:
                continue
            cost = _cost_of(unit, cost_fn)
            if not _fits_cost(used, cost, budget):
                continue
            if _near_duplicate(unit, tuple(selected), threshold):
                continue
            picked = unit
            break
        if picked is None:
            break
        selected.append(picked)
        used += _cost_of(picked, cost_fn)
        uncovered -= set(picked.criterion_ids)
        pool = [unit for unit in pool if unit.evidence_unit_id != picked.evidence_unit_id]
    return tuple(selected)


def _enumerate_cover(
    candidates: tuple[EvidenceUnit, ...],
    *,
    remaining: frozenset[str],
    budget: int,
    threshold: float,
    active: tuple[str, ...],
    queries: dict[str, str],
    limit: int,
    cost_fn: CostFn,
) -> tuple[EvidenceUnit, ...]:
    if not remaining or not candidates or budget <= 0:
        return ()
    covering = tuple(
        unit for unit in candidates if set(unit.criterion_ids) & remaining
    )
    primary = tuple(unit for unit in covering if not unit.deprioritized_parent)
    covered_by_primary = {cid for unit in primary for cid in unit.criterion_ids}
    missing = remaining - covered_by_primary
    if missing:
        extra = tuple(
            unit
            for unit in covering
            if unit.deprioritized_parent and set(unit.criterion_ids) & missing
        )
        primary = primary + extra
    if not primary:
        primary = covering
    if len(primary) > limit:
        return _greedy_cover(
            primary,
            remaining=remaining,
            budget=budget,
            threshold=threshold,
            active=active,
            queries=queries,
            cost_fn=cost_fn,
        )
    best: tuple[EvidenceUnit, ...] = ()
    best_score = _covering_score(
        (), remaining=remaining, active=active, queries=queries, cost_fn=cost_fn
    )
    for size in range(1, len(primary) + 1):
        for combo in itertools.combinations(primary, size):
            cost = sum(_cost_of(unit, cost_fn) for unit in combo)
            if cost > budget:
                continue
            if not _subset_compatible(combo, threshold):
                continue
            score = _covering_score(
                combo, remaining=remaining, active=active, queries=queries, cost_fn=cost_fn
            )
            if score > best_score:
                best_score = score
                best = combo
    return tuple(sorted(best, key=lambda unit: unit.evidence_unit_id))


def _supporting_value(
    unit: EvidenceUnit,
    *,
    selected_keys: set[tuple[str, str]],
    weights,
    active: tuple[str, ...],
) -> int:
    value = 0
    if unit.key() not in selected_keys:
        value += weights.new_section
    if unit.guidance_role == "complementary":
        value += weights.complementary
    cid = unit.criterion_ids[0] if unit.criterion_ids else None
    rank, _score = _best_rank_score(unit, cid)
    value += max(0, weights.rank_bonus_max - rank)
    extra = max(0, len(set(unit.criterion_ids) & set(active)) - 1)
    value += extra * weights.extra_active_criterion
    if unit.deprioritized_parent:
        value -= weights.deprioritized_parent_penalty
    return max(value, 1)


def _knapsack_fill(
    candidates: tuple[EvidenceUnit, ...],
    *,
    selected: tuple[EvidenceUnit, ...],
    budget_left: int,
    threshold: float,
    weights,
    active: tuple[str, ...],
    cost_fn: CostFn,
) -> tuple[EvidenceUnit, ...]:
    items = []
    for unit in sorted(candidates, key=lambda row: row.evidence_unit_id):
        if any(row.evidence_unit_id == unit.evidence_unit_id for row in selected):
            continue
        cost = _cost_of(unit, cost_fn)
        if cost <= 0 or cost > budget_left:
            continue
        if _near_duplicate(unit, selected, threshold):
            continue
        items.append(unit)
    if not items or budget_left <= 0:
        return ()
    cap = budget_left
    best_value = [-1] * (cap + 1)
    best_used = [0] * (cap + 1)
    best_ids: list[tuple[str, ...]] = [() for _ in range(cap + 1)]
    best_value[0] = 0
    selected_keys = {unit.key() for unit in selected}
    for unit in items:
        cost = _cost_of(unit, cost_fn)
        value = _supporting_value(
            unit, selected_keys=selected_keys, weights=weights, active=active
        )
        uid = unit.evidence_unit_id
        for width in range(cap, cost - 1, -1):
            prev = best_value[width - cost]
            if prev < 0:
                continue
            cand_v = prev + value
            cand_used = best_used[width - cost] + cost
            cand_ids = tuple(sorted(best_ids[width - cost] + (uid,)))
            cur = (best_value[width], best_used[width], best_ids[width])
            if cand_v > cur[0] or (cand_v == cur[0] and (cand_used, cand_ids) > (cur[1], cur[2])):
                best_value[width] = cand_v
                best_used[width] = cand_used
                best_ids[width] = cand_ids
    winner = max(
        range(cap + 1),
        key=lambda width: (best_value[width], best_used[width], best_ids[width]),
    )
    chosen_ids = set(best_ids[winner])
    return tuple(unit for unit in items if unit.evidence_unit_id in chosen_ids)


def _reason_for(
    unit: EvidenceUnit,
    *,
    packed_ids: set[str],
    remaining_uncovered: set[str],
) -> str:
    if unit.evidence_unit_id in packed_ids:
        return "selected"
    if unit.deprioritized_parent:
        return "redundancy suppression"
    if remaining_uncovered and set(unit.criterion_ids) & remaining_uncovered:
        return "criterion-selection failure"
    return "assessment-budget eviction"


def _select_with_cost(
    items: tuple[EvidenceItem, ...],
    *,
    max_cost: int,
    cost_fn: CostFn,
    packing: PackingConfig,
    selection: SelectionConfig,
    registry: CriteriaRegistry,
    applicable_criterion_ids: tuple[str, ...],
    chunks: tuple[Chunk, ...],
    strategy: str,
    cost_kind: str,
    generation_policy_override: tuple[EvidenceUnit, ...] | None = None,
) -> SeparatedContext:
    if max_cost <= 0:
        raise ValueError("max_cost must be positive")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    extracted = items_to_units(
        items, extract=True, config=packing, chunks_by_id=chunks_by_id
    )
    whole = items_to_units(
        items, extract=False, config=packing, chunks_by_id=chunks_by_id
    )
    assess_keys = policy_keys(registry.universal_policy)
    gen_keys = policy_keys(registry.generation_policy)
    extracted_groups = partition_units(
        extracted,
        assessment_policy_keys=assess_keys,
        generation_policy_keys=gen_keys,
    )
    whole_groups = partition_units(
        whole,
        assessment_policy_keys=assess_keys,
        generation_policy_keys=gen_keys,
    )
    assessment_policy = extracted_groups[ASSESSMENT_POLICY]
    generation_policy = (
        generation_policy_override
        if generation_policy_override is not None
        else whole_groups[GENERATION_POLICY]
    )
    candidates = mark_redundant_parents(extracted_groups[ASSESSMENT_EVIDENCE], packing)
    queries = {row.criterion_id: row.query for row in registry.criteria}
    active = active_assessment_ids(applicable_criterion_ids, registry)
    policy_covers = selection.assessment_policy_covers
    remaining = frozenset(cid for cid in active if cid not in policy_covers)

    packed_policy: list[EvidenceUnit] = []
    used = 0
    reasons: dict[str, str] = {}
    for unit in assessment_policy:
        packed_policy.append(unit)
        used += _cost_of(unit, cost_fn)
    budget_left = max(0, max_cost - used)
    threshold = packing.near_duplicate_jaccard

    covering = _enumerate_cover(
        candidates,
        remaining=remaining,
        budget=budget_left,
        threshold=threshold,
        active=active,
        queries=queries,
        limit=selection.enumerate_covering_limit,
        cost_fn=cost_fn,
    )
    for unit in covering:
        if _near_duplicate(unit, tuple(packed_policy), threshold):
            reasons[unit.evidence_unit_id] = "redundancy suppression"
            continue
        cost = _cost_of(unit, cost_fn)
        if not _fits_cost(used, cost, max_cost):
            reasons[unit.evidence_unit_id] = "assessment-budget eviction"
            continue
        packed_policy.append(unit)
        used += cost
    budget_left = max(0, max_cost - used)
    supporting = _knapsack_fill(
        candidates,
        selected=tuple(packed_policy),
        budget_left=budget_left,
        threshold=threshold,
        weights=selection.weights,
        active=active,
        cost_fn=cost_fn,
    )
    evidence: list[EvidenceUnit] = [
        unit for unit in packed_policy[len(assessment_policy) :]
    ]
    for unit in supporting:
        if unit.evidence_unit_id in {row.evidence_unit_id for row in evidence}:
            continue
        cost = _cost_of(unit, cost_fn)
        if not _fits_cost(used, cost, max_cost):
            reasons[unit.evidence_unit_id] = "assessment-budget eviction"
            continue
        evidence.append(unit)
        used += cost

    packed_ids = {unit.evidence_unit_id for unit in assessment_policy} | {
        unit.evidence_unit_id for unit in evidence
    }
    packed_for_cover = tuple(assessment_policy) + tuple(evidence)
    still_uncovered = set(remaining)
    for unit in packed_for_cover:
        still_uncovered -= set(unit.criterion_ids)
    evicted = tuple(
        unit for unit in candidates if unit.evidence_unit_id not in packed_ids
    )
    evict_reasons = []
    for unit in evicted:
        tag = reasons.get(unit.evidence_unit_id) or _reason_for(
            unit, packed_ids=packed_ids, remaining_uncovered=still_uncovered
        )
        evict_reasons.append((unit.evidence_unit_id, tag))
    used_chars = sum(unit.packed_char_count for unit in packed_for_cover)
    return SeparatedContext(
        strategy=strategy,
        max_chars=max_cost if cost_kind == "chars" else 0,
        assessment_policy=tuple(assessment_policy),
        assessment_evidence=tuple(evidence),
        generation_policy=generation_policy,
        evicted_assessment=evicted,
        eviction_reasons=tuple(evict_reasons),
        used_assessment_chars=used_chars if cost_kind == "tokens" else used,
        max_tokens=max_cost if cost_kind == "tokens" else None,
        used_assessment_tokens=used if cost_kind == "tokens" else None,
        cost_kind=cost_kind,
    )


def select_assessment_context(
    items: tuple[EvidenceItem, ...],
    *,
    max_chars: int,
    packing: PackingConfig,
    selection: SelectionConfig,
    registry: CriteriaRegistry,
    applicable_criterion_ids: tuple[str, ...],
    chunks: tuple[Chunk, ...] = (),
) -> SeparatedContext:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    return _select_with_cost(
        items,
        max_cost=max_chars,
        cost_fn=_char_cost,
        packing=packing,
        selection=selection,
        registry=registry,
        applicable_criterion_ids=applicable_criterion_ids,
        chunks=chunks,
        strategy=AWARE,
        cost_kind="chars",
    )


def select_assessment_context_tokens(
    items: tuple[EvidenceItem, ...],
    *,
    max_tokens: int,
    cost_fn: CostFn,
    packing: PackingConfig,
    selection: SelectionConfig,
    registry: CriteriaRegistry,
    applicable_criterion_ids: tuple[str, ...],
    chunks: tuple[Chunk, ...] = (),
    generation_policy: tuple[EvidenceUnit, ...] | None = None,
) -> SeparatedContext:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    return _select_with_cost(
        items,
        max_cost=max_tokens,
        cost_fn=cost_fn,
        packing=packing,
        selection=selection,
        registry=registry,
        applicable_criterion_ids=applicable_criterion_ids,
        chunks=chunks,
        strategy=TOKEN_BUDGET_V1,
        cost_kind="tokens",
        generation_policy_override=generation_policy,
    )
