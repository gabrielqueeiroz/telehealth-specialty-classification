"""Deterministic criterion-aware evidence packing (no gold, no LLM)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunk.types import Chunk
from rag.packing.extract import extract_units
from rag.packing.redundancy import jaccard, mark_redundant_parents
from rag.packing.schema import PackingConfig
from rag.packing.units import EvidenceUnit, unit_is_policy, whole_chunk_unit
from rag.retrieve.lexical import tokenize
from rag.retrieval.evidence import EvidenceItem

NAIVE = "naive_prefix"
WHOLE = "criterion_whole_chunk"
UNITS = "criterion_evidence_unit"


@dataclass(frozen=True)
class PackedEvidence:
    strategy: str
    max_chars: int
    packed: tuple[EvidenceUnit, ...]
    evicted: tuple[EvidenceUnit, ...]
    eviction_reasons: tuple[tuple[str, str], ...]  # unit_id, reason
    used_chars: int


def _source_url(item: EvidenceItem, chunks_by_id: dict[str, Chunk]) -> str:
    chunk = chunks_by_id.get(item.chunk_id)
    return chunk.source_url if chunk is not None else ""


def items_to_units(
    items: tuple[EvidenceItem, ...],
    *,
    extract: bool,
    config: PackingConfig,
    chunks_by_id: dict[str, Chunk] | None = None,
) -> tuple[EvidenceUnit, ...]:
    lookup = chunks_by_id or {}
    units: list[EvidenceUnit] = []
    for item in items:
        url = _source_url(item, lookup)
        if extract:
            units.extend(
                extract_units(
                    item,
                    source_url=url,
                    min_paragraph_chars=config.min_paragraph_chars,
                )
            )
        else:
            units.append(whole_chunk_unit(item, source_url=url))
    return tuple(units)


def _query_overlap(text: str, query: str) -> float:
    a = {t for t in tokenize(text) if len(t) > 2}
    b = {t for t in tokenize(query) if len(t) > 2}
    if not a or not b:
        return 0.0
    return len(a & b) / len(b)


def _best_rank_score(unit: EvidenceUnit, criterion_id: str | None) -> tuple[int, float]:
    rows = unit.lexical
    if criterion_id:
        wanted = f"criterion:{criterion_id}"
        subset = tuple(row for row in rows if row.origin == wanted)
        if subset:
            rows = subset
    if not rows:
        if unit_is_policy(unit):
            return (0, 1.0)
        return (10_000, 0.0)
    best = min(rows, key=lambda row: (row.rank, -row.score))
    return (best.rank, best.score)


def _strength(
    unit: EvidenceUnit,
    *,
    criterion_id: str | None,
    queries: dict[str, str],
) -> tuple:
    rank, score = _best_rank_score(unit, criterion_id)
    query = queries.get(criterion_id or "", "")
    overlap = _query_overlap(unit.packed_text, query) if query else 0.0
    normative = 0 if unit.guidance_role == "normative" else 1
    return (rank, -overlap, -score, normative, unit.evidence_unit_id)


def _is_core(unit: EvidenceUnit, core_keys: frozenset[tuple[str, str]]) -> bool:
    return unit_is_policy(unit) or unit.key() in core_keys


def _near_duplicate(candidate: EvidenceUnit, packed: tuple[EvidenceUnit, ...], threshold: float) -> bool:
    """Same-chunk overlap or same-section copies only. Parent/child is not a duplicate."""
    for existing in packed:
        if existing.chunk_id == candidate.chunk_id:
            a, b = existing.span, candidate.span
            if not (a.end <= b.start or b.end <= a.start):
                return True
        if existing.key() == candidate.key() and jaccard(existing.text, candidate.text) >= threshold:
            return True
    return False


def _fits(used: int, unit: EvidenceUnit, max_chars: int) -> bool:
    return used + unit.packed_char_count <= max_chars


def pack_units(
    units: tuple[EvidenceUnit, ...],
    *,
    max_chars: int,
    config: PackingConfig,
    applicable_criterion_ids: tuple[str, ...],
    criterion_queries: dict[str, str],
    core_keys: frozenset[tuple[str, str]],
    criterion_order: tuple[str, ...],
    strategy: str,
) -> PackedEvidence:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if strategy != NAIVE:
        units = mark_redundant_parents(units, config)
    packed: list[EvidenceUnit] = []
    packed_ids: set[str] = set()
    reasons: dict[str, str] = {}
    used = 0

    def add(unit: EvidenceUnit, *, force_core: bool = False) -> bool:
        nonlocal used
        if unit.evidence_unit_id in packed_ids:
            return False
        if _near_duplicate(unit, tuple(packed), config.near_duplicate_jaccard):
            reasons[unit.evidence_unit_id] = "near-duplicate"
            packed_ids.add(unit.evidence_unit_id)
            return False
        if force_core or _fits(used, unit, max_chars):
            packed.append(unit)
            packed_ids.add(unit.evidence_unit_id)
            used += unit.packed_char_count
            return True
        reasons[unit.evidence_unit_id] = "budget eviction"
        return False

    # 1. Universal / core policy.
    for unit in units:
        if _is_core(unit, core_keys):
            add(unit, force_core=True)

    if strategy == NAIVE:
        for unit in units:
            if unit.evidence_unit_id in packed_ids:
                continue
            add(unit)
        evicted = tuple(u for u in units if u.evidence_unit_id not in {p.evidence_unit_id for p in packed})
        evict_reasons = tuple(
            (u.evidence_unit_id, reasons.get(u.evidence_unit_id, "budget eviction"))
            for u in evicted
        )
        return PackedEvidence(
            strategy=strategy,
            max_chars=max_chars,
            packed=tuple(packed),
            evicted=evicted,
            eviction_reasons=evict_reasons,
            used_chars=used,
        )

    # 2. Breadth across active criteria (registry order).
    remaining = [u for u in units if u.evidence_unit_id not in packed_ids]
    covered: set[str] = set()
    for cid in criterion_order:
        if cid not in applicable_criterion_ids:
            continue
        candidates = [
            u
            for u in remaining
            if cid in u.criterion_ids and not u.deprioritized_parent
        ]
        if not candidates:
            candidates = [u for u in remaining if cid in u.criterion_ids]
        if not candidates:
            continue
        if cid in config.ratc_covered_criteria:
            normative = [u for u in candidates if u.guidance_role == "normative"]
            if normative:
                candidates = normative
        chosen = min(candidates, key=lambda u: _strength(u, criterion_id=cid, queries=criterion_queries))
        if add(chosen):
            covered.add(cid)
        remaining = [u for u in remaining if u.evidence_unit_id not in packed_ids]

    # 3. Remaining supporting evidence: non-parent-redundant first, then rest.
    def remainder_key(unit: EvidenceUnit) -> tuple:
        cid = unit.criterion_ids[0] if unit.criterion_ids else None
        prefer_normative = 0
        if cid in config.ratc_covered_criteria and unit.guidance_role != "normative":
            prefer_normative = 1
        st = _strength(unit, criterion_id=cid, queries=criterion_queries)
        return (
            1 if unit.deprioritized_parent else 0,
            prefer_normative,
            st[0],
            st[1],
            unit.packed_char_count,
            st[2],
            unit.evidence_unit_id,
        )

    for unit in sorted(remaining, key=remainder_key):
        if unit.evidence_unit_id in packed_ids:
            continue
        if unit.deprioritized_parent:
            reasons.setdefault(unit.evidence_unit_id, "redundant-parent policy")
        add(unit)

    packed_id_set = {p.evidence_unit_id for p in packed}
    evicted = tuple(u for u in units if u.evidence_unit_id not in packed_id_set)
    evict_reasons = []
    for unit in evicted:
        reason = reasons.get(unit.evidence_unit_id)
        if reason is None:
            reason = "criterion allocation" if unit.criterion_ids else "budget eviction"
        if unit.deprioritized_parent and reason == "budget eviction":
            reason = "redundant-parent policy"
        evict_reasons.append((unit.evidence_unit_id, reason))
    return PackedEvidence(
        strategy=strategy,
        max_chars=max_chars,
        packed=tuple(packed),
        evicted=evicted,
        eviction_reasons=tuple(evict_reasons),
        used_chars=used,
    )


def pack_acquired(
    items: tuple[EvidenceItem, ...],
    *,
    strategy: str,
    max_chars: int,
    config: PackingConfig,
    applicable_criterion_ids: tuple[str, ...],
    criterion_queries: dict[str, str],
    core_keys: frozenset[tuple[str, str]],
    criterion_order: tuple[str, ...],
    chunks: tuple[Chunk, ...] = (),
) -> PackedEvidence:
    if strategy not in {NAIVE, WHOLE, UNITS}:
        raise ValueError(f"unknown packing strategy {strategy!r}")
    chunks_by_id = {c.chunk_id: c for c in chunks}
    extract = strategy == UNITS
    units = items_to_units(
        items, extract=extract, config=config, chunks_by_id=chunks_by_id
    )
    return pack_units(
        units,
        max_chars=max_chars,
        config=config,
        applicable_criterion_ids=applicable_criterion_ids,
        criterion_queries=criterion_queries,
        core_keys=core_keys,
        criterion_order=criterion_order,
        strategy=NAIVE if strategy == NAIVE else strategy,
    )
