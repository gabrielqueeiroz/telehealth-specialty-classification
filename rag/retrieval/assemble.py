"""Deterministic two-track evidence assembly (no score addition, no LLM)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunk.types import Chunk
from rag.eval.request_query import RequestFields, build_request_query
from rag.retrieve.lexical import LexicalIndex, lexical_retrieve
from rag.retrieve.types import RetrievalHit, RetrieveConfig
from rag.retrieval.applicability import applicable_criteria
from rag.retrieval.budget import apply_budget
from rag.retrieval.evidence import (
    ORIGIN_POLICY,
    ORIGIN_REQUEST,
    EvidenceItem,
    criterion_origin,
    evidence_from_chunk,
    evidence_from_hit,
    merge_evidence,
)
from rag.retrieval.schema import CriteriaRegistry, UniversalPolicy
from rag.retrieval.signals import RequestSignals, observe_request

VARIANTS = ("A", "B", "C")


@dataclass(frozen=True)
class AssemblyResult:
    variant: str
    query_text: str
    signals: RequestSignals
    applicable_criterion_ids: tuple[str, ...]
    track_a_hits: tuple[RetrievalHit, ...]
    before_budget: tuple[EvidenceItem, ...]
    after_budget: tuple[EvidenceItem, ...]
    evicted: tuple[EvidenceItem, ...]
    max_evidence_chars: int


def core_policy_keys(policies: tuple[UniversalPolicy, ...]) -> frozenset[tuple[str, str]]:
    return frozenset((row.document_id, row.section_path) for row in policies)


def load_universal_policy_items(
    chunks: tuple[Chunk, ...],
    policies: tuple[UniversalPolicy, ...],
) -> tuple[EvidenceItem, ...]:
    grouped: dict[tuple[str, str], list[Chunk]] = {}
    for chunk in chunks:
        grouped.setdefault((chunk.document_id, chunk.section_path), []).append(chunk)
    items: list[EvidenceItem] = []
    for policy in policies:
        for chunk in grouped.get((policy.document_id, policy.section_path), ()):
            items.append(evidence_from_chunk(chunk, origins=(ORIGIN_POLICY,)))
    return tuple(items)


class _Accumulator:
    def __init__(self) -> None:
        self.order: list[str] = []
        self.items: dict[str, EvidenceItem] = {}

    def add(self, item: EvidenceItem) -> None:
        existing = self.items.get(item.chunk_id)
        if existing is None:
            self.items[item.chunk_id] = item
            self.order.append(item.chunk_id)
            return
        self.items[item.chunk_id] = merge_evidence(existing, item)

    def as_tuple(self) -> tuple[EvidenceItem, ...]:
        return tuple(self.items[chunk_id] for chunk_id in self.order)


def assemble_acquired_evidence(
    fields: RequestFields,
    *,
    index: LexicalIndex,
    chunks: tuple[Chunk, ...],
    registry: CriteriaRegistry,
    empty_policy: str = "explicit",
) -> AssemblyResult:
    """Track A + Track B + universal policy, deduplicated, no packing.

    This is the shared acquired set for packing experiments. Retrieval is
    unchanged from assembly variant C.
    """
    query_text = build_request_query(fields, empty_policy=empty_policy)
    signals = observe_request(fields)
    acc = _Accumulator()
    for item in load_universal_policy_items(chunks, registry.universal_policy):
        acc.add(item)
    applicable = applicable_criteria(registry.criteria, signals)
    track_b_config = RetrieveConfig(top_k=registry.track_b_top_k)
    for criterion in applicable:
        hits = lexical_retrieve(criterion.query, index, config=track_b_config)
        origin = criterion_origin(criterion.criterion_id)
        for hit in hits:
            acc.add(evidence_from_hit(hit, origin=origin))
    track_a_config = RetrieveConfig(top_k=registry.track_a_top_k)
    track_a_hits = lexical_retrieve(query_text, index, config=track_a_config)
    for hit in track_a_hits:
        acc.add(evidence_from_hit(hit, origin=ORIGIN_REQUEST))
    before = acc.as_tuple()
    return AssemblyResult(
        variant="acquired",
        query_text=query_text,
        signals=signals,
        applicable_criterion_ids=tuple(row.criterion_id for row in applicable),
        track_a_hits=track_a_hits,
        before_budget=before,
        after_budget=before,
        evicted=(),
        max_evidence_chars=0,
    )


def assemble_evidence(
    fields: RequestFields,
    *,
    index: LexicalIndex,
    chunks: tuple[Chunk, ...],
    registry: CriteriaRegistry,
    variant: str,
    max_evidence_chars: int | None = None,
    empty_policy: str = "explicit",
) -> AssemblyResult:
    if variant not in VARIANTS:
        raise ValueError(f"unknown assembly variant {variant!r}")
    budget = max_evidence_chars if max_evidence_chars is not None else registry.default_max_evidence_chars
    query_text = build_request_query(fields, empty_policy=empty_policy)
    signals = observe_request(fields)
    acc = _Accumulator()

    if variant == "C":
        for item in load_universal_policy_items(chunks, registry.universal_policy):
            acc.add(item)

    applicable: tuple = ()
    if variant in {"B", "C"}:
        applicable = applicable_criteria(registry.criteria, signals)
        track_b_config = RetrieveConfig(top_k=registry.track_b_top_k)
        for criterion in applicable:
            hits = lexical_retrieve(criterion.query, index, config=track_b_config)
            origin = criterion_origin(criterion.criterion_id)
            for hit in hits:
                acc.add(evidence_from_hit(hit, origin=origin))

    track_a_config = RetrieveConfig(top_k=registry.track_a_top_k)
    track_a_hits = lexical_retrieve(query_text, index, config=track_a_config)
    if variant in VARIANTS:
        for hit in track_a_hits:
            acc.add(evidence_from_hit(hit, origin=ORIGIN_REQUEST))

    before = acc.as_tuple()
    after, evicted = apply_budget(
        before,
        max_chars=budget,
        core_keys=core_policy_keys(registry.universal_policy),
    )
    return AssemblyResult(
        variant=variant,
        query_text=query_text,
        signals=signals,
        applicable_criterion_ids=tuple(row.criterion_id for row in applicable),
        track_a_hits=track_a_hits,
        before_budget=before,
        after_budget=after,
        evicted=evicted,
        max_evidence_chars=budget,
    )
