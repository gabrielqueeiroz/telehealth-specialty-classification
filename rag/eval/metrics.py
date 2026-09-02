"""Recall@k and MRR over section-level gold labels."""

from __future__ import annotations

from dataclasses import dataclass

from rag.eval.gold import GoldQuery
from rag.retrieve.types import RetrievalHit


@dataclass(frozen=True)
class QueryMetrics:
    query_id: str
    category: str
    first_primary_rank: int | None
    hit_primary_at: dict[int, bool]
    hit_any_at: dict[int, bool]
    mrr_primary: float
    mrr_any: float


def _hit_keys(hits: tuple[RetrievalHit, ...], k: int) -> list[tuple[str, str]]:
    return [(h.document_id, h.section_path) for h in hits[:k]]


def first_rank(hits: tuple[RetrievalHit, ...], keys: frozenset[tuple[str, str]]) -> int | None:
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        pair = (hit.document_id, hit.section_path)
        if pair in seen:
            continue
        seen.add(pair)
        if pair in keys:
            return hit.rank
    return None


def score_query(query: GoldQuery, hits: tuple[RetrievalHit, ...], ks: tuple[int, ...]) -> QueryMetrics:
    primary = query.keys(primary_only=True)
    any_rel = query.keys(primary_only=False)
    primary_rank = first_rank(hits, primary)
    any_rank = first_rank(hits, any_rel)
    hit_primary = {}
    hit_any = {}
    for k in ks:
        retrieved = set(_hit_keys(hits, k))
        hit_primary[k] = bool(primary & retrieved)
        hit_any[k] = bool(any_rel & retrieved)
    return QueryMetrics(
        query_id=query.query_id,
        category=query.category,
        first_primary_rank=primary_rank,
        hit_primary_at=hit_primary,
        hit_any_at=hit_any,
        mrr_primary=(1.0 / primary_rank) if primary_rank else 0.0,
        mrr_any=(1.0 / any_rank) if any_rank else 0.0,
    )


def aggregate(rows: tuple[QueryMetrics, ...], ks: tuple[int, ...]) -> dict:
    n = len(rows) or 1
    out: dict = {"n": len(rows)}
    for k in ks:
        out[f"recall@{k}_primary"] = sum(r.hit_primary_at[k] for r in rows) / n
        out[f"recall@{k}_any"] = sum(r.hit_any_at[k] for r in rows) / n
    out["mrr_primary"] = sum(r.mrr_primary for r in rows) / n
    out["mrr_any"] = sum(r.mrr_any for r in rows) / n
    return out
