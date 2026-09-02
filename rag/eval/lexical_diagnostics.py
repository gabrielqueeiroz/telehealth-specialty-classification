"""Inspect frozen lexical misses without changing TF-IDF or gold labels."""

from __future__ import annotations

from rag.chunk.types import Chunk
from rag.eval.gold import GoldQuery
from rag.retrieve.lexical import tokenize
from rag.retrieve.types import RetrievalHit

KNOWN_LEXICAL_MISS_IDS = (
    "ratc-pergunta-principal",
    "sol-formato-sincrono",
    "tel-fluxo",
)


def _chunks_for_primary(query: GoldQuery, chunks: tuple[Chunk, ...]) -> list[Chunk]:
    keys = query.keys(primary_only=True)
    return [c for c in chunks if (c.document_id, c.section_path) in keys]


def diagnose_lexical_miss(
    query: GoldQuery,
    *,
    chunks: tuple[Chunk, ...],
    lexical_hits: tuple[RetrievalHit, ...],
) -> dict:
    expected = _chunks_for_primary(query, chunks)
    q_tokens = set(tokenize(query.query))
    expected_tokens: set[str] = set()
    heading_tokens: set[str] = set()
    body_tokens: set[str] = set()
    for chunk in expected:
        heading_tokens.update(tokenize(f"{chunk.title} {chunk.section_path}"))
        body_tokens.update(tokenize(chunk.text))
        expected_tokens.update(heading_tokens | body_tokens)
    overlap_expected = sorted(q_tokens & expected_tokens)
    overlap_heading = sorted(q_tokens & heading_tokens)
    overlap_body = sorted(q_tokens & body_tokens)
    missing_from_expected = sorted(q_tokens - expected_tokens)
    top3 = [
        {
            "rank": h.rank,
            "score": round(h.score, 4),
            "section_path": h.section_path,
            "guidance_role": h.guidance_role,
            "query_token_overlap": sorted(q_tokens & set(tokenize(h.section_path + " " + h.text))),
        }
        for h in lexical_hits[:3]
    ]
    likely = "other"
    if query.review:
        likely = "gold-label weakness / figure-only source evidence"
    elif overlap_expected and any(
        h.document_id == expected[0].document_id for h in lexical_hits[:3] if expected
    ):
        likely = "competing sibling section"
    elif not overlap_expected:
        likely = "vocabulary mismatch"
    elif overlap_heading and not overlap_body:
        likely = "heading/body distribution"
    elif expected and max(c.char_count for c in expected) < 200:
        likely = "insufficient source text"
    return {
        "query_id": query.query_id,
        "query": query.query,
        "review_label": query.review,
        "query_tokens": sorted(q_tokens),
        "overlap_with_expected": overlap_expected,
        "overlap_heading": overlap_heading,
        "overlap_body": overlap_body,
        "query_tokens_absent_from_expected": missing_from_expected,
        "expected_char_counts": [c.char_count for c in expected],
        "expected_sections": [c.section_path for c in expected],
        "lexical_top3": top3,
        "likely_cause": likely,
    }
