"""Heuristic failure tags for missed primary targets at top-3."""

from __future__ import annotations

from rag.eval.gold import GoldQuery
from rag.retrieve.types import RetrievalHit

CATEGORIES = (
    "lexical/semantic mismatch",
    "chunk too broad",
    "chunk too short",
    "heading/context issue",
    "competing similar section",
    "front-matter interference",
    "gold-label ambiguity",
    "other",
)


def classify_failure(query: GoldQuery, hits: tuple[RetrievalHit, ...]) -> str:
    top3 = hits[:3]
    sections = [h.section for h in top3]
    paths = [h.section_path for h in top3]
    if any(s == "front-matter" for s in sections):
        return "front-matter interference"
    if query.review:
        return "gold-label ambiguity"
    primary_docs = {t.document_id for t in query.primary()}
    if any(h.document_id in primary_docs for h in top3):
        return "competing similar section"
    if any("INTRODUÇÃO" in p or "TELERREGULAÇÃO" == p for p in paths):
        return "chunk too broad"
    if any(h.char_count < 200 for h in top3):
        return "chunk too short"
    q = query.query.lower()
    blob = " ".join(h.text.lower() for h in top3)
    overlap = sum(1 for w in q.split() if len(w) > 4 and w in blob)
    if overlap == 0:
        return "lexical/semantic mismatch"
    return "other"
