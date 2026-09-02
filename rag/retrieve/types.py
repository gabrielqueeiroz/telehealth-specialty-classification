"""Offline retrieval types."""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunk.types import Chunk


@dataclass(frozen=True)
class RetrievalHit:
    rank: int
    score: float
    chunk_id: str
    document_id: str
    guidance_role: str | None
    publication_date: str | None
    title: str
    section: str
    section_path: str
    page_start: int
    page_end: int
    text: str
    char_count: int
    lexical_rank: int | None = None
    lexical_score: float | None = None
    e5_rank: int | None = None
    e5_score: float | None = None


@dataclass(frozen=True)
class RetrieveConfig:
    top_k: int = 5
    front_matter_penalty: float = 0.08
    front_matter_section: str = "front-matter"
    rrf_k: int = 60
    candidate_depth: int = 20


def hit_from_chunk(
    chunk: Chunk,
    *,
    rank: int,
    score: float,
    lexical_rank: int | None = None,
    lexical_score: float | None = None,
    e5_rank: int | None = None,
    e5_score: float | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        rank=rank,
        score=score,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        guidance_role=chunk.guidance_role,
        publication_date=chunk.publication_date,
        title=chunk.title,
        section=chunk.section,
        section_path=chunk.section_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        text=chunk.text,
        char_count=chunk.char_count,
        lexical_rank=lexical_rank,
        lexical_score=lexical_score,
        e5_rank=e5_rank,
        e5_score=e5_score,
    )
