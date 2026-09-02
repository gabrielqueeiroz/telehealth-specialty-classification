"""Assembled evidence items with multi-origin provenance."""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunk.types import Chunk
from rag.retrieve.types import RetrievalHit

ORIGIN_REQUEST = "request_content"
ORIGIN_POLICY = "universal_policy"


def criterion_origin(criterion_id: str) -> str:
    return f"criterion:{criterion_id}"


def is_criterion_origin(origin: str) -> bool:
    return origin.startswith("criterion:")


def criterion_id_from_origin(origin: str) -> str | None:
    if not is_criterion_origin(origin):
        return None
    return origin.split(":", 1)[1]


@dataclass(frozen=True)
class LexicalProvenance:
    origin: str
    rank: int
    score: float


@dataclass(frozen=True)
class EvidenceItem:
    chunk_id: str
    document_id: str
    title: str
    section: str
    section_path: str
    page_start: int
    page_end: int
    guidance_role: str | None
    publication_date: str | None
    text: str
    char_count: int
    origins: tuple[str, ...]
    lexical: tuple[LexicalProvenance, ...]

    def key(self) -> tuple[str, str]:
        return (self.document_id, self.section_path)

    def has_origin(self, origin: str) -> bool:
        return origin in self.origins


def evidence_from_chunk(
    chunk: Chunk,
    *,
    origins: tuple[str, ...],
    lexical: tuple[LexicalProvenance, ...] = (),
) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        title=chunk.title,
        section=chunk.section,
        section_path=chunk.section_path,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        guidance_role=chunk.guidance_role,
        publication_date=chunk.publication_date,
        text=chunk.text,
        char_count=chunk.char_count,
        origins=origins,
        lexical=lexical,
    )


def evidence_from_hit(hit: RetrievalHit, *, origin: str) -> EvidenceItem:
    return EvidenceItem(
        chunk_id=hit.chunk_id,
        document_id=hit.document_id,
        title=hit.title,
        section=hit.section,
        section_path=hit.section_path,
        page_start=hit.page_start,
        page_end=hit.page_end,
        guidance_role=hit.guidance_role,
        publication_date=hit.publication_date,
        text=hit.text,
        char_count=hit.char_count,
        origins=(origin,),
        lexical=(LexicalProvenance(origin=origin, rank=hit.rank, score=hit.score),),
    )


def merge_evidence(existing: EvidenceItem, incoming: EvidenceItem) -> EvidenceItem:
    if existing.chunk_id != incoming.chunk_id:
        raise ValueError("cannot merge different chunk_ids")
    origins = tuple(dict.fromkeys((*existing.origins, *incoming.origins)))
    lexical = existing.lexical + incoming.lexical
    return EvidenceItem(
        chunk_id=existing.chunk_id,
        document_id=existing.document_id,
        title=existing.title,
        section=existing.section,
        section_path=existing.section_path,
        page_start=existing.page_start,
        page_end=existing.page_end,
        guidance_role=existing.guidance_role,
        publication_date=existing.publication_date,
        text=existing.text,
        char_count=existing.char_count,
        origins=origins,
        lexical=lexical,
    )
