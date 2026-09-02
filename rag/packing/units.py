"""Packing-level evidence units. Distinct from chunk_v1 retrieval hits."""

from __future__ import annotations

from dataclasses import dataclass

from rag.retrieval.evidence import (
    ORIGIN_POLICY,
    EvidenceItem,
    LexicalProvenance,
    criterion_id_from_origin,
)


@dataclass(frozen=True)
class SpanProvenance:
    start: int
    end: int
    governing_prefix: str


@dataclass(frozen=True)
class EvidenceUnit:
    evidence_unit_id: str
    chunk_id: str
    document_id: str
    title: str
    section: str
    section_path: str
    page_start: int
    page_end: int
    guidance_role: str | None
    publication_date: str | None
    source_url: str
    text: str
    char_count: int
    origins: tuple[str, ...]
    criterion_ids: tuple[str, ...]
    lexical: tuple[LexicalProvenance, ...]
    span: SpanProvenance
    whole_chunk: bool
    deprioritized_parent: bool = False

    def key(self) -> tuple[str, str]:
        return (self.document_id, self.section_path)

    @property
    def packed_text(self) -> str:
        prefix = self.span.governing_prefix
        if prefix and prefix not in self.text:
            return f"{prefix}\n{self.text}"
        return self.text

    @property
    def packed_char_count(self) -> int:
        return len(self.packed_text)

    def has_origin(self, origin: str) -> bool:
        return origin in self.origins


def make_unit_id(chunk_id: str, start: int, end: int) -> str:
    return f"{chunk_id}:{start:05d}-{end:05d}"


def criterion_ids_from_origins(origins: tuple[str, ...]) -> tuple[str, ...]:
    ids = []
    for origin in origins:
        cid = criterion_id_from_origin(origin)
        if cid:
            ids.append(cid)
    return tuple(dict.fromkeys(ids))


def unit_from_item(
    item: EvidenceItem,
    *,
    start: int,
    end: int,
    text: str,
    governing_prefix: str = "",
    source_url: str = "",
    whole_chunk: bool,
    deprioritized_parent: bool = False,
) -> EvidenceUnit:
    if text not in item.text:
        raise ValueError("evidence unit text must be a substring of the source chunk")
    if governing_prefix and governing_prefix not in item.text:
        raise ValueError("governing_prefix must be a substring of the source chunk")
    return EvidenceUnit(
        evidence_unit_id=make_unit_id(item.chunk_id, start, end),
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        title=item.title,
        section=item.section,
        section_path=item.section_path,
        page_start=item.page_start,
        page_end=item.page_end,
        guidance_role=item.guidance_role,
        publication_date=item.publication_date,
        source_url=source_url,
        text=text,
        char_count=len(text),
        origins=item.origins,
        criterion_ids=criterion_ids_from_origins(item.origins),
        lexical=item.lexical,
        span=SpanProvenance(start=start, end=end, governing_prefix=governing_prefix),
        whole_chunk=whole_chunk,
        deprioritized_parent=deprioritized_parent,
    )


def whole_chunk_unit(item: EvidenceItem, *, source_url: str = "") -> EvidenceUnit:
    return unit_from_item(
        item,
        start=0,
        end=len(item.text),
        text=item.text,
        governing_prefix="",
        source_url=source_url,
        whole_chunk=True,
    )


def unit_is_policy(unit: EvidenceUnit) -> bool:
    return ORIGIN_POLICY in unit.origins
