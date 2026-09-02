"""Prompt-local citation IDs mapped to evidence-unit provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.packing.select import SeparatedContext
from rag.packing.units import EvidenceUnit

_CITATION_TOKEN = re.compile(r"\[((?:E|G)\d+)\]")


@dataclass(frozen=True)
class CitationRecord:
    citation_id: str
    group: str
    evidence_unit_id: str
    chunk_id: str
    document_id: str
    section: str
    section_path: str
    page_start: int
    page_end: int
    source_url: str
    guidance_role: str | None
    char_count: int


@dataclass(frozen=True)
class CitationMap:
    records: tuple[CitationRecord, ...]
    by_id: dict[str, CitationRecord]

    def ids(self) -> frozenset[str]:
        return frozenset(self.by_id)

    def record(self, citation_id: str) -> CitationRecord | None:
        return self.by_id.get(normalize_citation_id(citation_id))


def normalize_citation_id(raw: str) -> str:
    token = str(raw or "").strip().upper()
    token = token.strip("[]")
    return token


def assign_citations(context: SeparatedContext) -> tuple[tuple[tuple[str, EvidenceUnit], ...], CitationMap]:
    labeled: list[tuple[str, EvidenceUnit]] = []
    records: list[CitationRecord] = []
    for index, unit in enumerate(context.assessment_packed, start=1):
        cid = f"E{index}"
        labeled.append((cid, unit))
        records.append(_record(cid, "assessment", unit))
    for index, unit in enumerate(context.generation_policy, start=1):
        cid = f"G{index}"
        labeled.append((cid, unit))
        records.append(_record(cid, "generation_policy", unit))
    mapping = CitationMap(
        records=tuple(records),
        by_id={row.citation_id: row for row in records},
    )
    return tuple(labeled), mapping


def extract_cited_ids(text: str) -> tuple[str, ...]:
    found = []
    for match in _CITATION_TOKEN.finditer(text or ""):
        token = match.group(1).upper()
        if token not in found:
            found.append(token)
    return tuple(found)


def citation_map_from_public(rows: list[dict]) -> CitationMap:
    records = []
    for row in rows:
        records.append(
            CitationRecord(
                citation_id=str(row["citation_id"]),
                group=str(row.get("group") or "assessment"),
                evidence_unit_id=str(row.get("evidence_unit_id") or ""),
                chunk_id=str(row.get("chunk_id") or ""),
                document_id=str(row.get("document_id") or ""),
                section=str(row.get("section") or ""),
                section_path=str(row.get("section_path") or ""),
                page_start=int(row.get("page_start") or 0),
                page_end=int(row.get("page_end") or 0),
                source_url=str(row.get("source_url") or ""),
                guidance_role=row.get("guidance_role"),
                char_count=int(row.get("char_count") or 0),
            )
        )
    mapping = CitationMap(
        records=tuple(records),
        by_id={row.citation_id: row for row in records},
    )
    return mapping


def mapping_public(mapping: CitationMap) -> list[dict]:
    return [
        {
            "citation_id": row.citation_id,
            "group": row.group,
            "evidence_unit_id": row.evidence_unit_id,
            "chunk_id": row.chunk_id,
            "document_id": row.document_id,
            "section": row.section,
            "section_path": row.section_path,
            "page_start": row.page_start,
            "page_end": row.page_end,
            "source_url": row.source_url,
            "guidance_role": row.guidance_role,
            "char_count": row.char_count,
        }
        for row in mapping.records
    ]


def _record(citation_id: str, group: str, unit: EvidenceUnit) -> CitationRecord:
    return CitationRecord(
        citation_id=citation_id,
        group=group,
        evidence_unit_id=unit.evidence_unit_id,
        chunk_id=unit.chunk_id,
        document_id=unit.document_id,
        section=unit.section,
        section_path=unit.section_path,
        page_start=unit.page_start,
        page_end=unit.page_end,
        source_url=unit.source_url,
        guidance_role=unit.guidance_role,
        char_count=unit.packed_char_count,
    )
