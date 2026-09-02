"""Parsed official-document representation (no chunking in this phase)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedPage:
    """One PDF page. Headings are reserved for later structure-aware chunking."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    """Deterministic extract bound to registry provenance."""

    document_id: str
    source_url: str
    title: str
    authority: str
    jurisdiction: str
    guidance_role: str | None
    publication_date: str | None
    artifact_path: str
    sha256: str
    pages: tuple[ParsedPage, ...]
    extraction_engine: str
    warnings: tuple[str, ...]
