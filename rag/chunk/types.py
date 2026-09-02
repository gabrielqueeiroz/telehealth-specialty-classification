"""Chunking data types. Page numbers are never invented."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class Section:
    """One structural unit before size-based splitting."""

    section: str
    section_path: str
    text: str
    page_start: int
    page_end: int
    atomic: bool = False


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    guidance_role: str | None
    title: str
    authority: str
    jurisdiction: str
    source_url: str
    publication_date: str | None
    page_start: int
    page_end: int
    section: str
    section_path: str
    text: str
    char_count: int
    split_index: int
    split_count: int
    exceeds_max_atomic: bool
    config_id: str


@dataclass(frozen=True)
class ChunkingResult:
    document_id: str
    source_pages: int
    meaningful_pages: int
    empty_pages_skipped: tuple[int, ...]
    sections: tuple[Section, ...]
    chunks: tuple[Chunk, ...]
    config_id: str
    warnings: tuple[str, ...] = field(default_factory=tuple)


class ChunkingError(ValueError):
    """Deterministic chunking failed (missing span, missing artifact, …)."""
