"""Orchestrate parse → filter → normalize → segment → chunk."""

from __future__ import annotations

from pathlib import Path

from rag.acquire import artifact_relpath
from rag.chunk.assemble import chunks_from_sections
from rag.chunk.config import ChunkingConfig, DEFAULT_CONFIG
from rag.chunk.filters import (
    RATC_DOCUMENT_ID,
    filter_ratc_span,
    skip_empty_pages,
    skip_graphic_pages,
)
from rag.chunk.headers import strip_pages
from rag.chunk.normalize import normalize_page_text
from rag.chunk.segment_manual import segment_numbered_manual
from rag.chunk.segment_ratc import segment_ratc
from rag.chunk.types import ChunkingError, ChunkingResult, PageText
from rag.parsing import parse_pdf
from rag.sources.schema import SourceDocument
from rag.sources.validation import load_registry


def chunk_document(
    document_id: str,
    *,
    repo_root: str | Path | None = None,
    config: ChunkingConfig = DEFAULT_CONFIG,
) -> ChunkingResult:
    root = Path(repo_root) if repo_root is not None else _repo_root()
    registry = load_registry()
    document = registry.get(document_id)
    if document is None:
        raise ChunkingError(f"unknown document_id {document_id!r}")
    if not document.eligible_for_acquisition:
        raise ChunkingError(f"document {document_id!r} is not eligible")
    artifact = root / artifact_relpath(document_id)
    if not artifact.is_file():
        raise ChunkingError(
            f"no acquired PDF at {artifact.as_posix()}; run rag.acquire first"
        )
    parsed = parse_pdf(artifact, document)
    return chunk_pages(parsed.pages, document, config=config)


def chunk_pages(
    raw_pages: tuple,
    document: SourceDocument,
    *,
    config: ChunkingConfig = DEFAULT_CONFIG,
) -> ChunkingResult:
    source_pages = len(raw_pages)
    pages = tuple(
        PageText(page.page_number, page.text) for page in raw_pages
    )
    pages, skipped_empty = skip_empty_pages(pages, config)
    pages = tuple(
        PageText(page.page_number, normalize_page_text(page.text))
        for page in pages
        if page.text.strip()
    )
    kind = "dou" if document.document_id == RATC_DOCUMENT_ID else "manual"
    pages = strip_pages(pages, kind=kind)
    pages, skipped_after = skip_empty_pages(pages, config)
    skipped_graphic: tuple[int, ...] = ()
    if document.document_id != RATC_DOCUMENT_ID:
        pages, skipped_graphic = skip_graphic_pages(pages)
        if skipped_graphic:
            warnings_graphic = (
                f"skipped figure-only pages {list(skipped_graphic)}"
            )
        else:
            warnings_graphic = None
    else:
        warnings_graphic = None
    skipped = tuple(sorted(set(skipped_empty + skipped_after + skipped_graphic)))
    warnings: list[str] = []
    if warnings_graphic:
        warnings.append(warnings_graphic)
    if document.document_id == RATC_DOCUMENT_ID:
        pages = filter_ratc_span(pages)
        warnings.append("applied RATC DOU span filter (10.341 through Anexo I)")
    pages, skipped_span = skip_empty_pages(pages, config)
    skipped = tuple(sorted(set(skipped + skipped_span)))

    if document.document_id == RATC_DOCUMENT_ID:
        sections = segment_ratc(pages)
    else:
        sections = segment_numbered_manual(pages)

    chunks = chunks_from_sections(sections, document, config)
    return ChunkingResult(
        document_id=document.document_id,
        source_pages=source_pages,
        meaningful_pages=len(pages),
        empty_pages_skipped=skipped,
        sections=sections,
        chunks=chunks,
        config_id=config.config_id,
        warnings=tuple(warnings),
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
