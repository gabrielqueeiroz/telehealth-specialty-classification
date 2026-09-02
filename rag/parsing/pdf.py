"""Deterministic PDF text extraction with pypdf.

Limitations (this phase):
- No OCR. Scanned/image-only pages may yield empty text.
- No layout reconstruction; heading/section paths are not inferred yet.
- Chunking is out of scope.
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError, PdfStreamError

from rag.acquire import sha256_file
from rag.parsing.model import ParsedDocument, ParsedPage
from rag.sources.schema import SourceDocument


class ParseError(ValueError):
    """PDF could not be opened or is not a usable extract source."""


def parse_pdf(
    artifact_path: str | Path,
    document: SourceDocument,
) -> ParsedDocument:
    """Extract per-page text and attach registry provenance.

    Does not log page text. Callers must not print PHI; official PDFs are
    public, but this function still returns text only to the caller.
    """
    path = Path(artifact_path)
    if not path.is_file():
        raise ParseError(f"artifact not found: {path}")
    try:
        reader = PdfReader(str(path))
    except (OSError, PdfReadError, PdfStreamError, ValueError) as exc:
        raise ParseError(f"pypdf failed to open {path.name}: {exc}") from exc

    if reader.is_encrypted:
        raise ParseError(f"{path.name} is encrypted; refusing to parse")

    pages: list[ParsedPage] = []
    warnings: list[str] = []
    empty_pages = 0
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").replace("\x00", "")
        if not text.strip():
            empty_pages += 1
        pages.append(ParsedPage(page_number=index, text=text))

    if not pages:
        warnings.append("PDF has zero pages")
    if empty_pages:
        warnings.append(
            f"{empty_pages} page(s) produced no extractable text "
            "(no OCR in this phase)"
        )

    return ParsedDocument(
        document_id=document.document_id,
        source_url=document.source_url,
        title=document.title,
        authority=document.authority,
        jurisdiction=document.jurisdiction,
        guidance_role=document.guidance_role,
        publication_date=document.publication_date,
        artifact_path=path.as_posix(),
        sha256=sha256_file(path),
        pages=tuple(pages),
        extraction_engine="pypdf",
        warnings=tuple(warnings),
    )
