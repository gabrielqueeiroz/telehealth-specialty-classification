"""Empty-page skip and RATC DOU span filter."""

from __future__ import annotations

import re

from rag.chunk.config import ChunkingConfig, DEFAULT_CONFIG
from rag.chunk.types import ChunkingError, PageText

RATC_DOCUMENT_ID = "gm-ms-portaria-10341-2026-ratc"

# Flexible ordinal mark: Nº / N° / No / N.
_ORD = r"N[ºo°.]?"
RATC_START = re.compile(
    rf"PORTARIA\s+GM/MS\s+{_ORD}\s*10\.341\b",
    re.IGNORECASE,
)
RATC_END_NEXT_PORTARIA = re.compile(
    rf"PORTARIA\s+GM/MS\s+{_ORD}\s*10\.342\b",
    re.IGNORECASE,
)
# RELC is a separate annex after RATC Anexo I, still before 10.342.
RATC_END_ANEXO_II = re.compile(
    r"^ANEXO\s+II\b",
    re.MULTILINE | re.IGNORECASE,
)

UNRELATED_PORTARIA = re.compile(
    rf"PORTARIA\s+GM/MS\s+{_ORD}\s*10\.(339|340|342)\b",
    re.IGNORECASE,
)


def skip_empty_pages(
    pages: tuple[PageText, ...],
    config: ChunkingConfig = DEFAULT_CONFIG,
) -> tuple[tuple[PageText, ...], tuple[int, ...]]:
    kept: list[PageText] = []
    skipped: list[int] = []
    for page in pages:
        if len(page.text.strip()) < config.min_page_chars:
            skipped.append(page.page_number)
            continue
        kept.append(page)
    return tuple(kept), tuple(skipped)


def is_graphic_noise_page(text: str) -> bool:
    """Figure-only pages: diagram labels or ligature-broken figure streams.

    Pages that mix a figure caption with real body prose are kept.
    """
    stripped = text.strip()
    if stripped.count("[") >= 8:
        return True
    long_lines = [line for line in stripped.splitlines() if len(line.strip()) >= 40]
    prose_chars = sum(len(line) for line in long_lines)
    ligatures = stripped.lower().count("/f_")
    if ligatures >= 2 and prose_chars < 500:
        return True
    return False


def skip_graphic_pages(
    pages: tuple[PageText, ...],
) -> tuple[tuple[PageText, ...], tuple[int, ...]]:
    kept: list[PageText] = []
    skipped: list[int] = []
    for page in pages:
        if is_graphic_noise_page(page.text):
            skipped.append(page.page_number)
            continue
        kept.append(page)
    return tuple(kept), tuple(skipped)


def filter_ratc_span(pages: tuple[PageText, ...]) -> tuple[PageText, ...]:
    """Keep Portaria 10.341 through RATC Anexo I; drop other DOU portarias and RELC annex.

    Start: first ``PORTARIA GM/MS Nº 10.341``.
    End: first ``ANEXO II`` if present, else first ``PORTARIA GM/MS Nº 10.342``,
    else end of text. Mentions of RELC *inside* 10.341/Anexo I are kept.
    """
    blob, index = _join(pages)
    start_match = RATC_START.search(blob)
    if start_match is None:
        raise ChunkingError(
            "RATC span start not found (PORTARIA GM/MS Nº 10.341)"
        )
    start = start_match.start()
    end = len(blob)
    anexo_ii = RATC_END_ANEXO_II.search(blob, start + 1)
    next_p = RATC_END_NEXT_PORTARIA.search(blob, start + 1)
    if anexo_ii is not None:
        end = min(end, anexo_ii.start())
    if next_p is not None:
        end = min(end, next_p.start())
    return _slice(pages, index, start, end)


def _join(pages: tuple[PageText, ...]) -> tuple[str, list[tuple[int, int, int]]]:
    sep = "\n"
    parts: list[str] = []
    index: list[tuple[int, int, int]] = []
    pos = 0
    for i, page in enumerate(pages):
        if i:
            pos += len(sep)
        start = pos
        pos += len(page.text)
        index.append((start, pos, page.page_number))
        parts.append(page.text)
    return sep.join(parts), index


def _slice(
    pages: tuple[PageText, ...],
    index: list[tuple[int, int, int]],
    start: int,
    end: int,
) -> tuple[PageText, ...]:
    by_number = {page.page_number: page for page in pages}
    out: list[PageText] = []
    for a, b, page_number in index:
        lo = max(a, start)
        hi = min(b, end)
        if lo >= hi:
            continue
        local = by_number[page_number].text
        out.append(
            PageText(
                page_number=page_number,
                text=local[lo - a : hi - a],
            )
        )
    if not out:
        raise ChunkingError("RATC span filter produced no text")
    return tuple(out)
