"""Concatenate page texts while retaining character → page mapping."""

from __future__ import annotations

from rag.chunk.types import PageText


def join_pages(pages: tuple[PageText, ...]) -> tuple[str, tuple[int, ...]]:
    """Return (text, page_at) where page_at[i] is the page of text[i]."""
    if not pages:
        return "", ()
    pieces: list[str] = []
    page_at: list[int] = []
    for i, page in enumerate(pages):
        if i:
            pieces.append("\n")
            page_at.append(page.page_number)
        pieces.append(page.text)
        page_at.extend([page.page_number] * len(page.text))
    return "".join(pieces), tuple(page_at)


def span_pages(page_at: tuple[int, ...], start: int, end: int) -> tuple[int, int]:
    if start >= end or not page_at:
        raise ValueError("empty span has no page provenance")
    end = min(end, len(page_at))
    start = max(0, start)
    if start >= end:
        raise ValueError("empty span has no page provenance")
    region = page_at[start:end]
    return min(region), max(region)
