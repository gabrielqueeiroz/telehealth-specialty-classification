"""Deterministic packing-time splits of retrieved chunks. Not a corpus rechunk."""

from __future__ import annotations

import re

from rag.packing.units import EvidenceUnit, unit_from_item, whole_chunk_unit
from rag.retrieval.evidence import EvidenceItem

# RATC Anexo I Art. 2º is one information-model list (I–IV, with II a–f).
# Splitting a–f from "relato do caso clínico" would change meaning.
_ATOMIC_SECTION_MARKERS = (
    "ANEXO I (RATC) > Art. 2º",
)

_ROMAN_CLAUSE = re.compile(r"(?m)^(?P<num>[IVX]{1,6})\s*[-–—]\s+")
_BLANK = re.compile(r"\n\s*\n")


def is_atomic_information_model(section_path: str) -> bool:
    return any(marker in section_path for marker in _ATOMIC_SECTION_MARKERS)


def _heading_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    span = text[start:end]
    leading = len(span) - len(span.lstrip())
    trailing = len(span) - len(span.rstrip())
    new_start = start + leading
    new_end = end - trailing if trailing else end
    if new_end <= new_start:
        return start, end
    return new_start, new_end


def _roman_spans(text: str) -> list[tuple[int, int]] | None:
    starts = [m.start() for m in _ROMAN_CLAUSE.finditer(text)]
    if len(starts) < 2:
        return None
    spans: list[tuple[int, int]] = []
    first_end = starts[1]
    spans.append(_trim_span(text, 0, first_end))
    for i, pos in enumerate(starts[1:], start=1):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        spans.append(_trim_span(text, pos, end))
    return spans


def _paragraph_spans(text: str, *, min_chars: int) -> list[tuple[int, int]] | None:
    parts: list[tuple[int, int]] = []
    cursor = 0
    for match in _BLANK.finditer(text):
        parts.append((cursor, match.start()))
        cursor = match.end()
    parts.append((cursor, len(text)))
    trimmed = [_trim_span(text, a, b) for a, b in parts]
    substantial = [(a, b) for a, b in trimmed if (b - a) >= min_chars]
    if len(substantial) < 2:
        return None
    return substantial


def extract_units(
    item: EvidenceItem,
    *,
    source_url: str = "",
    min_paragraph_chars: int = 80,
) -> tuple[EvidenceUnit, ...]:
    """Split a retrieved chunk along list/paragraph boundaries, or keep it whole.

    Unit ``text`` is always a contiguous substring of the source chunk.
    A governing heading already present in the chunk may be copied as
    ``governing_prefix`` so later clauses remain interpretable. That prefix is
    not new wording.
    """
    if is_atomic_information_model(item.section_path):
        return (whole_chunk_unit(item, source_url=source_url),)
    spans = _roman_spans(item.text) or _paragraph_spans(
        item.text, min_chars=min_paragraph_chars
    )
    if not spans or len(spans) == 1:
        return (whole_chunk_unit(item, source_url=source_url),)
    heading = _heading_line(item.text)
    units: list[EvidenceUnit] = []
    for start, end in spans:
        snippet = item.text[start:end]
        prefix = ""
        if heading and heading not in snippet:
            prefix = heading
        units.append(
            unit_from_item(
                item,
                start=start,
                end=end,
                text=snippet,
                governing_prefix=prefix,
                source_url=source_url,
                whole_chunk=False,
            )
        )
    return tuple(units)
