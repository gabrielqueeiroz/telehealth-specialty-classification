"""Turn structural sections into size-bounded chunks."""

from __future__ import annotations

import re

from rag.chunk.config import ChunkingConfig, DEFAULT_CONFIG
from rag.chunk.ids import make_chunk_id
from rag.chunk.types import Chunk, Section
from rag.sources.schema import SourceDocument

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def chunks_from_sections(
    sections: tuple[Section, ...],
    document: SourceDocument,
    config: ChunkingConfig = DEFAULT_CONFIG,
) -> tuple[Chunk, ...]:
    out: list[Chunk] = []
    for section in sections:
        pieces, atomic_flags = _split_section(section, config)
        split_count = len(pieces)
        for index, (text, atomic) in enumerate(zip(pieces, atomic_flags)):
            exceeds = atomic and len(text) > config.hard_max_chars
            chunk_id = make_chunk_id(
                document_id=document.document_id,
                section_path=section.section_path,
                split_index=index,
                text=text,
                config_id=config.config_id,
            )
            out.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document.document_id,
                    guidance_role=document.guidance_role,
                    title=document.title,
                    authority=document.authority,
                    jurisdiction=document.jurisdiction,
                    source_url=document.source_url,
                    publication_date=document.publication_date,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    section=section.section,
                    section_path=section.section_path,
                    text=text,
                    char_count=len(text),
                    split_index=index,
                    split_count=split_count,
                    exceeds_max_atomic=exceeds,
                    config_id=config.config_id,
                )
            )
    return tuple(out)


def _split_section(
    section: Section, config: ChunkingConfig
) -> tuple[list[str], list[bool]]:
    text = section.text.strip()
    if not text:
        return [], []
    if section.atomic:
        return [text], [True]
    if len(text) <= config.target_max_chars:
        return [text], [False]
    units = _units(text, section.section, config)
    pieces = _pack(units, section.section, config)
    if not pieces:
        return [text], [False]
    return pieces, [False] * len(pieces)


def _units(text: str, heading: str, config: ChunkingConfig) -> list[str]:
    paragraphs = [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]
    paragraphs = _keep_heading_with_body(paragraphs, heading)
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= config.hard_max_chars:
            units.append(para)
        else:
            units.extend(_split_long_unit(para, config.hard_max_chars))
    return units


def _keep_heading_with_body(paragraphs: list[str], heading: str) -> list[str]:
    """Never flush a heading as its own chunk away from the text it governs."""
    if len(paragraphs) < 2 or not heading:
        return paragraphs
    first = paragraphs[0].strip()
    first_line = first.split("\n", 1)[0].strip()
    if first == heading or first_line == heading:
        return [first + "\n\n" + paragraphs[1], *paragraphs[2:]]
    return paragraphs


def _split_long_unit(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [s.strip() for s in _SENTENCE.split(text) if s.strip()]
    packed = _pack_strings(sentences, max_chars, sep=" ")
    out: list[str] = []
    for piece in packed:
        if len(piece) <= max_chars:
            out.append(piece)
        else:
            out.extend(_split_words(piece, max_chars))
    return out or [text]


def _split_words(text: str, max_chars: int) -> list[str]:
    words = [w for w in text.split(" ") if w]
    packed = _pack_strings(words, max_chars, sep=" ")
    out: list[str] = []
    for piece in packed:
        if len(piece) <= max_chars:
            out.append(piece)
            continue
        remainder = piece
        while remainder:
            out.append(remainder[:max_chars])
            remainder = remainder[max_chars:]
    return out or [text]


def _pack_strings(parts: list[str], max_chars: int, *, sep: str) -> list[str]:
    if not parts:
        return []
    pieces: list[str] = []
    buf: list[str] = []
    size = 0
    sep_len = len(sep)
    for part in parts:
        extra = len(part) + (sep_len if buf else 0)
        if buf and size + extra > max_chars:
            pieces.append(sep.join(buf))
            buf = [part]
            size = len(part)
            continue
        buf.append(part)
        size += extra
    if buf:
        pieces.append(sep.join(buf))
    return pieces


def _pack(units: list[str], heading: str, config: ChunkingConfig) -> list[str]:
    pieces: list[str] = []
    buf: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal buf, size
        if not buf:
            return
        pieces.append("\n\n".join(buf))
        buf = []
        size = 0

    for unit in units:
        extra = len(unit) + (2 if buf else 0)
        if buf and size + extra > config.hard_max_chars:
            flush()
            if config.overlap_chars > 0 and pieces:
                tail = pieces[-1][-config.overlap_chars :]
                candidate = tail + "\n\n" + unit
                if len(candidate) <= config.hard_max_chars:
                    buf = [tail, unit]
                    size = len(candidate)
                    if size >= config.target_max_chars and _not_heading_only(
                        buf, heading
                    ):
                        flush()
                    continue
            buf = [unit]
            size = len(unit)
            continue
        buf.append(unit)
        size += extra
        if size >= config.target_max_chars and _not_heading_only(buf, heading):
            flush()
    flush()
    return pieces


def _not_heading_only(buf: list[str], heading: str) -> bool:
    return not (len(buf) == 1 and buf[0].strip() == heading)
