"""Small Portaria 10.341 / RATC-annex segmenter. Not a general law parser."""

from __future__ import annotations

import re

from rag.chunk.textmap import join_pages, span_pages
from rag.chunk.types import PageText, Section

_ART = re.compile(
    r"(?=^Art\.\s+\d+[ºo°]?)",
    re.MULTILINE | re.IGNORECASE,
)
_ANEXO_I = re.compile(r"^ANEXO\s+I\b", re.MULTILINE | re.IGNORECASE)
_HAS_LETTERED_LIST = re.compile(r"^\s*[a-f]\)\s", re.MULTILINE | re.IGNORECASE)


def segment_ratc(pages: tuple[PageText, ...]) -> tuple[Section, ...]:
    text, page_at = join_pages(pages)
    if not text.strip():
        return ()
    anexo = _ANEXO_I.search(text)
    anexo_at = anexo.start() if anexo else len(text)
    pre = _sections_from_articles(
        text[:anexo_at],
        page_at,
        offset=0,
        path_prefix="Portaria GM/MS nº 10.341",
    )
    post: list[Section] = []
    if anexo:
        post = _sections_from_articles(
            text[anexo_at:],
            page_at,
            offset=anexo_at,
            path_prefix="Portaria GM/MS nº 10.341 > ANEXO I (RATC)",
        )
    sections = tuple(pre + post)
    if sections:
        return sections
    page_start, page_end = span_pages(page_at, 0, len(text))
    return (
        Section(
            section="Portaria GM/MS nº 10.341",
            section_path="Portaria GM/MS nº 10.341",
            text=text.strip(),
            page_start=page_start,
            page_end=page_end,
            atomic=False,
        ),
    )


def _sections_from_articles(
    block: str,
    page_at: tuple[int, ...],
    *,
    offset: int,
    path_prefix: str,
) -> list[Section]:
    if not block.strip():
        return []
    parts = _ART.split(block)
    out: list[Section] = []
    cursor = 0
    for part in parts:
        if not part.strip():
            cursor += len(part)
            continue
        abs_start = offset + cursor
        abs_end = abs_start + len(part)
        page_start, page_end = span_pages(page_at, abs_start, min(abs_end, len(page_at)))
        heading = _first_line_label(part)
        if heading.lower().startswith("art."):
            section = heading
            path = f"{path_prefix} > {heading}"
            atomic = bool(_HAS_LETTERED_LIST.search(part))
        elif heading.upper().startswith("ANEXO"):
            section = heading
            path = path_prefix
            atomic = False
        else:
            section = "ementa e preâmbulo"
            path = f"{path_prefix} > ementa e preâmbulo"
            atomic = False
        out.append(
            Section(
                section=section,
                section_path=path,
                text=part.strip(),
                page_start=page_start,
                page_end=page_end,
                atomic=atomic,
            )
        )
        cursor += len(part)
    return out


_ART_LABEL = re.compile(r"^(Art\.\s+\d+[ºo°]?)", re.IGNORECASE)


def _first_line_label(part: str) -> str:
    line = part.strip().split("\n", 1)[0].strip()
    art = _ART_LABEL.match(line)
    if art:
        label = art.group(1)
        return re.sub(r"(Art\.\s+\d+)[o°]", r"\1º", label, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", line)[:80]
