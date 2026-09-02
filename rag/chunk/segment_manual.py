"""Numbered-heading segmentation for the 2013 Telessaúde manuals."""

from __future__ import annotations

import re
import unicodedata

from rag.chunk.textmap import join_pages, span_pages
from rag.chunk.types import PageText, Section

# Primary structure: 2.1, 2.1.1, 3.3 — not footnote "1 Agentes..." or GRADE "1 A".
_DOTTED = re.compile(r"^(\d+\.\d+(?:\.\d+)*)\s+(\S.{1,89}?)\s*$")
# Optional top-level "2 MONTAGEM DA SOLICITAÇÃO" / "2 TELERREGULAÇÃO".
_CHAPTER_NUMBERED = re.compile(
    r"^(\d+)\s+([A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-ZÁÉÍÓÚÂÊÔÃÕÇ /–\-]{5,70})$"
)
_CHAPTER_CAPS = re.compile(
    r"^([A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-ZÁÉÍÓÚÂÊÔÃÕÇ /–\-]{6,70})$"
)
_TOC_DOTS = re.compile(r"\.{3,}")
_COVER_TITLES = frozenset(
    {
        "MANUAL DE TELESSAUDE",
        "PROTOCOLO DE SOLICITACAO",
        "PROTOCOLO DE SOLICITACAO DE TELECONSULTORIAS",
        "PROTOCOLO DE TELERREGULACAO",
        "PROTOCOLO DE TELERREGULACAO DE TELECONSULTORIAS",
        "DE TELECONSULTORIAS",
        "PARA ATENCAO BASICA / ATENCAO PRIMARIA A SAUDE",
        "TELECONSULTORIAS",
        "MINISTERIO DA SAUDE",
        "UNIVERSIDADE FEDERAL DO RIO GRANDE DO SUL",
        "SUMARIO",
    }
)
_MIN_ALLCAPS_BODY = 50


def segment_numbered_manual(pages: tuple[PageText, ...]) -> tuple[Section, ...]:
    text, page_at = join_pages(pages)
    if not text.strip():
        return ()
    lines = text.split("\n")
    marks: list[tuple[int, str | None, str]] = []
    offset = 0
    for line in lines:
        heading = _classify_heading(line.strip())
        if heading is not None:
            marks.append((offset, heading[0], heading[1]))
        offset += len(line) + 1
    marks = _drop_heading_only_allcaps(marks, text)
    if not marks:
        page_start, page_end = span_pages(page_at, 0, len(text))
        return (
            Section(
                section="front-matter",
                section_path="front-matter",
                text=text.strip(),
                page_start=page_start,
                page_end=page_end,
            ),
        )
    if marks[0][0] > 0:
        marks.insert(0, (0, None, "front-matter"))
    sections: list[Section] = []
    stack: list[tuple[str, str]] = []
    for i, (start, number, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        path, label = _path_for(stack, number, title)
        if _heading_only(body, label, title):
            continue
        page_start, page_end = span_pages(page_at, start, min(end, len(page_at)))
        sections.append(
            Section(
                section=label,
                section_path=path,
                text=body,
                page_start=page_start,
                page_end=page_end,
                atomic=False,
            )
        )
    return tuple(sections)


def _classify_heading(raw: str) -> tuple[str | None, str] | None:
    if not raw or _TOC_DOTS.search(raw):
        return None
    dotted = _DOTTED.match(raw)
    if dotted:
        number, title = dotted.group(1), dotted.group(2).strip()
        title = re.sub(r"\s+\d+$", "", title).strip()
        if len(title) < 3 or title in {"A", "B", "C"}:
            return None
        if title.endswith("-"):
            return None
        return number, title
    numbered_caps = _CHAPTER_NUMBERED.match(raw)
    if numbered_caps and _plausible_caps(numbered_caps.group(2)):
        return numbered_caps.group(1), numbered_caps.group(2).strip()
    caps = _CHAPTER_CAPS.match(raw)
    if caps and _plausible_caps(caps.group(1)):
        return None, caps.group(1).strip()
    return None


def _ascii_fold(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("ascii")
        .upper()
    )


def _plausible_caps(title: str) -> bool:
    folded = re.sub(r"\s+", " ", _ascii_fold(title)).strip()
    if folded in _COVER_TITLES:
        return False
    words = title.split()
    if sum(1 for word in words if len(word) == 1) >= 2:
        return False
    if any(len(re.sub(r"[^A-Za-zÀ-ÿÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç]", "", w)) > 16 for w in words):
        return False
    return True


def _drop_heading_only_allcaps(
    marks: list[tuple[int, str | None, str]], text: str
) -> list[tuple[int, str | None, str]]:
    """Keep numbered headings; drop ALLCAPS marks that have almost no body."""
    kept: list[tuple[int, str | None, str]] = []
    for i, (start, number, title) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        next_number = marks[i + 1][1] if i + 1 < len(marks) else None
        parent_of_dotted = number is None and next_number is not None and "." in next_number
        if number is not None or parent_of_dotted or (end - start) >= _MIN_ALLCAPS_BODY:
            kept.append((start, number, title))
    return kept


def _heading_only(body: str, label: str, title: str) -> bool:
    compact = re.sub(r"\s+", " ", body.strip())
    return compact in {label, title} or compact == f"{label} {title}".strip()


def _path_for(
    stack: list[tuple[str, str]],
    number: str | None,
    title: str,
) -> tuple[str, str]:
    if number is None:
        stack.clear()
        stack.append(("", title))
        return title, title
    depth = number.count(".") + 1
    while stack and _stack_depth(stack[-1][0]) >= depth:
        stack.pop()
    label = f"{number} {title}"
    stack.append((number, title))
    path = " > ".join((f"{num} {lab}" if num else lab) for num, lab in stack)
    return path, label


def _stack_depth(number: str) -> int:
    if not number:
        return 1
    return number.count(".") + 1
