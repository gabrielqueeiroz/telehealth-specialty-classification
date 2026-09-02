"""Deterministic running-header / footer stripping. Does not rewrite body wording."""

from __future__ import annotations

import re

from rag.chunk.types import PageText

_ICP_BLOCK = re.compile(
    r"Documento assinado digitalmente conforme MP n[ºo°].*?ICP-Brasil\.\s*"
    r"Este documento pode ser verificado no endere[cç]o eletr[oô]nico\s*"
    r"http://www\.in\.gov\.br/autenticidade\.html, pelo c[oó]digo \d+\s*"
    r"\d+\s*",
    re.IGNORECASE | re.DOTALL,
)
_DOU_BANNER = re.compile(
    r"N[ºo°]\s*50, segunda-feira, 16 de mar[cç]o de 2026\s*"
    r"ISSN\s*1677-7042\s*Se[cç][aã]o\s*1\s*",
    re.IGNORECASE,
)
_MANUAL_INSTITUTION = re.compile(
    r"^Minist[eé]rio da Sa[uú]de\s+\|\s+Universidade Federal do Rio Grande do Sul\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_MANUAL_INSTITUTION_STACKED = re.compile(
    r"^MINIST[EÉ]RIO DA SA[UÚ]DE\s*\nUNIVERSIDADE FEDERAL DO RIO GRANDE DO SUL\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_MANUAL_RUNNING = re.compile(
    r"^\s*Protocolo de Solicita[cç][aã]o a Teleconsultorias\s*$"
    r"|^\s*Protocolo de Telerregula[cç][aã]o\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_MANUAL_PLACE = re.compile(
    r"^Bras[ií]lia\s*[–\-]\s*DF\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_LONE_PAGE_NUM = re.compile(r"^\d{1,3}\s*$", re.MULTILINE)


def strip_running_chrome(text: str, *, kind: str) -> str:
    if kind == "dou":
        text = _ICP_BLOCK.sub("\n", text)
        text = _DOU_BANNER.sub("\n", text)
    elif kind == "manual":
        text = _MANUAL_INSTITUTION.sub("", text)
        text = _MANUAL_INSTITUTION_STACKED.sub("", text)
        text = _MANUAL_RUNNING.sub("", text)
        text = _MANUAL_PLACE.sub("", text)
        text = _LONE_PAGE_NUM.sub("", text)
    return text


def strip_pages(pages: tuple[PageText, ...], *, kind: str) -> tuple[PageText, ...]:
    return tuple(
        PageText(page.page_number, strip_running_chrome(page.text, kind=kind))
        for page in pages
    )
