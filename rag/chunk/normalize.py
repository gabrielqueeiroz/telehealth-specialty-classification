"""Conservative, independently testable text normalization."""

from __future__ import annotations

import re

_LINE_ENDINGS = re.compile(r"\r\n|\r")
# Line-break hyphenation of a single word (lowercase both sides).
_SOFT_HYPHEN = re.compile(r"([a-zà-ÿáéíóúâêôãõç])-\n([a-zà-ÿáéíóúâêôãõç])")
# Compound kept with hyphen; only drop the newline.
_HARD_HYPHEN_BREAK = re.compile(
    r"([A-Za-zÀ-ÿÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç])-\n([A-Za-zÀ-ÿÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç])"
)
_MULTI_SPACE = re.compile(r"[ \t]+")
_MULTI_BLANK = re.compile(r"\n{3,}")


def normalize_line_endings(text: str) -> str:
    return _LINE_ENDINGS.sub("\n", text)


def join_linebreak_hyphens(text: str) -> str:
    """Join PDF wrap hyphens when clearly a broken word; keep real compounds."""

    def _soft(match: re.Match[str]) -> str:
        return match.group(1) + match.group(2)

    text = _SOFT_HYPHEN.sub(_soft, text)
    return _HARD_HYPHEN_BREAK.sub(r"\1-\2", text)


def normalize_whitespace(text: str) -> str:
    text = normalize_line_endings(text)
    text = _MULTI_SPACE.sub(" ", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def normalize_page_text(text: str) -> str:
    """Line endings, safe dehyphenation, then whitespace. Does not rewrite wording."""
    text = normalize_line_endings(text)
    text = join_linebreak_hyphens(text)
    return normalize_whitespace(text)
