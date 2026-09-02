"""Observable request-structure signals. No clinical inference."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rag.eval.request_query import REQUEST_FIELDS, RequestFields, is_empty

_NUMBERED_ITEM = re.compile(r"(?:^|[\s;])\d+\s*[\)\.\-]")


def fold_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def numbered_item_count(text: str) -> int:
    return len(_NUMBERED_ITEM.findall(text))


@dataclass(frozen=True)
class RequestSignals:
    empty_fields: tuple[str, ...]
    non_empty_fields: tuple[str, ...]
    doubts_chars: int
    question_mark_count: int
    numbered_item_count: int
    folded_field_text: str

    def field_empty(self, name: str) -> bool:
        return name in self.empty_fields

    def empty_count(self, fields: tuple[str, ...]) -> int:
        wanted = set(fields)
        return sum(1 for name in self.empty_fields if name in wanted)


def observe_request(fields: RequestFields) -> RequestSignals:
    empty: list[str] = []
    filled: list[str] = []
    parts: list[str] = []
    for name in REQUEST_FIELDS:
        value = fields.value(name)
        if is_empty(value):
            empty.append(name)
        else:
            filled.append(name)
            parts.append(value)
    doubts = fields.value("doubts")
    return RequestSignals(
        empty_fields=tuple(empty),
        non_empty_fields=tuple(filled),
        doubts_chars=len(doubts),
        question_mark_count=doubts.count("?"),
        numbered_item_count=numbered_item_count(doubts),
        folded_field_text=fold_text("\n".join(parts)),
    )
