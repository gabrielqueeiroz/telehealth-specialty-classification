"""Parse llama.cpp specialty JSON responses.

Source of behavior (Phase 1 copy; research scripts intentionally untouched):
- `scripts/eval_specialty_base_gguf_holdout.py::_predict`
- `scripts/eval_specialty_base_gguf_holdout.py::_extract_label`
- `scripts/eval_specialty_base_gguf_holdout.py::_norm_label`

Faithful semantics for valid JSON envelopes. Deviation for serving:
when the upstream content is not a usable JSON object with a `specialty`
field, research maps that to the string ``Sem sugestao``. The API instead
raises ``MalformedSpecialtyOutputError`` so infrastructure/unusable
responses are not silently presented as clinical abstention.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from teleconsultations.slm_benchmark_specialty_prompt import (
    coerce_specialty_field,
    extract_json_object,
    is_json_abstention_value,
    strip_specialty_output,
)

RESEARCH_FALLBACK_LABEL = "Sem sugestao"


class MalformedSpecialtyOutputError(Exception):
    """Upstream content is not a usable specialty JSON object."""


@dataclass(frozen=True)
class ParsedSpecialty:
    """Result after applying research-compatible label policy."""

    specialty: str | None
    abstained: bool


def _norm_label(s: str) -> str:
    t = unicodedata.normalize("NFKD", s)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.lower().strip()
    t = re.sub(r"[\s\t\r\n]+", " ", t)
    t = re.sub(r"[^a-z0-9à-ÿ ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _extract_label(generated: str, known_labels: set[str]) -> str:
    """Mirror of eval_specialty_base_gguf_holdout._extract_label."""
    txt = strip_specialty_output(generated)
    by_norm = {_norm_label(lbl): lbl for lbl in known_labels}
    sorted_labels = sorted(known_labels, key=lambda x: len(_norm_label(x)), reverse=True)
    for clean in reversed([ln.strip() for ln in txt.splitlines() if ln.strip()]):
        clean = clean.strip(" .,:;\"'`-")
        c_norm = _norm_label(clean)
        if c_norm in by_norm:
            return by_norm[c_norm]
        for raw_lbl in sorted_labels:
            if _norm_label(raw_lbl) in c_norm or c_norm in _norm_label(raw_lbl):
                return raw_lbl
    return RESEARCH_FALLBACK_LABEL


def parse_specialty_content(content: str, known_labels: set[str]) -> ParsedSpecialty:
    """Parse model content into API specialty / abstention.

    - ``{"specialty": ""}`` → abstained
    - exact or fuzzy-matched label → specialty
    - fuzzy failure (research ``Sem sugestao``) → abstained
    - missing/unusable JSON → ``MalformedSpecialtyOutputError``
    """
    ok, obj = extract_json_object(content)
    if not (ok and isinstance(obj, dict) and "specialty" in obj):
        raise MalformedSpecialtyOutputError("missing usable JSON specialty object")

    val = coerce_specialty_field(obj["specialty"])
    if is_json_abstention_value(val) or val == "":
        return ParsedSpecialty(specialty=None, abstained=True)

    if val in known_labels:
        return ParsedSpecialty(specialty=val, abstained=False)

    matched = _extract_label(val, known_labels)
    if matched == RESEARCH_FALLBACK_LABEL:
        return ParsedSpecialty(specialty=None, abstained=True)
    return ParsedSpecialty(specialty=matched, abstained=False)
