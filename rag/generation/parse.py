"""Parse model text into a JSON object without repairing substance."""

from __future__ import annotations

import json
from typing import Any

from teleconsultations.slm_benchmark_specialty_prompt import extract_json_object

PARSE_VALID = "valid"
PARSE_RECOVERED = "syntactically_recoverable"
PARSE_MALFORMED = "malformed"

SUCCESS_EXACT = "exact_valid"
SUCCESS_RECOVERED = "recovered_valid"
SUCCESS_INVALID = "invalid"


def is_exact_json_object(content: str) -> bool:
    """True iff stripped payload is exactly one JSON object (no fences/prose)."""
    stripped = str(content or "").strip()
    if not stripped:
        return False
    if stripped[0] != "{" or stripped[-1] != "}":
        return False
    try:
        obj = json.loads(stripped)
    except Exception:
        return False
    return isinstance(obj, dict)


def parse_generation_content(content: str) -> tuple[str, dict[str, Any] | None]:
    """Return parse status and object.

    ``valid``: the entire stripped payload is one JSON object.
    ``syntactically_recoverable``: a JSON object was extracted from surrounding text.
    ``malformed``: no usable object.
    """
    raw = str(content or "").strip()
    if not raw:
        return PARSE_MALFORMED, None
    if is_exact_json_object(raw):
        return PARSE_VALID, json.loads(raw)
    ok, obj = extract_json_object(raw)
    if not ok or not isinstance(obj, dict):
        return PARSE_MALFORMED, None
    return PARSE_RECOVERED, obj


def success_class(*, parse_status: str, validity: str) -> str:
    if validity == "strict" and parse_status == PARSE_VALID:
        return SUCCESS_EXACT
    if validity == "strict" and parse_status == PARSE_RECOVERED:
        return SUCCESS_RECOVERED
    return SUCCESS_INVALID
