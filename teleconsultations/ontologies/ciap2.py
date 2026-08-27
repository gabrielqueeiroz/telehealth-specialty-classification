"""CIAP-2 a partir de ciap2_data.json (CodeSystem FHIR, ~686 conceitos)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_ciap2_index(path: Path) -> dict[str, Any]:
    """
    Retorna {
      "codes": set[str] códigos oficiais (ex.: A03, D01),
      "code_to_display": dict[str, str]
    }
    """
    with open(path, encoding="utf-8") as f:
        bundle = json.load(f)
    concepts = bundle.get("concept") or []
    code_to_display: dict[str, str] = {}
    for c in concepts:
        code = (c.get("code") or "").strip()
        if not code:
            continue
        code_to_display[code] = (c.get("display") or "").strip()
    return {"codes": set(code_to_display.keys()), "code_to_display": code_to_display}
