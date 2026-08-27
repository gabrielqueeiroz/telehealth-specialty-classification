"""
CID-10 (ICD-10): validação e índice opcional a partir de `cid10_data.json`.

Sem esse ficheiro, o pipeline usa códigos **observados** no texto (formato
válido) e vectorização a partir do vocabulário do dataset.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Com subcódigo: K42.0, C44.3, B96.81
ICD10_DOTTED = re.compile(
    r"\b([A-TV-Z][0-9]{2}\.[0-9]{1,4})\b",
    re.IGNORECASE,
)
# Categoria de 3 caracteres (H25) — colide com CIAP: filtrar com conjunto CIAP
ICD10_BARE3 = re.compile(
    r"\b([A-TV-Z][0-9]{2})(?![0-9.])\b",
    re.IGNORECASE,
)
# Notação compacta: M545 → M54.5, H250 → H25.0
ICD10_COMPACT = re.compile(
    r"\b([A-TV-Z][0-9]{2})([0-9]{1,2})\b",
    re.IGNORECASE,
)


def validate_cid10_code(code: str) -> bool:
    code = code.strip().upper()
    return re.fullmatch(r"([A-TV-Z][0-9]{2}(?:\.[0-9]{1,4})?)", code) is not None


def load_optional_cid10_index(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    code_to_display: dict[str, str] = {}
    if isinstance(raw, list):
        for c in raw:
            code = str(c.get("code", "")).strip().upper().replace(" ", "")
            if code and validate_cid10_code(code):
                code_to_display[code] = str(c.get("display", "")).strip()
    elif isinstance(raw, dict) and "concept" in raw:
        for c in raw["concept"]:
            code = str(c.get("code", "")).strip().upper().replace(" ", "")
            if code and validate_cid10_code(code):
                code_to_display[code] = str(c.get("display", "")).strip()
    return {"codes": set(code_to_display.keys()), "code_to_display": code_to_display}
