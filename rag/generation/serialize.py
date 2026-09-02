"""Frozen evidence-unit prompt serialization.

Serialization is presentation only. Packed text, citation IDs, and the
external E# / G# provenance map are unchanged. Not a gold lookup.
"""

from __future__ import annotations

from rag.packing.tokens import TokenCounter, count_tokens
from rag.packing.units import EvidenceUnit

SERIALIZATION_V3_FULL = "v3_full"
SERIALIZATION_V3_COMPACT = "v3_compact"
SERIALIZATIONS = frozenset({SERIALIZATION_V3_FULL, SERIALIZATION_V3_COMPACT})

# Placeholder ID used when costing a unit before E# assignment.
# E1 vs E18 digit variance is covered by the frozen safety margin.
COST_PLACEHOLDER_ID = "E00"

# Joiner used between evidence blocks in the v3 user prompt.
UNIT_SEPARATOR = "\n\n"

# Frozen short ids for compact provenance. Unknown documents keep document_id.
DOCUMENT_SHORT_IDS = {
    "gm-ms-portaria-10341-2026-ratc": "RATC",
    "ms-ufrgs-manual-telessaude-solicitacao-2013": "SOL-2013",
    "ms-ufrgs-manual-telessaude-telerregulacao-2013": "TEL-2013",
}


def document_short_id(document_id: str) -> str:
    return DOCUMENT_SHORT_IDS.get(document_id, document_id)


def serialize_unit(citation_id: str, unit: EvidenceUnit, serialization: str) -> str:
    """Render one evidence unit exactly as it will appear in the user prompt."""
    if serialization not in SERIALIZATIONS:
        raise ValueError(f"unsupported evidence serialization {serialization!r}")
    if serialization == SERIALIZATION_V3_COMPACT:
        short = document_short_id(unit.document_id)
        return f"[{citation_id}] {short} | {unit.section}\n{unit.packed_text}"
    role = unit.guidance_role or "unspecified"
    return (
        f"[{citation_id}]\n"
        f"Source: {unit.title}\n"
        f"Section: {unit.section}\n"
        f"Guidance role: {role}\n"
        f"Text:\n{unit.packed_text}"
    )


def serialize_unit_header(citation_id: str, unit: EvidenceUnit, serialization: str) -> str:
    """Label/metadata prefix without the evidence text (for overhead reporting)."""
    if serialization == SERIALIZATION_V3_COMPACT:
        short = document_short_id(unit.document_id)
        return f"[{citation_id}] {short} | {unit.section}\n"
    role = unit.guidance_role or "unspecified"
    return (
        f"[{citation_id}]\n"
        f"Source: {unit.title}\n"
        f"Section: {unit.section}\n"
        f"Guidance role: {role}\n"
        f"Text:\n"
    )


def join_serialized(blocks: list[str]) -> str:
    return UNIT_SEPARATOR.join(blocks)


def unit_token_cost(
    unit: EvidenceUnit,
    *,
    counter: TokenCounter,
    serialization: str,
    citation_id: str = COST_PLACEHOLDER_ID,
) -> int:
    """Hard selector cost: serialized unit plus trailing separator. Never truncates."""
    rendered = serialize_unit(citation_id, unit, serialization) + UNIT_SEPARATOR
    n = count_tokens(rendered, counter)
    if n is None:
        raise ValueError("token counter required for token-aware selection")
    return max(1, int(n))


def make_unit_cost_fn(counter: TokenCounter, serialization: str):
    cache: dict[str, int] = {}

    def cost_fn(unit: EvidenceUnit) -> int:
        key = unit.evidence_unit_id
        cached = cache.get(key)
        if cached is None:
            cached = unit_token_cost(unit, counter=counter, serialization=serialization)
            cache[key] = cached
        return cached

    return cost_fn


def unit_token_breakdown(
    unit: EvidenceUnit,
    *,
    counter: TokenCounter,
    serialization: str,
    citation_id: str,
) -> dict:
    packed = unit.packed_text
    header = serialize_unit_header(citation_id, unit, serialization)
    rendered = serialize_unit(citation_id, unit, serialization)
    raw = count_tokens(packed, counter)
    meta = count_tokens(header, counter)
    total = count_tokens(rendered, counter)
    return {
        "citation_id": citation_id,
        "evidence_unit_id": unit.evidence_unit_id,
        "serialization": serialization,
        "raw_text_tokens": raw,
        "metadata_tokens": meta,
        "rendered_unit_tokens": total,
        "selector_cost_tokens": unit_token_cost(
            unit, counter=counter, serialization=serialization, citation_id=citation_id
        ),
    }
