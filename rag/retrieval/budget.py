"""Character budget for assembled evidence. Never truncates a chunk mid-text."""

from __future__ import annotations

from rag.retrieval.evidence import ORIGIN_POLICY, EvidenceItem


def is_core_item(
    item: EvidenceItem,
    *,
    core_keys: frozenset[tuple[str, str]],
) -> bool:
    if item.has_origin(ORIGIN_POLICY):
        return True
    return item.key() in core_keys


def apply_budget(
    items: tuple[EvidenceItem, ...],
    *,
    max_chars: int,
    core_keys: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[tuple[EvidenceItem, ...], tuple[EvidenceItem, ...]]:
    """Keep whole chunks only. Core/policy items are never evicted if they fit
    as a group; if they alone exceed the budget they are still kept (a legal
    requirement is not dropped) and non-core items are skipped.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    core: list[EvidenceItem] = []
    rest: list[EvidenceItem] = []
    for item in items:
        if is_core_item(item, core_keys=core_keys):
            core.append(item)
        else:
            rest.append(item)
    kept: list[EvidenceItem] = list(core)
    used = sum(item.char_count for item in kept)
    evicted: list[EvidenceItem] = []
    for item in rest:
        next_used = used + item.char_count
        if next_used > max_chars:
            evicted.append(item)
            continue
        kept.append(item)
        used = next_used
    return tuple(kept), tuple(evicted)
