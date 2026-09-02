"""Section-path parent/child relationships (no gold, no chunk ids)."""

from __future__ import annotations


def is_descendant_path(parent_path: str, child_path: str) -> bool:
    if not parent_path or not child_path or parent_path == child_path:
        return False
    return child_path.startswith(parent_path + " > ")


def descendants_of(
    parent_path: str,
    document_id: str,
    paths: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    return tuple(
        pair
        for pair in paths
        if pair[0] == document_id and is_descendant_path(parent_path, pair[1])
    )
