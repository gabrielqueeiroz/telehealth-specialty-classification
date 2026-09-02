"""Deterministic chunk identifiers (no random UUIDs)."""

from __future__ import annotations

import hashlib


def make_chunk_id(
    *,
    document_id: str,
    section_path: str,
    split_index: int,
    text: str,
    config_id: str,
) -> str:
    payload = "\n".join(
        [
            config_id,
            document_id,
            section_path,
            str(split_index),
            text,
        ]
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
    return f"{document_id}:{split_index:02d}:{digest}"
