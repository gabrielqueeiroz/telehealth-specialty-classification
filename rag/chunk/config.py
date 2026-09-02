"""Chunk size defaults. Starting values, not tuned optima.

Character counts are used so chunking has no tokenizer or embedding-model
dependency. They are a conservative fit for a future multilingual-e5 pass
and a 4096-token generation context — not scientific constants.
"""

from __future__ import annotations

from dataclasses import dataclass

CONFIG_ID = "chunk_v1"


@dataclass(frozen=True)
class ChunkingConfig:
    """Character limits for future embedding/generation. Not token counts."""

    config_id: str = CONFIG_ID
    target_min_chars: int = 1200
    target_max_chars: int = 2000
    hard_max_chars: int = 3000
    overlap_chars: int = 120
    min_page_chars: int = 20


DEFAULT_CONFIG = ChunkingConfig()
