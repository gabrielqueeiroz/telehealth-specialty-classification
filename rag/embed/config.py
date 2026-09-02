"""Local multilingual-e5-small settings. Starting values, not tuned optima."""

from __future__ import annotations

from dataclasses import dataclass

# Weights revision recorded from Hugging Face (multilingual-e5-small).
# Index build writes the resolved snapshot id into the manifest as well.
MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
EMBEDDING_DIM = 384
INDEX_ID = "e5_small_v1"


@dataclass(frozen=True)
class EmbeddingConfig:
    model_id: str = MODEL_ID
    model_revision: str = MODEL_REVISION
    embedding_dim: int = EMBEDDING_DIM
    index_id: str = INDEX_ID
    normalize: bool = True
