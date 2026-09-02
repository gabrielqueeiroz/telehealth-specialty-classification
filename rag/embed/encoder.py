"""Embedding encoders. Production path is local E5; tests inject a fake encoder."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rag.embed.config import EMBEDDING_DIM, MODEL_ID, MODEL_REVISION, EmbeddingConfig


class Encoder(Protocol):
    model_id: str
    model_revision: str
    embedding_dim: int

    def encode(self, texts: tuple[str, ...] | list[str]) -> np.ndarray:
        """Return float32 matrix (n, dim), L2-normalized if the impl normalizes."""


class E5Encoder:
    """Local ``intfloat/multilingual-e5-small``. First load may hit Hugging Face."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        cfg = config or EmbeddingConfig()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - env-specific
            raise ImportError(
                "sentence-transformers is required to build/query the E5 index. "
                "Install with: pip install -r requirements-rag-embeddings.txt"
            ) from exc
        self._model = SentenceTransformer(
            cfg.model_id,
            revision=cfg.model_revision,
        )
        self.model_id = cfg.model_id
        self.model_revision = cfg.model_revision
        self.embedding_dim = int(self._model.get_sentence_embedding_dimension())
        self.normalize = cfg.normalize

    def encode(self, texts: tuple[str, ...] | list[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class MappingEncoder:
    """Deterministic test double: caller supplies already-normalized rows."""

    def __init__(
        self,
        mapping: dict[str, np.ndarray],
        *,
        model_id: str = "fake-encoder",
        model_revision: str = "test",
        embedding_dim: int = 8,
    ) -> None:
        self.mapping = mapping
        self.model_id = model_id
        self.model_revision = model_revision
        self.embedding_dim = embedding_dim

    def encode(self, texts: tuple[str, ...] | list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            if text not in self.mapping:
                raise KeyError(f"no fake vector for text {text[:80]!r}")
            rows.append(np.asarray(self.mapping[text], dtype=np.float32))
        return np.stack(rows, axis=0)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (matrix / norms).astype(np.float32)


# Re-export constants for tests that only check configuration.
__all__ = [
    "EMBEDDING_DIM",
    "E5Encoder",
    "Encoder",
    "MODEL_ID",
    "MODEL_REVISION",
    "MappingEncoder",
    "l2_normalize",
]
