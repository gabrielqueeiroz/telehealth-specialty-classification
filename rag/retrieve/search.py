"""Semantic retrieval over a loaded L2-normalized matrix (inner product = cosine)."""

from __future__ import annotations

import numpy as np

from rag.chunk.types import Chunk
from rag.embed.encoder import Encoder
from rag.embed.text import build_query_text
from rag.retrieve.types import RetrieveConfig, RetrievalHit, hit_from_chunk


def retrieve_from_vectors(
    query_vector: np.ndarray,
    vectors: np.ndarray,
    chunks: tuple[Chunk, ...],
    *,
    config: RetrieveConfig | None = None,
) -> tuple[RetrievalHit, ...]:
    cfg = config or RetrieveConfig()
    if query_vector.ndim == 2:
        query_vector = query_vector[0]
    scores = vectors @ query_vector.astype(np.float32)
    adjusted = scores.copy()
    for i, chunk in enumerate(chunks):
        if chunk.section == cfg.front_matter_section:
            adjusted[i] = scores[i] - cfg.front_matter_penalty
    order = sorted(
        range(len(chunks)),
        key=lambda i: (-float(adjusted[i]), chunks[i].chunk_id),
    )
    hits: list[RetrievalHit] = []
    for rank, index in enumerate(order[: cfg.top_k], start=1):
        hits.append(
            hit_from_chunk(
                chunks[index],
                rank=rank,
                score=float(adjusted[index]),
            )
        )
    return tuple(hits)


def retrieve(
    query: str,
    *,
    encoder: Encoder,
    vectors: np.ndarray,
    chunks: tuple[Chunk, ...],
    config: RetrieveConfig | None = None,
) -> tuple[RetrievalHit, ...]:
    """Dense retrieve. Does not pre-filter by guidance_role."""
    qvec = encoder.encode([build_query_text(query)])
    return retrieve_from_vectors(qvec, vectors, chunks, config=config)
