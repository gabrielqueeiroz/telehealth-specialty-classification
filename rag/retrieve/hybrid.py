"""Reciprocal Rank Fusion of lexical and E5 rankings.

Fuses ranks, not raw cosine scores. Does not pre-filter by ``guidance_role``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from rag.chunk.types import Chunk
from rag.embed.encoder import Encoder
from rag.retrieve.lexical import LexicalIndex, lexical_retrieve
from rag.retrieve.search import retrieve
from rag.retrieve.types import RetrieveConfig, RetrievalHit

RRF_K_DEFAULT = 60
CANDIDATE_DEPTH_DEFAULT = 20
SENSITIVITY_RRF_K = (20, 60, 100)


def rrf_contribution(rank: int, *, rrf_k: int) -> float:
    """``1 / (k + rank)`` with 1-based rank."""
    if rank < 1:
        raise ValueError("RRF ranks must be 1-based (rank >= 1)")
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")
    return 1.0 / (rrf_k + rank)


def _best_by_id(hits: tuple[RetrievalHit, ...]) -> dict[str, RetrievalHit]:
    best: dict[str, RetrievalHit] = {}
    for hit in hits:
        previous = best.get(hit.chunk_id)
        if previous is None or hit.rank < previous.rank:
            best[hit.chunk_id] = hit
    return best


def fuse_hits(
    *,
    lexical: tuple[RetrievalHit, ...] = (),
    e5: tuple[RetrievalHit, ...] = (),
    rrf_k: int = RRF_K_DEFAULT,
    top_k: int = 5,
) -> tuple[RetrievalHit, ...]:
    """Fuse two ranked lists with RRF. Missing lists simply contribute nothing."""
    lex_map = _best_by_id(lexical)
    e5_map = _best_by_id(e5)
    chunk_ids = set(lex_map) | set(e5_map)
    fused: list[RetrievalHit] = []
    for chunk_id in chunk_ids:
        lex_hit = lex_map.get(chunk_id)
        e5_hit = e5_map.get(chunk_id)
        base = lex_hit or e5_hit
        assert base is not None
        score = 0.0
        if lex_hit is not None:
            score += rrf_contribution(lex_hit.rank, rrf_k=rrf_k)
        if e5_hit is not None:
            score += rrf_contribution(e5_hit.rank, rrf_k=rrf_k)
        fused.append(
            replace(
                base,
                rank=0,
                score=score,
                lexical_rank=None if lex_hit is None else lex_hit.rank,
                lexical_score=None if lex_hit is None else lex_hit.score,
                e5_rank=None if e5_hit is None else e5_hit.rank,
                e5_score=None if e5_hit is None else e5_hit.score,
            )
        )
    fused.sort(key=lambda hit: (-hit.score, hit.chunk_id))
    return tuple(
        replace(hit, rank=rank) for rank, hit in enumerate(fused[:top_k], start=1)
    )


def _pool_config(config: RetrieveConfig) -> RetrieveConfig:
    return RetrieveConfig(
        top_k=config.candidate_depth,
        front_matter_penalty=config.front_matter_penalty,
        front_matter_section=config.front_matter_section,
        rrf_k=config.rrf_k,
        candidate_depth=config.candidate_depth,
    )


def hybrid_retrieve(
    query: str,
    *,
    lexical_index: LexicalIndex,
    encoder: Encoder,
    vectors: np.ndarray,
    chunks: tuple[Chunk, ...],
    config: RetrieveConfig | None = None,
) -> tuple[RetrievalHit, ...]:
    """Retrieve independently from lexical and E5, then RRF-fuse the pools."""
    cfg = config or RetrieveConfig()
    pool = _pool_config(cfg)
    lexical_hits = lexical_retrieve(query, lexical_index, config=pool)
    e5_hits = retrieve(
        query,
        encoder=encoder,
        vectors=vectors,
        chunks=chunks,
        config=pool,
    )
    return fuse_hits(
        lexical=lexical_hits,
        e5=e5_hits,
        rrf_k=cfg.rrf_k,
        top_k=cfg.top_k,
    )
