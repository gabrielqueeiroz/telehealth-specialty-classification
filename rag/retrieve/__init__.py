"""Offline retrieval (no FastAPI, no generation).

Supported strategies: lexical TF-IDF, E5, hybrid RRF.
"""

from rag.retrieve.hybrid import fuse_hits, hybrid_retrieve
from rag.retrieve.lexical import build_lexical_index, lexical_retrieve
from rag.retrieve.search import retrieve, retrieve_from_vectors
from rag.retrieve.types import RetrieveConfig, RetrievalHit

__all__ = [
    "RetrieveConfig",
    "RetrievalHit",
    "build_lexical_index",
    "fuse_hits",
    "hybrid_retrieve",
    "lexical_retrieve",
    "retrieve",
    "retrieve_from_vectors",
]
