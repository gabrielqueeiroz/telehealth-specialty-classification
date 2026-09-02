"""Structure-aware chunking (no embeddings / retrieval)."""

from rag.chunk.config import DEFAULT_CONFIG, ChunkingConfig
from rag.chunk.pipeline import chunk_document, chunk_pages
from rag.chunk.persist import load_parsed_chunks, write_chunks
from rag.chunk.types import Chunk, ChunkingError, ChunkingResult, Section

__all__ = [
    "Chunk",
    "ChunkingConfig",
    "ChunkingError",
    "ChunkingResult",
    "DEFAULT_CONFIG",
    "Section",
    "chunk_document",
    "chunk_pages",
    "load_parsed_chunks",
    "write_chunks",
]
