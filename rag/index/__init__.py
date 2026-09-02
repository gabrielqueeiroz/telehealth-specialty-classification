"""Offline vector index (numpy)."""

from rag.index.build import build_index
from rag.index.store import IndexError, LoadedIndex, load_index

__all__ = ["IndexError", "LoadedIndex", "build_index", "load_index"]
