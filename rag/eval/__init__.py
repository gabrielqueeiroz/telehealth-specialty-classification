"""Retrieval gold set and evaluation (no generation)."""

from rag.eval.gold import GoldSet, load_gold
from rag.eval.metrics import aggregate, score_query

__all__ = ["GoldSet", "aggregate", "load_gold", "score_query"]
