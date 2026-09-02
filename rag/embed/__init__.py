"""Local embedding helpers."""

from rag.embed.config import EMBEDDING_DIM, INDEX_ID, MODEL_ID, MODEL_REVISION
from rag.embed.text import QUERY_PREFIX, PASSAGE_PREFIX, TEMPLATE_ID, build_passage_text, build_query_text

__all__ = [
    "EMBEDDING_DIM",
    "INDEX_ID",
    "MODEL_ID",
    "MODEL_REVISION",
    "PASSAGE_PREFIX",
    "QUERY_PREFIX",
    "TEMPLATE_ID",
    "build_passage_text",
    "build_query_text",
]
