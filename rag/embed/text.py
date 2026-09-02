"""Deterministic embedding-text construction (no IDs, URLs, or hashes)."""

from __future__ import annotations

from rag.chunk.types import Chunk

TEMPLATE_ID = "title_section_body_v1"
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

# Exact template used for every chunk vector:
#   passage: {title}
#   {section_path}
#
#   {body}
#
# Queries: query: {query}


def build_passage_text(chunk: Chunk) -> str:
    body = chunk.text.strip()
    heading = chunk.section_path.strip() or chunk.section.strip()
    title = chunk.title.strip()
    parts = [PASSAGE_PREFIX + title]
    if heading and heading != title:
        parts.append(heading)
    parts.append("")
    parts.append(body)
    return "\n".join(parts).strip() + "\n"


def build_query_text(query: str) -> str:
    return QUERY_PREFIX + " ".join(query.split())
