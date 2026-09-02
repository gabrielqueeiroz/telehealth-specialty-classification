"""Build the local E5 index from chunk_v1 JSONL."""

from __future__ import annotations

from pathlib import Path

from rag.chunk.config import CONFIG_ID
from rag.chunk.persist import load_parsed_chunks
from rag.embed.config import EmbeddingConfig, INDEX_ID
from rag.embed.encoder import E5Encoder, Encoder
from rag.embed.text import TEMPLATE_ID, build_passage_text
from rag.index.store import IndexError, write_index


CORPUS_IDS = (
    "gm-ms-portaria-10341-2026-ratc",
    "ms-ufrgs-manual-telessaude-solicitacao-2013",
    "ms-ufrgs-manual-telessaude-telerregulacao-2013",
)


def build_index(
    *,
    repo_root: str | Path | None = None,
    encoder: Encoder | None = None,
    config: EmbeddingConfig | None = None,
) -> Path:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        raise IndexError(
            "no chunk_v1 JSONL under rag/parsed/; run python -m rag.chunk --all"
        )
    cfg = config or EmbeddingConfig()
    enc = encoder or E5Encoder(cfg)
    texts = tuple(build_passage_text(chunk) for chunk in chunks)
    vectors = enc.encode(texts)
    if vectors.shape[1] != enc.embedding_dim:
        raise IndexError("encoder embedding_dim does not match vector width")
    return write_index(
        vectors=vectors,
        chunks=chunks,
        model_id=enc.model_id,
        model_revision=enc.model_revision,
        embedding_dim=enc.embedding_dim,
        chunking_config_id=CONFIG_ID,
        template_id=TEMPLATE_ID,
        index_id=cfg.index_id or INDEX_ID,
        repo_root=root,
    )
