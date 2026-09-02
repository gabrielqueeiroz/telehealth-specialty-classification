"""Gitignored numpy index + JSONL metadata. No vector database."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rag.chunk.types import Chunk
from rag.embed.config import INDEX_ID
from rag.embed.text import TEMPLATE_ID

INDEX_DIRNAME = "rag/index"
VECTORS_BASENAME = "vectors.npy"
METADATA_BASENAME = "metadata.jsonl"
MANIFEST_BASENAME = "manifest.json"


class IndexError(ValueError):
    """Index missing, corrupt, or incompatible with current chunks."""


@dataclass(frozen=True)
class LoadedIndex:
    vectors: np.ndarray
    chunks: tuple[Chunk, ...]
    manifest: dict
    path: Path


def index_dir(repo_root: Path, index_id: str = INDEX_ID) -> Path:
    return repo_root / INDEX_DIRNAME / index_id


def chunk_fingerprint(chunks: tuple[Chunk, ...], *, config_id: str, template_id: str) -> str:
    payload = "\n".join(
        [config_id, template_id, *[f"{c.chunk_id}\t{c.config_id}" for c in chunks]]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_index(
    *,
    vectors: np.ndarray,
    chunks: tuple[Chunk, ...],
    model_id: str,
    model_revision: str,
    embedding_dim: int,
    chunking_config_id: str,
    template_id: str = TEMPLATE_ID,
    index_id: str = INDEX_ID,
    repo_root: Path,
    extra_manifest: dict | None = None,
) -> Path:
    if vectors.shape[0] != len(chunks):
        raise IndexError("vector rows must match chunk count")
    if vectors.dtype != np.float32:
        vectors = np.asarray(vectors, dtype=np.float32)
    dest = index_dir(repo_root, index_id)
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / VECTORS_BASENAME, vectors)
    lines = [
        json.dumps(_metadata_row(i, chunk), ensure_ascii=False, sort_keys=True)
        for i, chunk in enumerate(chunks)
    ]
    (dest / METADATA_BASENAME).write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    manifest = {
        "index_id": index_id,
        "model_id": model_id,
        "model_revision": model_revision,
        "embedding_dim": embedding_dim,
        "chunking_config_id": chunking_config_id,
        "embedding_text_template_id": template_id,
        "n_chunks": len(chunks),
        "chunk_ids": [c.chunk_id for c in chunks],
        "fingerprint": chunk_fingerprint(
            chunks, config_id=chunking_config_id, template_id=template_id
        ),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "vectors": f"{INDEX_DIRNAME}/{index_id}/{VECTORS_BASENAME}",
        "metadata": f"{INDEX_DIRNAME}/{index_id}/{METADATA_BASENAME}",
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    (dest / MANIFEST_BASENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return dest


def load_index(
    *,
    repo_root: Path,
    chunks: tuple[Chunk, ...],
    index_id: str = INDEX_ID,
    chunking_config_id: str,
    template_id: str = TEMPLATE_ID,
) -> LoadedIndex:
    dest = index_dir(repo_root, index_id)
    manifest_path = dest / MANIFEST_BASENAME
    vectors_path = dest / VECTORS_BASENAME
    meta_path = dest / METADATA_BASENAME
    if not manifest_path.is_file() or not vectors_path.is_file():
        raise IndexError(
            f"no index at {dest.as_posix()}; run python -m rag.index build"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = chunk_fingerprint(
        chunks, config_id=chunking_config_id, template_id=template_id
    )
    if manifest.get("fingerprint") != expected:
        raise IndexError(
            "index fingerprint does not match current chunks/config; rebuild"
        )
    if manifest.get("chunking_config_id") != chunking_config_id:
        raise IndexError("index chunking_config_id mismatch; rebuild")
    if manifest.get("embedding_text_template_id") != template_id:
        raise IndexError("index embedding text template mismatch; rebuild")
    vectors = np.load(vectors_path)
    if vectors.ndim != 2:
        raise IndexError("vectors.npy must be 2-dimensional")
    stored_ids = tuple(manifest.get("chunk_ids") or [])
    current_ids = tuple(c.chunk_id for c in chunks)
    if stored_ids != current_ids:
        raise IndexError("index chunk_id order does not match current artifacts")
    if vectors.shape[0] != len(chunks):
        raise IndexError("vector count does not match chunks")
    _ = meta_path  # present for audit; chunks come from parsed JSONL
    return LoadedIndex(vectors=vectors, chunks=chunks, manifest=manifest, path=dest)


def _metadata_row(index: int, chunk: Chunk) -> dict:
    return {
        "row": index,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "guidance_role": chunk.guidance_role,
        "title": chunk.title,
        "publication_date": chunk.publication_date,
        "section": chunk.section,
        "section_path": chunk.section_path,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "config_id": chunk.config_id,
        "char_count": chunk.char_count,
    }
