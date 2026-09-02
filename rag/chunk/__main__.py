"""Chunk acquired official PDFs: ``python -m rag.chunk --all``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.chunk.pipeline import chunk_document
from rag.chunk.persist import write_chunks
from rag.chunk.types import ChunkingError
from rag.sources.validation import load_registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Structure-aware chunking for acquired official PDFs. "
            "Does not download URLs or build embeddings."
        )
    )
    parser.add_argument("--document-id", help="Single registry document_id")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Chunk every acquisition-eligible registry document",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if bool(args.document_id) == bool(args.all):
        parser.error("provide exactly one of --document-id or --all")
    registry = load_registry()
    if args.all:
        ids = [doc.document_id for doc in registry.acquisition_eligible()]
    else:
        ids = [args.document_id]
    try:
        for document_id in ids:
            result = chunk_document(document_id, repo_root=args.repo_root)
            path = write_chunks(result, repo_root=args.repo_root)
            print(
                json.dumps(
                    {
                        "document_id": result.document_id,
                        "pages_parsed": result.source_pages,
                        "meaningful_pages": result.meaningful_pages,
                        "sections_detected": len(result.sections),
                        "chunks_generated": len(result.chunks),
                        "output_path": path.as_posix(),
                    },
                    ensure_ascii=False,
                )
            )
    except ChunkingError as exc:
        print(f"chunking error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
