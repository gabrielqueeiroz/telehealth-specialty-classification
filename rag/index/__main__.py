"""Build local RAG index: ``python -m rag.index build``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.index.build import build_index
from rag.index.store import IndexError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Embed chunk_v1 JSONL with local multilingual-e5-small. "
            "Does not fetch official PDFs. First run may download the HF model."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Write gitignored vectors.npy + metadata")
    build.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.command != "build":
        parser.error("unknown command")
    try:
        dest = build_index(repo_root=args.repo_root)
    except (IndexError, ImportError) as exc:
        print(f"index error: {exc}", file=sys.stderr)
        return 1
    manifest = dest / "manifest.json"
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "index_id": meta.get("index_id"),
                "n_chunks": meta.get("n_chunks"),
                "model_id": meta.get("model_id"),
                "model_revision": meta.get("model_revision"),
                "embedding_dim": meta.get("embedding_dim"),
                "output_path": dest.as_posix(),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
