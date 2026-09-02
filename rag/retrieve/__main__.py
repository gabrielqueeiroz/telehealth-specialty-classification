"""Offline retrieval: ``python -m rag.retrieve "query"``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.chunk.config import CONFIG_ID
from rag.chunk.persist import load_parsed_chunks
from rag.embed.config import INDEX_ID
from rag.embed.text import TEMPLATE_ID
from rag.index.build import CORPUS_IDS
from rag.index.store import IndexError, load_index
from rag.retrieve.hybrid import CANDIDATE_DEPTH_DEFAULT, RRF_K_DEFAULT, hybrid_retrieve
from rag.retrieve.lexical import build_lexical_index, lexical_retrieve
from rag.retrieve.search import retrieve
from rag.retrieve.types import RetrieveConfig, RetrievalHit


def _hit_dict(hit: RetrievalHit) -> dict:
    row = {
        "rank": hit.rank,
        "score": round(hit.score, 4),
        "document_id": hit.document_id,
        "guidance_role": hit.guidance_role,
        "section_path": hit.section_path,
        "page_start": hit.page_start,
        "page_end": hit.page_end,
        "chunk_id": hit.chunk_id,
    }
    if hit.lexical_rank is not None or hit.e5_rank is not None:
        row["lexical_rank"] = hit.lexical_rank
        row["lexical_score"] = None if hit.lexical_score is None else round(hit.lexical_score, 4)
        row["e5_rank"] = hit.e5_rank
        row["e5_score"] = None if hit.e5_score is None else round(hit.e5_score, 4)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline retrieval over official-document chunks. "
            "Does not generate answers or call /v1/assist. "
            "Default method is lexical TF-IDF (supported retriever)."
        )
    )
    parser.add_argument("query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--method",
        choices=("lexical", "e5", "hybrid"),
        default="lexical",
        help="lexical is the supported default; e5 and hybrid are experimental.",
    )
    parser.add_argument("--front-matter-penalty", type=float, default=0.08)
    parser.add_argument("--rrf-k", type=int, default=RRF_K_DEFAULT)
    parser.add_argument("--candidate-depth", type=int, default=CANDIDATE_DEPTH_DEFAULT)
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.repo_root or Path(__file__).resolve().parents[2]
    chunks = load_parsed_chunks(repo_root=root, document_ids=CORPUS_IDS)
    if not chunks:
        print("retrieve error: no parsed chunks", file=sys.stderr)
        return 1
    config = RetrieveConfig(
        top_k=args.top_k,
        front_matter_penalty=args.front_matter_penalty,
        rrf_k=args.rrf_k,
        candidate_depth=args.candidate_depth,
    )
    try:
        if args.method == "lexical":
            index = build_lexical_index(chunks)
            hits = lexical_retrieve(args.query, index, config=config)
        else:
            from rag.embed.encoder import E5Encoder

            loaded = load_index(
                repo_root=root,
                chunks=chunks,
                index_id=INDEX_ID,
                chunking_config_id=CONFIG_ID,
                template_id=TEMPLATE_ID,
            )
            encoder = E5Encoder()
            if args.method == "e5":
                hits = retrieve(
                    args.query,
                    encoder=encoder,
                    vectors=loaded.vectors,
                    chunks=loaded.chunks,
                    config=config,
                )
            else:
                index = build_lexical_index(chunks)
                hits = hybrid_retrieve(
                    args.query,
                    lexical_index=index,
                    encoder=encoder,
                    vectors=loaded.vectors,
                    chunks=loaded.chunks,
                    config=config,
                )
    except (IndexError, ImportError) as exc:
        print(f"retrieve error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps([_hit_dict(hit) for hit in hits], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
