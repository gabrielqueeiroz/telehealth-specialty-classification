"""Run retrieval evaluation against the frozen gold set."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from rag.chunk.config import CONFIG_ID
from rag.chunk.persist import load_parsed_chunks
from rag.chunk.types import Chunk
from rag.embed.config import INDEX_ID
from rag.embed.encoder import Encoder
from rag.embed.text import TEMPLATE_ID
from rag.eval.compare import (
    KS,
    SERVED_K,
    compare_rank_table,
    deep_primary_rank,
    served_metrics,
    summarize_vs_lexical,
)
from rag.eval.failures import classify_failure
from rag.eval.gold import GoldError, GoldQuery, GoldSet, load_gold, validate_gold_against_chunks
from rag.eval.lexical_diagnostics import KNOWN_LEXICAL_MISS_IDS, diagnose_lexical_miss
from rag.eval.metrics import QueryMetrics, aggregate
from rag.index.build import CORPUS_IDS
from rag.index.store import load_index
from rag.retrieve.hybrid import SENSITIVITY_RRF_K, fuse_hits, hybrid_retrieve
from rag.retrieve.lexical import LexicalIndex, build_lexical_index, lexical_retrieve
from rag.retrieve.search import retrieve
from rag.retrieve.types import RetrieveConfig, RetrievalHit

Retriever = Callable[[str], tuple[RetrievalHit, ...]]


def _hit_preview(hits: tuple[RetrievalHit, ...], max_k: int) -> list[dict]:
    rows = []
    for h in hits[:max_k]:
        row = {
            "rank": h.rank,
            "score": round(h.score, 4),
            "document_id": h.document_id,
            "section_path": h.section_path,
            "guidance_role": h.guidance_role,
            "chunk_id": h.chunk_id,
        }
        if h.lexical_rank is not None or h.e5_rank is not None:
            row["lexical_rank"] = h.lexical_rank
            row["lexical_score"] = None if h.lexical_score is None else round(h.lexical_score, 4)
            row["e5_rank"] = h.e5_rank
            row["e5_score"] = None if h.e5_score is None else round(h.e5_score, 4)
        rows.append(row)
    return rows


def evaluate_retriever(
    gold: GoldSet,
    retriever: Retriever,
    *,
    max_k: int = 5,
    served_k: int = SERVED_K,
) -> dict:
    rows: list[QueryMetrics] = []
    failures: list[dict] = []
    successes: list[dict] = []
    per_query: list[dict] = []
    hits_by_id: dict[str, tuple[RetrievalHit, ...]] = {}
    for query in gold.queries:
        hits = retriever(query.query)
        hits_by_id[query.query_id] = hits
        metrics = served_metrics(query, hits)
        rows.append(metrics)
        record = {
            "query_id": query.query_id,
            "category": query.category,
            "query": query.query,
            "expected_primary": [
                {"document_id": t.document_id, "section_path": t.section_path}
                for t in query.primary()
            ],
            "hits": _hit_preview(hits, max_k),
            "first_primary_rank": metrics.first_primary_rank,
            "first_primary_rank_deep": deep_primary_rank(query, hits),
        }
        per_query.append(record)
        if not metrics.hit_primary_at[3]:
            failures.append(
                {
                    **record,
                    "failure_category": classify_failure(query, hits[:served_k]),
                }
            )
        elif metrics.first_primary_rank == 1:
            successes.append(record)
    by_category = {}
    for category in sorted({q.category for q in gold.queries}):
        subset = tuple(r for r in rows if r.category == category)
        by_category[category] = aggregate(subset, KS)
    return {
        "overall": aggregate(tuple(rows), KS),
        "by_category": by_category,
        "failures_top3_primary": failures,
        "successful_rank1_sample": successes[:8],
        "per_query": per_query,
        "hits_by_id": hits_by_id,
        "n_review_labels": sum(1 for q in gold.queries if q.review),
    }


def evaluate_e5(
    *,
    repo_root: Path,
    chunks: tuple[Chunk, ...],
    gold: GoldSet,
    encoder: Encoder,
    config: RetrieveConfig,
) -> dict:
    loaded = load_index(
        repo_root=repo_root,
        chunks=chunks,
        index_id=INDEX_ID,
        chunking_config_id=CONFIG_ID,
        template_id=TEMPLATE_ID,
    )

    def _run(query: str) -> tuple[RetrievalHit, ...]:
        return retrieve(
            query,
            encoder=encoder,
            vectors=loaded.vectors,
            chunks=loaded.chunks,
            config=config,
        )

    result = evaluate_retriever(gold, _run, max_k=config.top_k)
    result["method"] = "e5"
    result["model_id"] = loaded.manifest.get("model_id")
    result["model_revision"] = loaded.manifest.get("model_revision")
    result["front_matter_penalty"] = config.front_matter_penalty
    result["vectors"] = loaded.vectors
    result["index_chunks"] = loaded.chunks
    return result


def evaluate_lexical(
    chunks: tuple[Chunk, ...],
    gold: GoldSet,
    config: RetrieveConfig,
) -> dict:
    index = build_lexical_index(chunks)

    def _run(query: str) -> tuple[RetrievalHit, ...]:
        return lexical_retrieve(query, index, config=config)

    result = evaluate_retriever(gold, _run, max_k=config.top_k)
    result["method"] = "lexical_tfidf"
    result["front_matter_penalty"] = config.front_matter_penalty
    result["lexical_index"] = index
    return result


def evaluate_hybrid(
    gold: GoldSet,
    *,
    lexical_index: LexicalIndex,
    encoder: Encoder,
    vectors: np.ndarray,
    chunks: tuple[Chunk, ...],
    config: RetrieveConfig,
) -> dict:
    def _run(query: str) -> tuple[RetrievalHit, ...]:
        return hybrid_retrieve(
            query,
            lexical_index=lexical_index,
            encoder=encoder,
            vectors=vectors,
            chunks=chunks,
            config=config,
        )

    result = evaluate_retriever(gold, _run, max_k=config.top_k)
    result["method"] = "hybrid_rrf"
    result["rrf_k"] = config.rrf_k
    result["candidate_depth"] = config.candidate_depth
    result["front_matter_penalty"] = config.front_matter_penalty
    return result


def hybrid_sensitivity(
    gold: GoldSet,
    *,
    lexical_hits: dict[str, tuple[RetrievalHit, ...]],
    e5_hits: dict[str, tuple[RetrievalHit, ...]],
    rrf_ks: tuple[int, ...] = SENSITIVITY_RRF_K,
    top_k: int,
) -> list[dict]:
    """RRF k sensitivity from already-retrieved pools (no extra model calls)."""
    rows = []
    for rrf_k in rrf_ks:
        metrics_rows: list[QueryMetrics] = []
        for query in gold.queries:
            fused = fuse_hits(
                lexical=lexical_hits[query.query_id],
                e5=e5_hits[query.query_id],
                rrf_k=rrf_k,
                top_k=top_k,
            )
            metrics_rows.append(served_metrics(query, fused))
        rows.append({"rrf_k": rrf_k, **aggregate(tuple(metrics_rows), KS)})
    return rows


def build_comparison(
    gold: GoldSet,
    *,
    chunks: tuple[Chunk, ...],
    lexical: dict,
    e5: dict,
    hybrid: dict,
    candidate_depth: int,
) -> dict:
    table = compare_rank_table(
        gold.queries,
        lexical_hits=lexical["hits_by_id"],
        e5_hits=e5["hits_by_id"],
        hybrid_hits=hybrid["hits_by_id"],
        candidate_depth=candidate_depth,
    )
    misses = []
    by_id = {q.query_id: q for q in gold.queries}
    for qid in KNOWN_LEXICAL_MISS_IDS:
        query = by_id[qid]
        misses.append(
            diagnose_lexical_miss(
                query,
                chunks=chunks,
                lexical_hits=lexical["hits_by_id"][qid],
            )
        )
    e5_unique = []
    for row in table:
        if row["query_id"] in KNOWN_LEXICAL_MISS_IDS:
            e5_unique.append(
                {
                    "query_id": row["query_id"],
                    "lexical_rank": row["lexical_rank"],
                    "e5_rank": row["e5_rank"],
                    "hybrid_rank": row["hybrid_rank"],
                    "e5_found_within_depth": row["e5_rank"] is not None,
                    "e5_better_than_lexical": _e5_helps(row),
                }
            )
    return {
        "rank_table": table,
        "hybrid_vs_lexical": summarize_vs_lexical(table),
        "known_lexical_misses": misses,
        "e5_on_known_lexical_misses": e5_unique,
        "hybrid_lost_lexical_top3_detail": [
            row for row in table if row["hybrid_lost_lexical_top3"]
        ],
    }


def _e5_helps(row: dict) -> bool:
    if row["e5_rank"] is None:
        return False
    if row["lexical_rank"] is None:
        return True
    return row["e5_rank"] < row["lexical_rank"]


def prepare_eval(
    repo_root: Path, gold_path: Path | None = None
) -> tuple[GoldSet, tuple[Chunk, ...]]:
    chunks = load_parsed_chunks(repo_root=repo_root, document_ids=CORPUS_IDS)
    if not chunks:
        raise GoldError("no parsed chunks; run python -m rag.chunk --all")
    gold = load_gold(gold_path)
    validate_gold_against_chunks(gold, chunks)
    return gold, chunks
