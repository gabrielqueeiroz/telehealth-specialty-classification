"""Compare retrievers on a frozen gold set without changing metric definitions."""

from __future__ import annotations

from rag.eval.gold import GoldQuery
from rag.eval.metrics import first_rank, score_query
from rag.retrieve.types import RetrievalHit

KS = (1, 3, 5)
SERVED_K = 5


def served_metrics(query: GoldQuery, hits: tuple[RetrievalHit, ...]):
    """Recall@k / MRR on the served prefix (top-5), matching the first audit."""
    return score_query(query, hits[:SERVED_K], KS)


def deep_primary_rank(query: GoldQuery, hits: tuple[RetrievalHit, ...]) -> int | None:
    return first_rank(hits, query.keys(primary_only=True))


def classify_rank_change(lexical_rank: int | None, hybrid_rank: int | None) -> str:
    lexical_key = lexical_rank if lexical_rank is not None else 10**9
    hybrid_key = hybrid_rank if hybrid_rank is not None else 10**9
    if hybrid_key < lexical_key:
        return "improved"
    if hybrid_key > lexical_key:
        return "degraded"
    return "unchanged"


def compare_rank_table(
    queries: tuple[GoldQuery, ...],
    *,
    lexical_hits: dict[str, tuple[RetrievalHit, ...]],
    e5_hits: dict[str, tuple[RetrievalHit, ...]],
    hybrid_hits: dict[str, tuple[RetrievalHit, ...]],
    candidate_depth: int,
) -> list[dict]:
    rows = []
    for query in queries:
        lex_rank = deep_primary_rank(query, lexical_hits[query.query_id])
        e5_rank = deep_primary_rank(query, e5_hits[query.query_id])
        hyb_rank = deep_primary_rank(query, hybrid_hits[query.query_id])
        lex_top3 = bool(lex_rank and lex_rank <= 3)
        hyb_top3 = bool(hyb_rank and hyb_rank <= 3)
        rows.append(
            {
                "query_id": query.query_id,
                "category": query.category,
                "lexical_rank": lex_rank,
                "e5_rank": e5_rank,
                "hybrid_rank": hyb_rank,
                "vs_lexical": classify_rank_change(lex_rank, hyb_rank),
                "lexical_top3": lex_top3,
                "hybrid_top3": hyb_top3,
                "hybrid_lost_lexical_top3": lex_top3 and not hyb_top3,
                "absent_beyond_depth": candidate_depth,
            }
        )
    return rows


def summarize_vs_lexical(rows: list[dict]) -> dict:
    counts = {"improved": 0, "unchanged": 0, "degraded": 0}
    for row in rows:
        counts[row["vs_lexical"]] += 1
    lost = [row["query_id"] for row in rows if row["hybrid_lost_lexical_top3"]]
    return {
        **counts,
        "hybrid_lost_lexical_top3": lost,
        "n": len(rows),
    }
