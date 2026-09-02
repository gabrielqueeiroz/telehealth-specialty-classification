"""Request-style retrieval metrics: any-evidence Recall@k and evidence coverage@k."""

from __future__ import annotations

from dataclasses import dataclass

from rag.eval.request_gold import RequestScenario
from rag.retrieve.types import RetrievalHit


def _keys(hits: tuple[RetrievalHit, ...], k: int) -> set[tuple[str, str]]:
    return {(h.document_id, h.section_path) for h in hits[:k]}


def first_primary_rank(
    scenario: RequestScenario, hits: tuple[RetrievalHit, ...]
) -> int | None:
    wanted = scenario.keys(primary_only=True)
    seen: set[tuple[str, str]] = set()
    for hit in hits:
        pair = (hit.document_id, hit.section_path)
        if pair in seen:
            continue
        seen.add(pair)
        if pair in wanted:
            return hit.rank
    return None


@dataclass(frozen=True)
class RequestQueryMetrics:
    scenario_id: str
    n_primary: int
    first_primary_rank: int | None
    any_evidence_at: dict[int, bool]
    coverage_at: dict[int, float]
    mrr_primary: float

    def missing_primary(self, hits: tuple[RetrievalHit, ...], k: int, scenario: RequestScenario) -> list[dict]:
        retrieved = _keys(hits, k)
        return [
            {"document_id": t.document_id, "section_path": t.section_path}
            for t in scenario.primary()
            if (t.document_id, t.section_path) not in retrieved
        ]


def score_request_scenario(
    scenario: RequestScenario,
    hits: tuple[RetrievalHit, ...],
    ks: tuple[int, ...],
) -> RequestQueryMetrics:
    primary = scenario.keys(primary_only=True)
    n_primary = len(primary) or 1
    rank = first_primary_rank(scenario, hits)
    any_at: dict[int, bool] = {}
    cov_at: dict[int, float] = {}
    for k in ks:
        retrieved = _keys(hits, k)
        hit_keys = primary & retrieved
        any_at[k] = bool(hit_keys)
        cov_at[k] = len(hit_keys) / n_primary
    return RequestQueryMetrics(
        scenario_id=scenario.scenario_id,
        n_primary=len(primary),
        first_primary_rank=rank,
        any_evidence_at=any_at,
        coverage_at=cov_at,
        mrr_primary=(1.0 / rank) if rank else 0.0,
    )


def aggregate_request(rows: tuple[RequestQueryMetrics, ...], ks: tuple[int, ...]) -> dict:
    n = len(rows) or 1
    out: dict = {"n": len(rows)}
    for k in ks:
        out[f"any_evidence_recall@{k}"] = sum(r.any_evidence_at[k] for r in rows) / n
        out[f"evidence_coverage@{k}"] = sum(r.coverage_at[k] for r in rows) / n
    out["mrr_primary"] = sum(r.mrr_primary for r in rows) / n
    return out
