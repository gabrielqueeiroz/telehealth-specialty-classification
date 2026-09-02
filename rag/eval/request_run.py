"""Lexical evaluation of request-style scenarios (no generation)."""

from __future__ import annotations

from dataclasses import replace

from rag.chunk.types import Chunk
from rag.eval.request_gold import RequestGoldSet, RequestScenario
from rag.eval.request_metrics import RequestQueryMetrics, aggregate_request, score_request_scenario
from rag.eval.request_query import COMPLETENESS_AUX_QUERY, build_request_query
from rag.retrieve.lexical import build_lexical_index, lexical_retrieve
from rag.retrieve.types import RetrieveConfig, RetrievalHit

KS = (3, 5)
SERVED_K = 5
FAILURE_TAGS = (
    "missing-field signal not represented in query",
    "vocabulary mismatch",
    "competing sibling section",
    "multiple evidence requirements",
    "overly generic clinical text dominates query",
    "historical/manual vs normative competition",
    "gold ambiguity",
    "other",
)


def merge_by_best_rank(
    primary: tuple[RetrievalHit, ...],
    auxiliary: tuple[RetrievalHit, ...],
    *,
    top_k: int,
) -> tuple[RetrievalHit, ...]:
    """Transparent union: keep each chunk's best (lowest) 1-based rank."""
    best: dict[str, RetrievalHit] = {}
    for hit in (*primary, *auxiliary):
        previous = best.get(hit.chunk_id)
        if previous is None or hit.rank < previous.rank:
            best[hit.chunk_id] = hit
    ordered = sorted(best.values(), key=lambda h: (h.rank, h.chunk_id))
    return tuple(replace(hit, rank=i) for i, hit in enumerate(ordered[:top_k], start=1))


def classify_request_failure(
    scenario: RequestScenario,
    metrics: RequestQueryMetrics,
    hits: tuple[RetrievalHit, ...],
    *,
    empty_policy: str,
    query_text: str,
) -> str | None:
    if metrics.coverage_at[5] >= 1.0:
        return None
    if scenario.review:
        return "gold ambiguity"
    if empty_policy == "omit" and any(
        not scenario.fields.value(name)
        for name in (
            "casedescription",
            "clinicalexam",
            "medicalprescription",
        )
    ):
        art2 = any("Art. 2º" in t.section_path and "ANEXO I" in t.section_path for t in scenario.primary())
        if art2 and not metrics.any_evidence_at[5]:
            return "missing-field signal not represented in query"
    retrieved_paths = [h.section_path for h in hits[:5]]
    if len(scenario.primary()) > 1 and metrics.any_evidence_at[5] and metrics.coverage_at[5] < 1.0:
        return "multiple evidence requirements"
    if any("INTRODUÇÃO" in p or "AUDITORIA" in p for p in retrieved_paths):
        return "competing sibling section"
    roles = {h.guidance_role for h in hits[:3]}
    wants_ratc = any(t.document_id.startswith("gm-ms-portaria") for t in scenario.primary())
    if wants_ratc and "normative" not in roles and "complementary" in roles:
        return "historical/manual vs normative competition"
    q = query_text.lower()
    if "o que fazer" in q or q.count("?") >= 4:
        return "overly generic clinical text dominates query"
    blob = " ".join(h.text.lower() for h in hits[:5])
    tokens = [w for w in q.split() if len(w) > 5]
    if tokens and sum(1 for w in tokens if w.lower() in blob) == 0:
        return "vocabulary mismatch"
    if metrics.any_evidence_at[5]:
        return "competing sibling section"
    return "other"


def _preview(hits: tuple[RetrievalHit, ...], k: int) -> list[dict]:
    return [
        {
            "rank": h.rank,
            "score": round(h.score, 4),
            "document_id": h.document_id,
            "section_path": h.section_path,
            "guidance_role": h.guidance_role,
            "chunk_id": h.chunk_id,
        }
        for h in hits[:k]
    ]


def evaluate_request_lexical(
    gold: RequestGoldSet,
    chunks: tuple[Chunk, ...],
    *,
    empty_policy: str,
    config: RetrieveConfig | None = None,
    completeness_ablation: bool = False,
) -> dict:
    cfg = config or RetrieveConfig(top_k=SERVED_K)
    index = build_lexical_index(chunks)
    rows: list[RequestQueryMetrics] = []
    audits: list[dict] = []
    incomplete: list[dict] = []
    for scenario in gold.scenarios:
        query = build_request_query(scenario.fields, empty_policy=empty_policy)
        hits = lexical_retrieve(query, index, config=cfg)
        if completeness_ablation:
            aux = lexical_retrieve(COMPLETENESS_AUX_QUERY, index, config=cfg)
            hits = merge_by_best_rank(hits, aux, top_k=cfg.top_k)
        metrics = score_request_scenario(scenario, hits, KS)
        rows.append(metrics)
        failure = classify_request_failure(
            scenario, metrics, hits, empty_policy=empty_policy, query_text=query
        )
        audit = {
            "scenario_id": scenario.scenario_id,
            "issues": list(scenario.issues),
            "empty_policy": empty_policy,
            "completeness_ablation": completeness_ablation,
            "query": query,
            "fields": {
                name: scenario.fields.value(name) for name in (
                    "doubts",
                    "casedescription",
                    "clinicalexam",
                    "diagnostichypothesis",
                    "medicalprescription",
                )
            },
            "expected_primary": [
                {"document_id": t.document_id, "section_path": t.section_path}
                for t in scenario.primary()
            ],
            "hits": _preview(hits, SERVED_K),
            "any_evidence@3": metrics.any_evidence_at[3],
            "any_evidence@5": metrics.any_evidence_at[5],
            "evidence_coverage@3": round(metrics.coverage_at[3], 4),
            "evidence_coverage@5": round(metrics.coverage_at[5], 4),
            "first_primary_rank": metrics.first_primary_rank,
            "missing_primary_at_5": metrics.missing_primary(hits, 5, scenario),
            "failure": failure,
        }
        audits.append(audit)
        if metrics.coverage_at[5] < 1.0:
            incomplete.append(audit)
    return {
        "empty_policy": empty_policy,
        "completeness_ablation": completeness_ablation,
        "overall": aggregate_request(tuple(rows), KS),
        "per_scenario": audits,
        "incomplete_coverage_at_5": incomplete,
        "n_incomplete_coverage_at_5": len(incomplete),
    }
