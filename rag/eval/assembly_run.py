"""Evaluate two-track evidence assembly on the frozen request benchmark."""

from __future__ import annotations

from rag.chunk.types import Chunk
from rag.eval.assembly_failures import classify_missing_primary
from rag.eval.assembly_metrics import aggregate_assembly, score_evidence_set
from rag.eval.request_gold import RequestGoldSet
from rag.eval.request_metrics import aggregate_request, score_request_scenario
from rag.retrieve.lexical import LexicalIndex, build_lexical_index
from rag.retrieval.assemble import assemble_evidence
from rag.retrieval.evidence import EvidenceItem
from rag.retrieval.schema import CriteriaRegistry

KS = (3, 5)


def _context_stats(items: tuple[EvidenceItem, ...], *, approx_generation_chars: int) -> dict:
    total_chars = sum(item.char_count for item in items)
    return {
        "n_chunks": len(items),
        "total_chars": total_chars,
        "approx_token_chars_div_4": round(total_chars / 4.0, 1),
        "context_pressure": (
            round(total_chars / approx_generation_chars, 4) if approx_generation_chars else None
        ),
    }


def _preview(items: tuple[EvidenceItem, ...]) -> list[dict]:
    return [
        {
            "chunk_id": item.chunk_id,
            "document_id": item.document_id,
            "section_path": item.section_path,
            "page_start": item.page_start,
            "page_end": item.page_end,
            "guidance_role": item.guidance_role,
            "publication_date": item.publication_date,
            "char_count": item.char_count,
            "origins": list(item.origins),
            "lexical": [
                {"origin": row.origin, "rank": row.rank, "score": round(row.score, 4)}
                for row in item.lexical
            ],
        }
        for item in items
    ]


def _chunks_as_items(chunks: tuple[Chunk, ...]) -> dict[tuple[str, str], tuple[EvidenceItem, ...]]:
    from rag.retrieval.evidence import evidence_from_chunk

    grouped: dict[tuple[str, str], list[EvidenceItem]] = {}
    for chunk in chunks:
        item = evidence_from_chunk(chunk, origins=())
        grouped.setdefault(item.key(), []).append(item)
    return {key: tuple(rows) for key, rows in grouped.items()}


def evaluate_assembly_variant(
    gold: RequestGoldSet,
    chunks: tuple[Chunk, ...],
    registry: CriteriaRegistry,
    *,
    variant: str,
    max_evidence_chars: int | None = None,
    index: LexicalIndex | None = None,
) -> dict:
    lex = index or build_lexical_index(chunks)
    budget = max_evidence_chars if max_evidence_chars is not None else registry.default_max_evidence_chars
    chunk_items = _chunks_as_items(chunks)
    track_a_rows = []
    before_rows = []
    after_rows = []
    audits: list[dict] = []
    incomplete: list[dict] = []
    total_primary = 0
    present_before = 0
    present_after = 0
    char_before: list[int] = []
    char_after: list[int] = []
    n_chunks_after: list[int] = []

    for scenario in gold.scenarios:
        assembled = assemble_evidence(
            scenario.fields,
            index=lex,
            chunks=chunks,
            registry=registry,
            variant=variant,
            max_evidence_chars=budget,
        )
        track_a_metrics = score_request_scenario(scenario, assembled.track_a_hits, KS)
        before = score_evidence_set(scenario, assembled.before_budget)
        after = score_evidence_set(scenario, assembled.after_budget)
        track_a_rows.append(track_a_metrics)
        before_rows.append(before)
        after_rows.append(after)
        total_primary += after.n_primary
        present_before += before.n_primary_present
        present_after += after.n_primary_present
        char_before.append(sum(item.char_count for item in assembled.before_budget))
        char_after.append(sum(item.char_count for item in assembled.after_budget))
        n_chunks_after.append(len(assembled.after_budget))
        misses = []
        for document_id, section_path in after.missing_primary:
            reason = classify_missing_primary(
                scenario=scenario,
                document_id=document_id,
                section_path=section_path,
                applicable_ids=assembled.applicable_criterion_ids,
                before_budget=assembled.before_budget,
                after_budget=assembled.after_budget,
                registry=registry,
                chunks_by_key=chunk_items,
            )
            misses.append(
                {
                    "document_id": document_id,
                    "section_path": section_path,
                    "failure": reason,
                }
            )
        audit = {
            "scenario_id": scenario.scenario_id,
            "issues": list(scenario.issues),
            "variant": variant,
            "applicable_criteria": list(assembled.applicable_criterion_ids),
            "structural_signals": {
                "empty_fields": list(assembled.signals.empty_fields),
                "doubts_chars": assembled.signals.doubts_chars,
                "question_mark_count": assembled.signals.question_mark_count,
                "numbered_item_count": assembled.signals.numbered_item_count,
            },
            "track_a": {
                "any_evidence@3": track_a_metrics.any_evidence_at[3],
                "any_evidence@5": track_a_metrics.any_evidence_at[5],
                "evidence_coverage@3": round(track_a_metrics.coverage_at[3], 4),
                "evidence_coverage@5": round(track_a_metrics.coverage_at[5], 4),
                "first_primary_rank": track_a_metrics.first_primary_rank,
            },
            "before_budget": {
                "coverage": round(before.coverage, 4),
                "complete": before.complete,
                "n_chunks": len(assembled.before_budget),
                **_context_stats(
                    assembled.before_budget,
                    approx_generation_chars=registry.approx_generation_chars,
                ),
            },
            "after_budget": {
                "coverage": round(after.coverage, 4),
                "complete": after.complete,
                "n_chunks": len(assembled.after_budget),
                **_context_stats(
                    assembled.after_budget,
                    approx_generation_chars=registry.approx_generation_chars,
                ),
            },
            "evicted_chunk_ids": [item.chunk_id for item in assembled.evicted],
            "missing_primary_after_budget": misses,
            "evidence": _preview(assembled.after_budget),
        }
        audits.append(audit)
        if not after.complete:
            incomplete.append(audit)

    n = len(gold.scenarios) or 1
    return {
        "variant": variant,
        "max_evidence_chars": budget,
        "track_a_ranked": aggregate_request(tuple(track_a_rows), KS),
        "before_budget": aggregate_assembly(
            tuple(before_rows),
            total_primary_labels=total_primary,
            total_primary_present=present_before,
        ),
        "after_budget": aggregate_assembly(
            tuple(after_rows),
            total_primary_labels=total_primary,
            total_primary_present=present_after,
        ),
        "context": {
            "mean_chunks_after_budget": round(sum(n_chunks_after) / n, 3),
            "mean_chars_before_budget": round(sum(char_before) / n, 1),
            "mean_chars_after_budget": round(sum(char_after) / n, 1),
            "max_chars_after_budget": max(char_after) if char_after else 0,
            "min_chars_after_budget": min(char_after) if char_after else 0,
        },
        "n_incomplete_after_budget": len(incomplete),
        "incomplete_ids": [row["scenario_id"] for row in incomplete],
        "per_scenario": audits,
    }


def evaluate_assembly_abc(
    gold: RequestGoldSet,
    chunks: tuple[Chunk, ...],
    registry: CriteriaRegistry,
    *,
    max_evidence_chars: int | None = None,
) -> dict:
    index = build_lexical_index(chunks)
    report = {
        "benchmark": "request_style_evidence_assembly",
        "gold_version": gold.gold_version,
        "criteria_set_id": registry.criteria_set_id,
        "n_scenarios": len(gold.scenarios),
        "n_criteria": len(registry.criteria),
        "chunk_count": len(chunks),
        "empty_policy": "explicit",
        "retriever": "lexical_tfidf",
        "max_evidence_chars": max_evidence_chars
        if max_evidence_chars is not None
        else registry.default_max_evidence_chars,
    }
    for variant in ("A", "B", "C"):
        report[f"variant_{variant}"] = evaluate_assembly_variant(
            gold,
            chunks,
            registry,
            variant=variant,
            max_evidence_chars=max_evidence_chars,
            index=index,
        )
    return report


def leakage_review_text(registry: CriteriaRegistry) -> str:
    return registry.path.read_text(encoding="utf-8")
