"""Evaluate packing strategies on the frozen request benchmark.

Uses one acquired evidence set (Track A + Track B + universal Art. 2º).
Does not change retrieval.
"""

from __future__ import annotations

from rag.chunk.types import Chunk
from rag.eval.assembly_metrics import aggregate_assembly, score_evidence_set
from rag.eval.packing_failures import classify_packing_loss
from rag.eval.packing_metrics import (
    evidence_efficiency,
    preservation_rate,
    score_units,
    size_stats,
)
from rag.eval.request_gold import RequestGoldSet, RequestScenario
from rag.packing.pack import pack_acquired
from rag.packing.schema import PackingConfig
from rag.packing.tokens import TokenCounter, context_token_report
from rag.packing.units import EvidenceUnit
from rag.retrieval.assemble import assemble_acquired_evidence, core_policy_keys
from rag.retrieval.evidence import EvidenceItem
from rag.retrieve.lexical import LexicalIndex, build_lexical_index
from rag.retrieval.schema import CriteriaRegistry

STRATEGIES = ("naive_prefix", "criterion_whole_chunk", "criterion_evidence_unit")


def _unit_preview(units: tuple[EvidenceUnit, ...]) -> list[dict]:
    return [
        {
            "evidence_unit_id": u.evidence_unit_id,
            "chunk_id": u.chunk_id,
            "document_id": u.document_id,
            "section_path": u.section_path,
            "guidance_role": u.guidance_role,
            "char_count": u.packed_char_count,
            "whole_chunk": u.whole_chunk,
            "origins": list(u.origins),
            "criterion_ids": list(u.criterion_ids),
            "span": {
                "start": u.span.start,
                "end": u.span.end,
                "has_governing_prefix": bool(u.span.governing_prefix),
            },
        }
        for u in units
    ]


def _pack_one(
    *,
    scenario: RequestScenario,
    acquired: tuple[EvidenceItem, ...],
    applicable: tuple[str, ...],
    strategy: str,
    max_chars: int,
    packing: PackingConfig,
    registry: CriteriaRegistry,
    chunks: tuple[Chunk, ...],
    counter: TokenCounter | None,
) -> dict:
    queries = {c.criterion_id: c.query for c in registry.criteria}
    result = pack_acquired(
        acquired,
        strategy=strategy,
        max_chars=max_chars,
        config=packing,
        applicable_criterion_ids=applicable,
        criterion_queries=queries,
        core_keys=core_policy_keys(registry.universal_policy),
        criterion_order=tuple(c.criterion_id for c in registry.criteria),
        chunks=chunks,
    )
    before = score_evidence_set(scenario, acquired)
    after = score_units(scenario, result.packed)
    packing_losses = []
    for document_id, section_path in after.missing_primary:
        if (document_id, section_path) not in scenario.keys(primary_only=True):
            continue
        acquired_had = (document_id, section_path) in {
            (i.document_id, i.section_path) for i in acquired
        }
        if not acquired_had:
            packing_losses.append(
                {
                    "document_id": document_id,
                    "section_path": section_path,
                    "stage": "acquisition",
                    "failure": "acquisition_miss",
                }
            )
            continue
        packing_losses.append(
            {
                "document_id": document_id,
                "section_path": section_path,
                "stage": "packing",
                "failure": classify_packing_loss(
                    document_id=document_id,
                    section_path=section_path,
                    packed=result.packed,
                    evicted=result.evicted,
                    eviction_reasons=result.eviction_reasons,
                    review=scenario.review,
                ),
            }
        )
    tokens = context_token_report(
        fields=scenario.fields,
        packed=result.packed,
        config=packing,
        counter=counter,
    )
    packed_chars = sum(u.packed_char_count for u in result.packed)
    return {
        "scenario_id": scenario.scenario_id,
        "n_acquired_chunks": len(acquired),
        "acquired_coverage": round(before.coverage, 4),
        "acquired_complete": before.complete,
        "packed_coverage": round(after.coverage, 4),
        "packed_complete": after.complete,
        "any_evidence": after.any_evidence,
        "n_units": len(result.packed),
        "n_source_sections": len({u.key() for u in result.packed}),
        "packed_chars": packed_chars,
        "efficiency": round(evidence_efficiency(after.n_primary_present, packed_chars), 8),
        "normative_preservation": round(
            preservation_rate(acquired, result.packed, role="normative"), 4
        ),
        "complementary_preservation": round(
            preservation_rate(acquired, result.packed, role="complementary"), 4
        ),
        "tokens": tokens,
        "missing": packing_losses,
        "units": _unit_preview(result.packed),
    }


def _aggregate_rows(rows: list[dict], *, total_primary: int) -> dict:
    present = 0
    complete = 0
    any_ev = 0
    cov = 0.0
    packing_loss_n = 0
    acquisition_miss_n = 0
    loss_tags: dict[str, int] = {}
    chars: list[int] = []
    units: list[int] = []
    sections: list[int] = []
    token_values: list[int] = []
    total_est: list[int] = []
    efficiencies: list[float] = []
    norm_p: list[float] = []
    comp_p: list[float] = []
    fits = 0
    token_available = False
    n = len(rows) or 1
    for row in rows:
        cov += row["packed_coverage"]
        complete += int(row["packed_complete"])
        any_ev += int(row["any_evidence"])
        chars.append(row["packed_chars"])
        units.append(row["n_units"])
        sections.append(row["n_source_sections"])
        efficiencies.append(row["efficiency"])
        norm_p.append(row["normative_preservation"])
        comp_p.append(row["complementary_preservation"])
        # recover gold present from coverage * n_primary is messy; use missing list
        n_miss_pack = sum(1 for m in row["missing"] if m["stage"] == "packing")
        n_miss_acq = sum(1 for m in row["missing"] if m["stage"] == "acquisition")
        packing_loss_n += n_miss_pack
        acquisition_miss_n += n_miss_acq
        for miss in row["missing"]:
            if miss["stage"] == "packing":
                loss_tags[miss["failure"]] = loss_tags.get(miss["failure"], 0) + 1
        tok = row["tokens"]
        if tok.get("packed_evidence_tokens") is not None:
            token_available = True
            token_values.append(int(tok["packed_evidence_tokens"]))
            if tok.get("estimated_total_tokens") is not None:
                total_est.append(int(tok["estimated_total_tokens"]))
            if tok.get("fits_context"):
                fits += 1
    present = total_primary - packing_loss_n - acquisition_miss_n
    return {
        "full_evidence_set_coverage": present / total_primary if total_primary else 0.0,
        "mean_scenario_coverage": cov / n,
        "complete_scenario_rate": complete / n,
        "any_evidence_rate": any_ev / n,
        "chars": size_stats(chars),
        "tokens_packed": size_stats(token_values) if token_available else None,
        "estimated_total_tokens": size_stats(total_est) if total_est else None,
        "mean_units": round(sum(units) / n, 3),
        "mean_source_sections": round(sum(sections) / n, 3),
        "mean_efficiency": round(sum(efficiencies) / n, 8),
        "mean_normative_preservation": round(sum(norm_p) / n, 4),
        "mean_complementary_preservation": round(sum(comp_p) / n, 4),
        "packing_gold_losses": packing_loss_n,
        "acquisition_gold_misses": acquisition_miss_n,
        "packing_loss_tags": loss_tags,
        "n_fits_4096_context": fits if token_available else None,
        "token_count_available": token_available,
    }


def evaluate_packing(
    gold: RequestGoldSet,
    chunks: tuple[Chunk, ...],
    registry: CriteriaRegistry,
    packing: PackingConfig,
    *,
    strategies: tuple[str, ...] | None = None,
    budgets: tuple[int, ...] | None = None,
    counter: TokenCounter | None = None,
    index: LexicalIndex | None = None,
) -> dict:
    lex = index or build_lexical_index(chunks)
    use_strategies = strategies or packing.strategies
    use_budgets = budgets or packing.character_budgets
    total_primary = sum(len(s.primary()) for s in gold.scenarios)
    acquired_rows = []
    acquired_by_id: dict[str, tuple[EvidenceItem, ...]] = {}
    applicable_by_id: dict[str, tuple[str, ...]] = {}
    acquired_present = 0
    for scenario in gold.scenarios:
        assembled = assemble_acquired_evidence(
            scenario.fields, index=lex, chunks=chunks, registry=registry
        )
        acquired_by_id[scenario.scenario_id] = assembled.before_budget
        applicable_by_id[scenario.scenario_id] = assembled.applicable_criterion_ids
        cov = score_evidence_set(scenario, assembled.before_budget)
        acquired_rows.append(cov)
        acquired_present += cov.n_primary_present
    report: dict = {
        "benchmark": "request_style_evidence_packing",
        "packing_set_id": packing.packing_set_id,
        "criteria_set_id": registry.criteria_set_id,
        "n_scenarios": len(gold.scenarios),
        "n_primary_labels": total_primary,
        "acquisition": aggregate_assembly(
            tuple(acquired_rows),
            total_primary_labels=total_primary,
            total_primary_present=acquired_present,
        ),
        "token_counter": counter is not None,
        "scaffold_placeholder_tokens": packing.scaffold_placeholder_tokens,
        "reserved_output_tokens": packing.reserved_output_tokens,
        "generation_context_tokens": packing.generation_context_tokens,
        "runs": [],
    }
    for strategy in use_strategies:
        for budget in use_budgets:
            rows = [
                _pack_one(
                    scenario=scenario,
                    acquired=acquired_by_id[scenario.scenario_id],
                    applicable=applicable_by_id[scenario.scenario_id],
                    strategy=strategy,
                    max_chars=budget,
                    packing=packing,
                    registry=registry,
                    chunks=chunks,
                    counter=counter,
                )
                for scenario in gold.scenarios
            ]
            report["runs"].append(
                {
                    "strategy": strategy,
                    "max_evidence_chars": budget,
                    "overall": _aggregate_rows(rows, total_primary=total_primary),
                    "incomplete_ids": [
                        row["scenario_id"] for row in rows if not row["packed_complete"]
                    ],
                    "per_scenario": [
                        {
                            k: row[k]
                            for k in (
                                "scenario_id",
                                "acquired_coverage",
                                "acquired_complete",
                                "packed_coverage",
                                "packed_complete",
                                "packed_chars",
                                "n_units",
                                "n_source_sections",
                                "efficiency",
                                "tokens",
                                "missing",
                            )
                        }
                        for row in rows
                    ],
                }
            )
    return report
