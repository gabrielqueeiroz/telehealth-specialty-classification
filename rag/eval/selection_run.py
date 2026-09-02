"""Evaluate greedy C vs budget-aware assessment selection.

Uses the same acquired evidence set (Track A + Track B + universal Art. 2º).
Does not change retrieval. Does not import gold into the selector.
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
from rag.eval.packing_run import _unit_preview
from rag.eval.request_gold import RequestGoldSet, RequestScenario
from rag.eval.selection_failures import classify_selection_loss
from rag.packing.pack import UNITS, pack_acquired
from rag.packing.responsibilities import (
    active_assessment_ids,
    active_criterion_coverage_rate,
    policy_keys,
)
from rag.packing.schema import PackingConfig
from rag.packing.select import select_assessment_context
from rag.packing.select_schema import SelectionConfig
from rag.packing.tokens import TokenCounter, context_token_report, separated_token_report
from rag.packing.units import EvidenceUnit
from rag.retrieval.assemble import assemble_acquired_evidence, core_policy_keys
from rag.retrieval.evidence import EvidenceItem
from rag.retrieve.lexical import LexicalIndex, build_lexical_index
from rag.retrieval.schema import CriteriaRegistry


def _nested_replacements(
    smaller: tuple[EvidenceUnit, ...],
    larger: tuple[EvidenceUnit, ...],
) -> dict:
    small_ids = {unit.evidence_unit_id for unit in smaller}
    large_ids = {unit.evidence_unit_id for unit in larger}
    removed = tuple(sorted(small_ids - large_ids))
    added = tuple(sorted(large_ids - small_ids))
    return {
        "subset_monotonic": small_ids <= large_ids,
        "removed_unit_ids": list(removed),
        "added_unit_ids": list(added),
        "removed_sections": sorted(
            {f"{unit.document_id} | {unit.section_path}" for unit in smaller if unit.evidence_unit_id in removed}
        ),
        "added_sections": sorted(
            {f"{unit.document_id} | {unit.section_path}" for unit in larger if unit.evidence_unit_id in added}
        ),
    }


def _greedy_row(
    *,
    scenario: RequestScenario,
    acquired: tuple[EvidenceItem, ...],
    applicable: tuple[str, ...],
    max_chars: int,
    packing: PackingConfig,
    registry: CriteriaRegistry,
    chunks: tuple[Chunk, ...],
    counter: TokenCounter | None,
    selection: SelectionConfig,
) -> dict:
    queries = {row.criterion_id: row.query for row in registry.criteria}
    result = pack_acquired(
        acquired,
        strategy=UNITS,
        max_chars=max_chars,
        config=packing,
        applicable_criterion_ids=applicable,
        criterion_queries=queries,
        core_keys=core_policy_keys(registry.universal_policy),
        criterion_order=tuple(row.criterion_id for row in registry.criteria),
        chunks=chunks,
    )
    before = score_evidence_set(scenario, acquired)
    after = score_units(scenario, result.packed)
    assess_keys = policy_keys(registry.universal_policy)
    active = active_assessment_ids(applicable, registry)
    criterion_cov = active_criterion_coverage_rate(
        result.packed,
        active_assessment=active,
        assessment_policy_keys=assess_keys,
        policy_covers=selection.assessment_policy_covers,
    )
    missing = []
    acquired_keys = {(item.document_id, item.section_path) for item in acquired}
    for document_id, section_path in after.missing_primary:
        if (document_id, section_path) not in acquired_keys:
            missing.append(
                {
                    "document_id": document_id,
                    "section_path": section_path,
                    "stage": "acquisition",
                    "failure": "acquisition_miss",
                }
            )
            continue
        missing.append(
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
    packed_chars = sum(unit.packed_char_count for unit in result.packed)
    return {
        "scenario_id": scenario.scenario_id,
        "strategy": UNITS,
        "acquired_coverage": round(before.coverage, 4),
        "acquired_complete": before.complete,
        "packed_coverage": round(after.coverage, 4),
        "packed_complete": after.complete,
        "any_evidence": after.any_evidence,
        "active_criterion_coverage": round(criterion_cov, 4),
        "n_active_assessment_criteria": len(active),
        "n_units": len(result.packed),
        "n_source_sections": len({unit.key() for unit in result.packed}),
        "packed_chars": packed_chars,
        "assessment_policy_chars": 0,
        "assessment_evidence_chars": packed_chars,
        "generation_policy_chars": 0,
        "efficiency": round(evidence_efficiency(after.n_primary_present, packed_chars), 8),
        "normative_preservation": round(
            preservation_rate(acquired, result.packed, role="normative"), 4
        ),
        "complementary_preservation": round(
            preservation_rate(acquired, result.packed, role="complementary"), 4
        ),
        "tokens": tokens,
        "missing": missing,
        "packed_unit_ids": [unit.evidence_unit_id for unit in result.packed],
        "units": _unit_preview(result.packed),
    }


def _aware_row(
    *,
    scenario: RequestScenario,
    acquired: tuple[EvidenceItem, ...],
    applicable: tuple[str, ...],
    max_chars: int,
    packing: PackingConfig,
    selection: SelectionConfig,
    registry: CriteriaRegistry,
    chunks: tuple[Chunk, ...],
    counter: TokenCounter | None,
) -> dict:
    result = select_assessment_context(
        acquired,
        max_chars=max_chars,
        packing=packing,
        selection=selection,
        registry=registry,
        applicable_criterion_ids=applicable,
        chunks=chunks,
    )
    packed = result.assessment_packed
    before = score_evidence_set(scenario, acquired)
    after = score_units(scenario, packed)
    assess_keys = policy_keys(registry.universal_policy)
    active = active_assessment_ids(applicable, registry)
    criterion_cov = active_criterion_coverage_rate(
        packed,
        active_assessment=active,
        assessment_policy_keys=assess_keys,
        policy_covers=selection.assessment_policy_covers,
    )
    missing = []
    acquired_keys = {(item.document_id, item.section_path) for item in acquired}
    for document_id, section_path in after.missing_primary:
        if (document_id, section_path) not in acquired_keys:
            missing.append(
                {
                    "document_id": document_id,
                    "section_path": section_path,
                    "stage": "acquisition",
                    "failure": "acquisition_miss",
                }
            )
            continue
        missing.append(
            {
                "document_id": document_id,
                "section_path": section_path,
                "stage": "packing",
                "failure": classify_selection_loss(
                    document_id=document_id,
                    section_path=section_path,
                    packed=packed,
                    evicted=result.evicted_assessment,
                    eviction_reasons=result.eviction_reasons,
                    generation_policy=result.generation_policy,
                    review=scenario.review,
                ),
            }
        )
    tokens = separated_token_report(
        fields=scenario.fields,
        assessment_policy=result.assessment_policy,
        assessment_evidence=result.assessment_evidence,
        generation_policy=result.generation_policy,
        config=packing,
        counter=counter,
    )
    packed_chars = result.used_assessment_chars
    gen_chars = sum(unit.packed_char_count for unit in result.generation_policy)
    policy_chars = sum(unit.packed_char_count for unit in result.assessment_policy)
    evidence_chars = sum(unit.packed_char_count for unit in result.assessment_evidence)
    return {
        "scenario_id": scenario.scenario_id,
        "strategy": result.strategy,
        "acquired_coverage": round(before.coverage, 4),
        "acquired_complete": before.complete,
        "packed_coverage": round(after.coverage, 4),
        "packed_complete": after.complete,
        "any_evidence": after.any_evidence,
        "active_criterion_coverage": round(criterion_cov, 4),
        "n_active_assessment_criteria": len(active),
        "n_units": len(packed),
        "n_source_sections": len({unit.key() for unit in packed}),
        "packed_chars": packed_chars,
        "assessment_policy_chars": policy_chars,
        "assessment_evidence_chars": evidence_chars,
        "generation_policy_chars": gen_chars,
        "generation_policy_sections": sorted({unit.section_path for unit in result.generation_policy}),
        "efficiency": round(evidence_efficiency(after.n_primary_present, packed_chars or 1), 8),
        "normative_preservation": round(
            preservation_rate(acquired, packed, role="normative"), 4
        ),
        "complementary_preservation": round(
            preservation_rate(acquired, packed, role="complementary"), 4
        ),
        "tokens": tokens,
        "missing": missing,
        "packed_unit_ids": [unit.evidence_unit_id for unit in packed],
        "units": _unit_preview(packed),
        "generation_policy_units": _unit_preview(result.generation_policy),
        "_packed_units": packed,
    }


def _aggregate_selection_rows(rows: list[dict], *, total_primary: int) -> dict:
    n = len(rows) or 1
    packing_loss_n = 0
    acquisition_miss_n = 0
    loss_tags: dict[str, int] = {}
    complete = 0
    any_ev = 0
    cov = 0.0
    criterion_cov = 0.0
    chars: list[int] = []
    policy_chars: list[int] = []
    evidence_chars: list[int] = []
    gen_chars: list[int] = []
    units: list[int] = []
    sections: list[int] = []
    token_values: list[int] = []
    total_est: list[int] = []
    combined_est: list[int] = []
    gen_tok: list[int] = []
    efficiencies: list[float] = []
    norm_p: list[float] = []
    comp_p: list[float] = []
    fits = 0
    fits_combined = 0
    token_available = False
    for row in rows:
        cov += row["packed_coverage"]
        complete += int(row["packed_complete"])
        any_ev += int(row["any_evidence"])
        criterion_cov += row["active_criterion_coverage"]
        chars.append(row["packed_chars"])
        policy_chars.append(row["assessment_policy_chars"])
        evidence_chars.append(row["assessment_evidence_chars"])
        gen_chars.append(row["generation_policy_chars"])
        units.append(row["n_units"])
        sections.append(row["n_source_sections"])
        efficiencies.append(row["efficiency"])
        norm_p.append(row["normative_preservation"])
        comp_p.append(row["complementary_preservation"])
        packing_loss_n += sum(1 for miss in row["missing"] if miss["stage"] == "packing")
        acquisition_miss_n += sum(1 for miss in row["missing"] if miss["stage"] == "acquisition")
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
            gen = (tok.get("generation_policy") or {}).get("tokens")
            if gen is not None:
                gen_tok.append(int(gen))
            if tok.get("estimated_combined_total_tokens") is not None:
                combined_est.append(int(tok["estimated_combined_total_tokens"]))
            if tok.get("fits_combined_context"):
                fits_combined += 1
    present = total_primary - packing_loss_n - acquisition_miss_n
    return {
        "full_evidence_set_coverage": present / total_primary if total_primary else 0.0,
        "mean_scenario_coverage": cov / n,
        "complete_scenario_rate": complete / n,
        "any_evidence_rate": any_ev / n,
        "mean_active_criterion_coverage": round(criterion_cov / n, 4),
        "chars": size_stats(chars),
        "assessment_policy_chars": size_stats(policy_chars),
        "assessment_evidence_chars": size_stats(evidence_chars),
        "generation_policy_chars": size_stats(gen_chars),
        "tokens_packed": size_stats(token_values) if token_available else None,
        "estimated_total_tokens": size_stats(total_est) if total_est else None,
        "generation_policy_tokens": size_stats(gen_tok) if gen_tok else None,
        "estimated_combined_total_tokens": size_stats(combined_est) if combined_est else None,
        "mean_units": round(sum(units) / n, 3),
        "mean_source_sections": round(sum(sections) / n, 3),
        "mean_efficiency": round(sum(efficiencies) / n, 8),
        "mean_normative_preservation": round(sum(norm_p) / n, 4),
        "mean_complementary_preservation": round(sum(comp_p) / n, 4),
        "packing_gold_losses": packing_loss_n,
        "acquisition_gold_misses": acquisition_miss_n,
        "packing_loss_tags": loss_tags,
        "n_fits_4096_assessment": fits if token_available else None,
        "n_fits_4096_combined": fits_combined if combined_est else None,
        "token_count_available": token_available,
    }


def evaluate_context_selection(
    gold: RequestGoldSet,
    chunks: tuple[Chunk, ...],
    registry: CriteriaRegistry,
    packing: PackingConfig,
    selection: SelectionConfig,
    *,
    budgets: tuple[int, ...] | None = None,
    counter: TokenCounter | None = None,
    index: LexicalIndex | None = None,
) -> dict:
    lex = index or build_lexical_index(chunks)
    use_budgets = budgets or selection.character_budgets
    total_primary = sum(len(scenario.primary()) for scenario in gold.scenarios)
    acquired_by_id: dict[str, tuple[EvidenceItem, ...]] = {}
    applicable_by_id: dict[str, tuple[str, ...]] = {}
    acquired_rows = []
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

    def public_row(row: dict) -> dict:
        return {
            k: row[k]
            for k in row
            if not k.startswith("_")
        }

    report: dict = {
        "benchmark": "request_style_context_selection",
        "selection_set_id": selection.selection_set_id,
        "packing_set_id": packing.packing_set_id,
        "criteria_set_id": registry.criteria_set_id,
        "responsibilities_set_id": registry.responsibilities_set_id,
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
        "gold_includes_anexo_i_art3": False,
        "runs": [],
        "nested_budget_diagnostics": [],
    }
    art3 = "ANEXO I (RATC) > Art. 3º"
    report["gold_includes_anexo_i_art3"] = any(
        art3 in target.section_path
        for scenario in gold.scenarios
        for target in scenario.relevant
    )
    aware_packed_by_budget: dict[int, dict[str, tuple[EvidenceUnit, ...]]] = {}
    for strategy in selection.strategies:
        for budget in use_budgets:
            if strategy == "criterion_evidence_unit":
                rows = [
                    _greedy_row(
                        scenario=scenario,
                        acquired=acquired_by_id[scenario.scenario_id],
                        applicable=applicable_by_id[scenario.scenario_id],
                        max_chars=budget,
                        packing=packing,
                        registry=registry,
                        chunks=chunks,
                        counter=counter,
                        selection=selection,
                    )
                    for scenario in gold.scenarios
                ]
            else:
                rows = [
                    _aware_row(
                        scenario=scenario,
                        acquired=acquired_by_id[scenario.scenario_id],
                        applicable=applicable_by_id[scenario.scenario_id],
                        max_chars=budget,
                        packing=packing,
                        selection=selection,
                        registry=registry,
                        chunks=chunks,
                        counter=counter,
                    )
                    for scenario in gold.scenarios
                ]
                aware_packed_by_budget[budget] = {
                    row["scenario_id"]: row["_packed_units"] for row in rows
                }
            report["runs"].append(
                {
                    "strategy": strategy,
                    "max_evidence_chars": budget,
                    "overall": _aggregate_selection_rows(rows, total_primary=total_primary),
                    "incomplete_ids": [
                        row["scenario_id"] for row in rows if not row["packed_complete"]
                    ],
                    "per_scenario": [public_row(row) for row in rows],
                }
            )
    ordered = list(use_budgets)
    for prev, nxt in zip(ordered, ordered[1:]):
        if prev not in aware_packed_by_budget or nxt not in aware_packed_by_budget:
            continue
        replacements = []
        subset_ok = 0
        for scenario in gold.scenarios:
            diag = _nested_replacements(
                aware_packed_by_budget[prev][scenario.scenario_id],
                aware_packed_by_budget[nxt][scenario.scenario_id],
            )
            if diag["subset_monotonic"]:
                subset_ok += 1
            if not diag["subset_monotonic"]:
                replacements.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "from_budget": prev,
                        "to_budget": nxt,
                        **diag,
                    }
                )
        report["nested_budget_diagnostics"].append(
            {
                "from_budget": prev,
                "to_budget": nxt,
                "n_subset_monotonic": subset_ok,
                "n_scenarios": len(gold.scenarios),
                "n_replacements": len(replacements),
                "replacements": replacements,
            }
        )
    return report
