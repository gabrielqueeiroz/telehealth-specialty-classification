"""Token-aware assessment-context evaluation (no llama.cpp, no gold in the selector)."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from rag.chunk.persist import load_parsed_chunks
from rag.eval.assembly_metrics import score_evidence_set
from rag.eval.packing_metrics import size_stats, score_units
from rag.eval.request_gold import load_request_gold
from rag.generation.context import build_grounded_input
from rag.generation.generate import token_report_for_messages
from rag.generation.preflight import SAFETY_MARGIN_TOKENS, envelope_holds
from rag.generation.prompt import build_messages, prompt_section_texts
from rag.generation.schemas import (
    CONTEXT_TOKEN_BUDGET_V1,
    DEFAULT_GENERATION_CONFIG_PATH,
    load_generation_config,
)
from rag.generation.serialize import SERIALIZATION_V3_COMPACT, SERIALIZATION_V3_FULL
from rag.generation.policy import POLICY_ART3_ITEM_IV, POLICY_FULL
from rag.index.build import CORPUS_IDS
from rag.packing.responsibilities import active_assessment_ids, active_criterion_coverage_rate, policy_keys
from rag.packing.schema import load_packing_config
from rag.packing.select import select_assessment_context
from rag.packing.select_schema import load_selection_config
from rag.packing.tokens import load_qwen_token_counter
from rag.retrieval.assemble import assemble_acquired_evidence
from rag.retrieval.schema import load_criteria_registry
from rag.retrieve.lexical import build_lexical_index

VARIANTS = (
    {
        "id": "full_art3_v3_full",
        "evidence_serialization": SERIALIZATION_V3_FULL,
        "generation_policy_mode": POLICY_FULL,
        "preference": 1,
    },
    {
        "id": "full_art3_v3_compact",
        "evidence_serialization": SERIALIZATION_V3_COMPACT,
        "generation_policy_mode": POLICY_FULL,
        "preference": 2,
    },
    {
        "id": "art3_item_iv_v3_full",
        "evidence_serialization": SERIALIZATION_V3_FULL,
        "generation_policy_mode": POLICY_ART3_ITEM_IV,
        "preference": 3,
    },
    {
        "id": "art3_item_iv_v3_compact",
        "evidence_serialization": SERIALIZATION_V3_COMPACT,
        "generation_policy_mode": POLICY_ART3_ITEM_IV,
        "preference": 4,
    },
)


def _variant_config(base, variant: dict):
    return replace(
        base,
        context_selection_mode=CONTEXT_TOKEN_BUDGET_V1,
        safety_margin_tokens=SAFETY_MARGIN_TOKENS,
        evidence_serialization=variant["evidence_serialization"],
        generation_policy_mode=variant["generation_policy_mode"],
    )


def _coverage_row(scenario, packed, acquired, applicable, registry, selection) -> dict:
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
    return {
        "acquired_coverage": round(before.coverage, 4),
        "acquired_complete": before.complete,
        "packed_coverage": round(after.coverage, 4),
        "packed_complete": after.complete,
        "active_criterion_coverage": round(criterion_cov, 4),
        "n_active_assessment_criteria": len(active),
        "missing_primary_after": [f"{d}|{s}" for d, s in after.missing_primary],
    }


def evaluate_token_budget(*, repo_root: Path, counter=None) -> dict:
    chunks = load_parsed_chunks(repo_root=repo_root, document_ids=CORPUS_IDS)
    if not chunks:
        raise RuntimeError("no parsed chunks; run python -m rag.chunk --all")
    gold = load_request_gold()
    packing = load_packing_config()
    selection = load_selection_config()
    registry = load_criteria_registry()
    index = build_lexical_index(chunks)
    tok = counter if counter is not None else load_qwen_token_counter()
    if tok is None:
        raise RuntimeError("Qwen tokenizer.json not available (no download)")
    base = load_generation_config(DEFAULT_GENERATION_CONFIG_PATH.with_name("config_v3.yaml"))
    char_rows = []
    for scenario in gold.scenarios:
        assembled = assemble_acquired_evidence(
            scenario.fields, index=index, chunks=chunks, registry=registry
        )
        char_ctx = select_assessment_context(
            assembled.before_budget,
            max_chars=base.assessment_budget_chars,
            packing=packing,
            selection=selection,
            registry=registry,
            applicable_criterion_ids=assembled.applicable_criterion_ids,
            chunks=chunks,
        )
        cov = _coverage_row(
            scenario,
            char_ctx.assessment_packed,
            assembled.before_budget,
            assembled.applicable_criterion_ids,
            registry,
            selection,
        )
        char_rows.append({"scenario_id": scenario.scenario_id, **cov, "used_assessment_chars": char_ctx.used_assessment_chars})

    variant_reports = []
    for variant in VARIANTS:
        print(f"token-budget variant {variant['id']}", file=sys.stderr, flush=True)
        cfg = _variant_config(base, variant)
        rows = []
        n_ok = 0
        for i, scenario in enumerate(gold.scenarios, start=1):
            print(
                f"  {i}/{len(gold.scenarios)} {scenario.scenario_id}",
                file=sys.stderr,
                flush=True,
            )
            assembled = assemble_acquired_evidence(
                scenario.fields, index=index, chunks=chunks, registry=registry
            )
            grounded = build_grounded_input(
                scenario.fields,
                chunks=chunks,
                index=index,
                registry=registry,
                packing=packing,
                selection=selection,
                config=cfg,
                counter=tok,
            )
            messages = build_messages(
                scenario.fields,
                labeled_units=grounded.labeled_units,
                citations=grounded.citations,
                config=cfg,
            )
            sections = prompt_section_texts(
                scenario.fields,
                labeled_units=grounded.labeled_units,
                citations=grounded.citations,
                config=cfg,
            )
            tokens = token_report_for_messages(
                messages=messages,
                sections=sections,
                config=cfg,
                counter=tok,
                preflight=grounded.preflight,
                labeled_units=grounded.labeled_units,
            )
            rendered = int(tokens["rendered_prompt_tokens"])
            ok = bool(tokens["envelope_ok"]) and envelope_holds(
                rendered_prompt_tokens=rendered,
                reserved_output_tokens=cfg.reserved_output_tokens,
                safety_margin_tokens=cfg.safety_margin_tokens,
                context_tokens=cfg.generation_context_tokens,
            )
            if ok:
                n_ok += 1
            used_tokens = grounded.context.used_assessment_tokens
            available = (grounded.preflight or {}).get("available_assessment_tokens")
            over = (
                used_tokens is not None
                and available is not None
                and used_tokens > available
            )
            cov = _coverage_row(
                scenario,
                grounded.context.assessment_packed,
                assembled.before_budget,
                grounded.applicable_criterion_ids,
                registry,
                selection,
            )
            e_ids = [cid for cid, _u in grounded.labeled_units if cid.startswith("E")]
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "envelope_ok": ok,
                    "rendered_prompt_tokens": rendered,
                    "fixed_rendered_tokens": (grounded.preflight or {}).get("fixed_rendered_tokens"),
                    "available_assessment_tokens": available,
                    "used_assessment_tokens": used_tokens,
                    "used_assessment_chars": grounded.context.used_assessment_chars,
                    "assessment_tokens": tokens.get("assessment_tokens"),
                    "assessment_raw_text_tokens": tokens.get("assessment_raw_text_tokens"),
                    "assessment_metadata_tokens": tokens.get("assessment_metadata_tokens"),
                    "assessment_rendered_unit_tokens": tokens.get("assessment_rendered_unit_tokens"),
                    "generation_policy_tokens": tokens.get("generation_policy_tokens"),
                    "request_tokens": tokens.get("request_tokens"),
                    "safety_margin_tokens": cfg.safety_margin_tokens,
                    "reserved_output_tokens": cfg.reserved_output_tokens,
                    "token_budget_overrun": over,
                    "n_e_ids": len(e_ids),
                    "citation_ids": [cid for cid, _u in grounded.labeled_units],
                    **cov,
                }
            )
        packed_cov = [row["packed_coverage"] for row in rows]
        acquired_cov = [row["acquired_coverage"] for row in rows]
        complete = sum(1 for row in rows if row["packed_complete"])
        acquired_complete = sum(1 for row in rows if row["acquired_complete"])
        active = [row["active_criterion_coverage"] for row in rows]
        variant_reports.append(
            {
                "variant_id": variant["id"],
                "preference": variant["preference"],
                "evidence_serialization": variant["evidence_serialization"],
                "generation_policy_mode": variant["generation_policy_mode"],
                "safety_margin_tokens": SAFETY_MARGIN_TOKENS,
                "n_envelope_ok": n_ok,
                "n_scenarios": len(rows),
                "all_eighteen_fit": n_ok == len(rows),
                "mean_packed_coverage": round(sum(packed_cov) / len(packed_cov), 4) if packed_cov else 0.0,
                "complete_scenario_rate": round(complete / len(rows), 4) if rows else 0.0,
                "acquired_complete_rate": round(acquired_complete / len(rows), 4) if rows else 0.0,
                "mean_acquired_coverage": round(sum(acquired_cov) / len(acquired_cov), 4) if acquired_cov else 0.0,
                "mean_active_criterion_coverage": round(sum(active) / len(active), 4) if active else 0.0,
                "rendered_prompt_tokens": size_stats([int(r["rendered_prompt_tokens"]) for r in rows]),
                "assessment_metadata_tokens": size_stats(
                    [int(r["assessment_metadata_tokens"] or 0) for r in rows]
                ),
                "assessment_raw_text_tokens": size_stats(
                    [int(r["assessment_raw_text_tokens"] or 0) for r in rows]
                ),
                "per_scenario": rows,
            }
        )

    char_complete = sum(1 for row in char_rows if row["packed_complete"])
    char_cov = [row["packed_coverage"] for row in char_rows]
    chosen = None
    for report in sorted(variant_reports, key=lambda row: row["preference"]):
        if report["all_eighteen_fit"]:
            chosen = report["variant_id"]
            break
    return {
        "benchmark": "token_aware_assessment_context",
        "prompt_version": base.prompt_version,
        "selection_mode": CONTEXT_TOKEN_BUDGET_V1,
        "safety_margin_tokens": SAFETY_MARGIN_TOKENS,
        "reserved_output_tokens": base.reserved_output_tokens,
        "generation_context_tokens": base.generation_context_tokens,
        "character_budget_baseline": {
            "max_chars": base.assessment_budget_chars,
            "mean_packed_coverage": round(sum(char_cov) / len(char_cov), 4) if char_cov else 0.0,
            "complete_scenario_rate": round(char_complete / len(char_rows), 4) if char_rows else 0.0,
            "mean_acquired_coverage": round(
                sum(row["acquired_coverage"] for row in char_rows) / len(char_rows), 4
            )
            if char_rows
            else 0.0,
            "mean_active_criterion_coverage": round(
                sum(row["active_criterion_coverage"] for row in char_rows) / len(char_rows), 4
            )
            if char_rows
            else 0.0,
            "per_scenario": char_rows,
        },
        "variants": variant_reports,
        "chosen_variant_id": chosen,
        "all_eighteen_fit": chosen is not None,
    }
