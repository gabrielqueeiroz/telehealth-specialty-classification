"""Offline grounded generation (no FastAPI, no gold)."""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunk.types import Chunk
from rag.eval.request_query import RequestFields
from rag.generation.chat_template import render_qwen_chat
from rag.generation.citations import mapping_public
from rag.generation.client import LlamaGenerationResult, chat_completion
from rag.generation.context import GroundedInput, build_grounded_input
from rag.generation.parse import parse_generation_content
from rag.generation.preflight import envelope_holds
from rag.generation.prompt import (
    SUPPORTED_PROMPT_VERSIONS,
    build_messages,
    prompt_section_texts,
)
from rag.generation.schemas import CONTEXT_TOKEN_BUDGET_V1, GenerationConfig
from rag.generation.serialize import unit_token_breakdown
from rag.generation.validation import validate_parsed_output
from rag.packing.schema import PackingConfig
from rag.packing.select_schema import SelectionConfig
from rag.packing.tokens import TokenCounter, count_tokens
from rag.retrieval.schema import CriteriaRegistry
from rag.retrieve.lexical import LexicalIndex


@dataclass(frozen=True)
class GenerationRun:
    prompt_version: str
    messages: list[dict[str, str]]
    rendered_prompt: str
    llama: LlamaGenerationResult
    parse_status: str
    parsed: dict | None
    validation: dict
    token_report: dict
    citations: list[dict]
    applicable_criterion_ids: tuple[str, ...]
    envelope_ok: bool


def token_report_for_messages(
    *,
    messages: list[dict[str, str]],
    sections: dict[str, str],
    config: GenerationConfig,
    counter: TokenCounter | None,
    preflight: dict | None = None,
    labeled_units: tuple = (),
) -> dict:
    rendered = render_qwen_chat(messages, add_generation_prompt=True)
    rendered_tokens = count_tokens(rendered, counter)
    request_tokens = count_tokens(sections["request"], counter)
    assessment_tokens = count_tokens(sections["assessment"], counter)
    generation_tokens = count_tokens(sections["generation_policy"], counter)
    system_tokens = count_tokens(sections["system"], counter)
    max_out = config.decoding.max_tokens
    ctx = config.generation_context_tokens
    margin = config.safety_margin_tokens
    total = None
    envelope_ok = None
    if rendered_tokens is not None:
        total = rendered_tokens + max_out
        if config.context_selection_mode == CONTEXT_TOKEN_BUDGET_V1:
            envelope_ok = envelope_holds(
                rendered_prompt_tokens=rendered_tokens,
                reserved_output_tokens=max_out,
                safety_margin_tokens=margin,
                context_tokens=ctx,
            )
        else:
            envelope_ok = total <= ctx
    instruction_tokens = None
    if rendered_tokens is not None and request_tokens is not None and assessment_tokens is not None and generation_tokens is not None:
        instruction_tokens = rendered_tokens - request_tokens - assessment_tokens - generation_tokens
    breakdown = []
    raw_sum = 0
    meta_sum = 0
    rendered_sum = 0
    if counter is not None and config.prompt_version in {"assist_grounded_v3", "assist_grounded_v4"}:
        for citation_id, unit in labeled_units:
            if not str(citation_id).startswith("E"):
                continue
            row = unit_token_breakdown(
                unit,
                counter=counter,
                serialization=config.evidence_serialization,
                citation_id=citation_id,
            )
            breakdown.append(row)
            raw_sum += int(row["raw_text_tokens"] or 0)
            meta_sum += int(row["metadata_tokens"] or 0)
            rendered_sum += int(row["rendered_unit_tokens"] or 0)
    return {
        "tokenizer": "Qwen/Qwen2.5-7B-Instruct" if counter is not None else None,
        "chat_template": "qwen2.5_chatml",
        "request_tokens": request_tokens,
        "assessment_tokens": assessment_tokens,
        "generation_policy_tokens": generation_tokens,
        "instruction_schema_tokens": instruction_tokens,
        "system_tokens": system_tokens,
        "rendered_prompt_tokens": rendered_tokens,
        "prompt_tokens": rendered_tokens,
        "configured_max_tokens": max_out,
        "reserved_output_tokens": config.reserved_output_tokens,
        "safety_margin_tokens": margin,
        "estimated_total_tokens": total,
        "generation_context_tokens": ctx,
        "envelope_ok": envelope_ok,
        "fits_context": envelope_ok,
        "scaffold_placeholder_tokens": config.scaffold_placeholder_tokens,
        "context_selection_mode": config.context_selection_mode,
        "evidence_serialization": config.evidence_serialization,
        "generation_policy_mode": config.generation_policy_mode,
        "constrained_decoding": config.decoding.constrained_decoding,
        "assessment_raw_text_tokens": raw_sum if breakdown else None,
        "assessment_metadata_tokens": meta_sum if breakdown else None,
        "assessment_rendered_unit_tokens": rendered_sum if breakdown else None,
        "per_unit_token_breakdown": breakdown,
        "preflight": None
        if preflight is None
        else {k: v for k, v in preflight.items() if k != "rendered_fixed_prompt"},
        "rendered_prompt": rendered,
    }


def run_generation(
    fields: RequestFields,
    *,
    chunks: tuple[Chunk, ...],
    index: LexicalIndex,
    registry: CriteriaRegistry,
    packing: PackingConfig,
    selection: SelectionConfig,
    config: GenerationConfig,
    counter: TokenCounter | None = None,
    llama_url: str | None = None,
) -> tuple[GroundedInput, GenerationRun]:
    if config.prompt_version not in SUPPORTED_PROMPT_VERSIONS:
        raise ValueError(f"unsupported prompt_version {config.prompt_version!r}")
    grounded = build_grounded_input(
        fields,
        chunks=chunks,
        index=index,
        registry=registry,
        packing=packing,
        selection=selection,
        config=config,
        counter=counter,
    )
    messages = build_messages(
        fields,
        labeled_units=grounded.labeled_units,
        citations=grounded.citations,
        config=config,
    )
    sections = prompt_section_texts(
        fields,
        labeled_units=grounded.labeled_units,
        citations=grounded.citations,
        config=config,
    )
    tokens = token_report_for_messages(
        messages=messages,
        sections=sections,
        config=config,
        counter=counter,
        preflight=grounded.preflight,
        labeled_units=grounded.labeled_units,
    )
    rendered = str(tokens["rendered_prompt"])
    envelope_ok = bool(tokens.get("envelope_ok"))
    if tokens.get("envelope_ok") is False:
        llama = LlamaGenerationResult(
            content="",
            latency_ms=0.0,
            timed_out=False,
            error="envelope_exceeded",
        )
    else:
        llama = chat_completion(
            messages=messages, decoding=config.decoding, llama_url=llama_url
        )
    tokens = {
        **{k: v for k, v in tokens.items() if k != "rendered_prompt"},
        "llama_prompt_tokens": llama.prompt_tokens,
        "llama_completion_tokens": llama.completion_tokens,
        "actual_completion_tokens": llama.completion_tokens,
    }
    parse_status, parsed = parse_generation_content(llama.content)
    if llama.error or llama.timed_out:
        parse_status, parsed = "malformed", None
    v4 = config.prompt_version == "assist_grounded_v4"
    validation = validate_parsed_output(
        parsed,
        citations=grounded.citations,
        parse_status=parse_status,
        schema_id=config.schema_id,
        require_issue_evidence_ids=v4,
        require_needs_review_issues=v4,
    )
    run = GenerationRun(
        prompt_version=config.prompt_version,
        messages=messages,
        rendered_prompt=rendered,
        llama=llama,
        parse_status=parse_status,
        parsed=parsed,
        validation=validation,
        token_report=tokens,
        citations=mapping_public(grounded.citations),
        applicable_criterion_ids=grounded.applicable_criterion_ids,
        envelope_ok=envelope_ok,
    )
    return grounded, run
