"""Exact ChatML preflight for token-aware assessment selection.

Pass/fail uses the local Qwen tokenizer on the rendered Qwen2.5 ChatML
string. Character counts are never used as the envelope gate.

Frozen safety margin: 64 tokens, chosen before the 18-scenario evaluation.
Covers non-additive BPE, E00 vs E# digit variance, and the allowed-ID line
growing when assessment units are inserted.
"""

from __future__ import annotations

from rag.eval.request_query import RequestFields
from rag.generation.chat_template import render_qwen_chat
from rag.generation.citations import CitationMap, assign_citations
from rag.generation.prompt import build_messages
from rag.generation.schemas import GenerationConfig
from rag.packing.select import SeparatedContext
from rag.packing.tokens import TokenCounter, count_tokens
from rag.packing.units import EvidenceUnit

SAFETY_MARGIN_TOKENS = 64
TOKEN_BUDGET_V1 = "token_budget_v1"


def empty_assessment_context(
    *,
    generation_policy: tuple[EvidenceUnit, ...],
) -> SeparatedContext:
    """Context used to measure the non-assessment prompt (no Art. 2º, no evidence)."""
    return SeparatedContext(
        strategy=TOKEN_BUDGET_V1,
        max_chars=0,
        assessment_policy=(),
        assessment_evidence=(),
        generation_policy=generation_policy,
        evicted_assessment=(),
        eviction_reasons=(),
        used_assessment_chars=0,
        max_tokens=0,
        used_assessment_tokens=0,
        cost_kind="tokens",
    )


def render_fixed_prompt(
    fields: RequestFields,
    *,
    generation_policy: tuple[EvidenceUnit, ...],
    config: GenerationConfig,
) -> tuple[str, list[dict[str, str]], CitationMap]:
    context = empty_assessment_context(generation_policy=generation_policy)
    labeled, citations = assign_citations(context)
    messages = build_messages(
        fields, labeled_units=labeled, citations=citations, config=config
    )
    rendered = render_qwen_chat(messages, add_generation_prompt=True)
    return rendered, messages, citations


def available_assessment_tokens(
    *,
    fixed_rendered_tokens: int,
    context_tokens: int,
    reserved_output_tokens: int,
    safety_margin_tokens: int,
) -> int:
    if safety_margin_tokens < 0:
        raise ValueError("safety_margin_tokens must be >= 0")
    return int(context_tokens) - int(fixed_rendered_tokens) - int(reserved_output_tokens) - int(safety_margin_tokens)


def envelope_holds(
    *,
    rendered_prompt_tokens: int,
    reserved_output_tokens: int,
    safety_margin_tokens: int,
    context_tokens: int,
) -> bool:
    return (
        int(rendered_prompt_tokens) + int(reserved_output_tokens) + int(safety_margin_tokens)
        <= int(context_tokens)
    )


def preflight_budget(
    fields: RequestFields,
    *,
    generation_policy: tuple[EvidenceUnit, ...],
    config: GenerationConfig,
    counter: TokenCounter,
    safety_margin_tokens: int = SAFETY_MARGIN_TOKENS,
) -> dict:
    if counter is None:
        raise ValueError("Qwen token counter required for preflight")
    rendered, messages, _citations = render_fixed_prompt(
        fields, generation_policy=generation_policy, config=config
    )
    fixed = count_tokens(rendered, counter)
    if fixed is None:
        raise ValueError("Qwen token counter required for preflight")
    reserved = config.reserved_output_tokens
    ctx = config.generation_context_tokens
    available = available_assessment_tokens(
        fixed_rendered_tokens=fixed,
        context_tokens=ctx,
        reserved_output_tokens=reserved,
        safety_margin_tokens=safety_margin_tokens,
    )
    return {
        "safety_margin_tokens": safety_margin_tokens,
        "fixed_rendered_tokens": fixed,
        "reserved_output_tokens": reserved,
        "generation_context_tokens": ctx,
        "available_assessment_tokens": available,
        "fixed_envelope_ok": envelope_holds(
            rendered_prompt_tokens=fixed,
            reserved_output_tokens=reserved,
            safety_margin_tokens=safety_margin_tokens,
            context_tokens=ctx,
        ),
        "rendered_fixed_prompt": rendered,
        "n_fixed_messages": len(messages),
    }
