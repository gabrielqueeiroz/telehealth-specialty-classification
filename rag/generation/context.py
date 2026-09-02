"""Build packed grounded context for generation (no gold, no scenario ids)."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rag.chunk.types import Chunk
from rag.eval.request_query import RequestFields
from rag.generation.citations import CitationMap, assign_citations
from rag.generation.policy import select_generation_policy
from rag.generation.preflight import preflight_budget
from rag.generation.schemas import CONTEXT_TOKEN_BUDGET_V1, GenerationConfig
from rag.generation.serialize import make_unit_cost_fn
from rag.packing.pack import items_to_units
from rag.packing.responsibilities import GENERATION_POLICY, partition_units, policy_keys
from rag.packing.schema import PackingConfig
from rag.packing.select import SeparatedContext, select_assessment_context, select_assessment_context_tokens
from rag.packing.select_schema import SelectionConfig
from rag.packing.tokens import TokenCounter
from rag.retrieval.assemble import assemble_acquired_evidence
from rag.retrieval.schema import CriteriaRegistry
from rag.retrieve.lexical import LexicalIndex


@dataclass(frozen=True)
class GroundedInput:
    fields: RequestFields
    context: SeparatedContext
    citations: CitationMap
    labeled_units: tuple
    applicable_criterion_ids: tuple[str, ...]
    preflight: dict | None = None
    acquired_n: int = 0


def _generation_policy_units(
    items,
    *,
    packing: PackingConfig,
    registry: CriteriaRegistry,
    chunks: tuple[Chunk, ...],
    mode: str,
):
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    whole = items_to_units(items, extract=False, config=packing, chunks_by_id=chunks_by_id)
    groups = partition_units(
        whole,
        assessment_policy_keys=policy_keys(registry.universal_policy),
        generation_policy_keys=policy_keys(registry.generation_policy),
    )
    return select_generation_policy(groups[GENERATION_POLICY], mode=mode)


def build_grounded_input(
    fields: RequestFields,
    *,
    chunks: tuple[Chunk, ...],
    index: LexicalIndex,
    registry: CriteriaRegistry,
    packing: PackingConfig,
    selection: SelectionConfig,
    config: GenerationConfig,
    counter: TokenCounter | None = None,
) -> GroundedInput:
    assembled = assemble_acquired_evidence(
        fields, index=index, chunks=chunks, registry=registry
    )
    gen_policy = _generation_policy_units(
        assembled.before_budget,
        packing=packing,
        registry=registry,
        chunks=chunks,
        mode=config.generation_policy_mode,
    )
    preflight = None
    if config.context_selection_mode == CONTEXT_TOKEN_BUDGET_V1:
        if counter is None:
            raise ValueError("Qwen token counter required for token_budget_v1")
        # v4 must not expand the knapsack. A shorter instruction would raise
        # available_assessment_tokens and pack extra units, overflowing the
        # frozen 4096-384-64 envelope. Measure the fixed prompt with the v3
        # envelope so packed evidence stays identical to v3-token.
        budget_config = config
        if config.prompt_version == "assist_grounded_v4":
            budget_config = replace(config, prompt_version="assist_grounded_v3")
        preflight = preflight_budget(
            fields,
            generation_policy=gen_policy,
            config=budget_config,
            counter=counter,
            safety_margin_tokens=config.safety_margin_tokens,
        )
        available = int(preflight["available_assessment_tokens"])
        cost_fn = make_unit_cost_fn(counter, config.evidence_serialization)
        separated = select_assessment_context_tokens(
            assembled.before_budget,
            max_tokens=max(1, available),
            cost_fn=cost_fn,
            packing=packing,
            selection=selection,
            registry=registry,
            applicable_criterion_ids=assembled.applicable_criterion_ids,
            chunks=chunks,
            generation_policy=gen_policy,
        )
    else:
        separated = select_assessment_context(
            assembled.before_budget,
            max_chars=config.assessment_budget_chars,
            packing=packing,
            selection=selection,
            registry=registry,
            applicable_criterion_ids=assembled.applicable_criterion_ids,
            chunks=chunks,
        )
        if config.generation_policy_mode != "full":
            separated = replace(separated, generation_policy=gen_policy)
    labeled, citations = assign_citations(separated)
    return GroundedInput(
        fields=fields,
        context=separated,
        citations=citations,
        labeled_units=labeled,
        applicable_criterion_ids=assembled.applicable_criterion_ids,
        preflight=preflight,
        acquired_n=len(assembled.before_budget),
    )
