"""Token-envelope helpers for grounded generation (no Hub download)."""

from __future__ import annotations

from rag.generation.schemas import GenerationConfig
from rag.packing.tokens import TokenCounter, count_tokens


def envelope_from_parts(prompt: str, config: GenerationConfig, counter: TokenCounter | None) -> dict:
    prompt_tokens = count_tokens(prompt, counter)
    total = None
    envelope_ok = None
    max_out = config.decoding.max_tokens
    if prompt_tokens is not None:
        total = prompt_tokens + max_out
        envelope_ok = total <= config.generation_context_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "reserved_output_tokens": config.reserved_output_tokens,
        "configured_max_tokens": max_out,
        "estimated_total_tokens": total,
        "generation_context_tokens": config.generation_context_tokens,
        "fits_context": envelope_ok,
        "envelope_ok": envelope_ok,
    }
