"""Qwen2.5 ChatML rendering for exact prompt token counts.

Matches the Hugging Face Qwen2.5-Instruct chat template used by llama.cpp
when ``add_generation_prompt`` is true. Does not download. Not a gold lookup.
"""

from __future__ import annotations

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_SYSTEM = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)


def render_qwen_chat(
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Return the exact ChatML string sent to the model (generation prompt included)."""
    parts: list[str] = []
    if messages and messages[0].get("role") != "system":
        parts.append(f"{IM_START}system\n{DEFAULT_SYSTEM}{IM_END}\n")
    for message in messages:
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)
