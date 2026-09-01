"""Thin adapter over the existing llama.cpp HTTP client.

Reuses `teleconsultations.slm_benchmark_specialty_prompt.call_llama_cpp_chat`
without modifying research modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

from teleconsultations.slm_benchmark_specialty_prompt import (
    call_llama_cpp_chat,
    completion_url_to_chat_url,
)


class LlamaCppUnavailableError(Exception):
    """llama.cpp server is unreachable or returned a transport error."""


class LlamaCppTimeoutError(Exception):
    """llama.cpp request timed out."""


@dataclass(frozen=True)
class LlamaCppResult:
    content: str
    latency_ms: float


def _as_completion_url(llama_url: str) -> str:
    """Normalize env URL to the form expected by call_llama_cpp_chat."""
    base = llama_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        root = base[: -len("/v1/chat/completions")]
        return f"{root}/completion"
    if base.endswith("/completion"):
        return base
    return f"{base}/completion"


def health_url(llama_url: str) -> str:
    completion = _as_completion_url(llama_url)
    parts = urlsplit(completion)
    # drop path after host; llama.cpp exposes /health at server root
    root = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    return urljoin(root + "/", "health")


def check_llama_reachable(llama_url: str, *, timeout_s: float = 2.0) -> bool:
    try:
        resp = requests.get(health_url(llama_url), timeout=timeout_s)
        return resp.status_code < 500
    except requests.RequestException:
        return False


def chat_completion(
    *,
    llama_url: str,
    messages: list[dict[str, str]],
    timeout_s: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    force_json_object: bool = True,
) -> LlamaCppResult:
    """Call llama.cpp; map transport failures to typed exceptions.

    Does not interpret clinical abstention — that belongs to the parser.
    """
    completion_url = _as_completion_url(llama_url)
    # Ensure chat URL is well-formed even if caller passed a bare host
    _ = completion_url_to_chat_url(completion_url)

    content, latency_ms, timed_out = call_llama_cpp_chat(
        completion_url=completion_url,
        messages=messages,
        timeout_s=timeout_s,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        force_json_object=force_json_object,
    )

    if timed_out or content == "REQUEST_TIMEOUT":
        raise LlamaCppTimeoutError("llama.cpp request timed out")

    if isinstance(content, str) and content.startswith("REQUEST_ERROR:"):
        raise LlamaCppUnavailableError(content)

    return LlamaCppResult(content=str(content), latency_ms=float(latency_ms))


def chat_url_for_logging(llama_url: str) -> str:
    """Host/path only — never includes prompts."""
    return completion_url_to_chat_url(_as_completion_url(llama_url))
