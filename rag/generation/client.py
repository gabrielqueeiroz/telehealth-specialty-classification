"""llama.cpp chat client for grounded generation (does not import serving)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

from rag.generation.schemas import (
    CONSTRAINED_JSON_OBJECT,
    CONSTRAINED_JSON_SCHEMA,
    DecodingConfig,
)

DEFAULT_LLAMA_URL = "http://127.0.0.1:8084/completion"


class GenerationLlamaError(Exception):
    """llama.cpp transport or timeout failure."""


@dataclass(frozen=True)
class LlamaGenerationResult:
    content: str
    latency_ms: float
    timed_out: bool
    error: str | None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def _as_completion_url(llama_url: str) -> str:
    base = llama_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return f"{base[: -len('/v1/chat/completions')]}/completion"
    if base.endswith("/completion"):
        return base
    return f"{base}/completion"


def _chat_url(completion_url: str) -> str:
    if completion_url.endswith("/completion"):
        return completion_url[: -len("/completion")] + "/v1/chat/completions"
    return completion_url.rstrip("/") + "/v1/chat/completions"


def health_url(llama_url: str) -> str:
    completion = _as_completion_url(llama_url)
    parts = urlsplit(completion)
    root = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    return urljoin(root + "/", "health")


def resolve_llama_url() -> str:
    return os.getenv("LLAMA_URL", DEFAULT_LLAMA_URL).rstrip("/")


def check_llama_reachable(llama_url: str | None = None, *, timeout_s: float = 2.0) -> bool:
    url = llama_url or resolve_llama_url()
    try:
        resp = requests.get(health_url(url), timeout=timeout_s)
        return resp.status_code < 500
    except requests.RequestException:
        return False


def chat_completion(
    *,
    messages: list[dict[str, str]],
    decoding: DecodingConfig,
    llama_url: str | None = None,
) -> LlamaGenerationResult:
    """Call llama.cpp chat completions. Does not parse clinical content."""
    completion_url = _as_completion_url(llama_url or resolve_llama_url())
    chat_url = _chat_url(completion_url)
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": decoding.temperature,
        "top_p": decoding.top_p,
        "max_tokens": decoding.max_tokens,
        "stream": False,
        "seed": decoding.seed,
    }
    if decoding.top_k > 0:
        payload["top_k"] = decoding.top_k
    if decoding.constrained_decoding == CONSTRAINED_JSON_SCHEMA:
        from rag.generation.json_schema import openai_json_schema_response_format

        payload["response_format"] = openai_json_schema_response_format()
    elif decoding.constrained_decoding == CONSTRAINED_JSON_OBJECT or decoding.force_json_object:
        payload["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    try:
        resp = requests.post(chat_url, json=payload, timeout=decoding.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        content = ""
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
            if not content.strip():
                content = str(choices[0].get("text") or "")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_n = usage.get("prompt_tokens")
        completion_n = usage.get("completion_tokens")
        if prompt_n is None:
            prompt_n = data.get("tokens_evaluated")
        if completion_n is None:
            completion_n = data.get("tokens_predicted")
        return LlamaGenerationResult(
            content=str(content),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            timed_out=False,
            error=None,
            prompt_tokens=int(prompt_n) if prompt_n is not None else None,
            completion_tokens=int(completion_n) if completion_n is not None else None,
        )
    except requests.Timeout:
        return LlamaGenerationResult(
            content="",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            timed_out=True,
            error="timeout",
        )
    except requests.RequestException as exc:
        return LlamaGenerationResult(
            content="",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            timed_out=False,
            error=str(exc),
        )
