"""Optional exact Qwen2.5 tokenizer counts. Never downloads. Not a serving dep."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from rag.eval.request_query import RequestFields, build_request_query
from rag.packing.schema import PackingConfig
from rag.packing.units import EvidenceUnit

QWEN_HF_ID = "Qwen/Qwen2.5-7B-Instruct"
TOKENIZER_BASENAME = "tokenizer.json"


class TokenCounter:
    """Exact Qwen BPE when local files exist; otherwise unavailable."""

    def __init__(self, encode) -> None:
        self._encode = encode

    def count(self, text: str) -> int:
        encoded = self._encode(text)
        ids = getattr(encoded, "ids", encoded)
        return int(len(ids))


def _candidate_tokenizer_files() -> list[Path]:
    env = os.environ.get("RAG_QWEN_TOKENIZER_JSON") or os.environ.get("RAG_QWEN_TOKENIZER_DIR")
    out: list[Path] = []
    if env:
        path = Path(env)
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            out.append(path / TOKENIZER_BASENAME)
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B-Instruct"
    if hub.is_dir():
        out.extend(sorted(hub.glob(f"snapshots/*/{TOKENIZER_BASENAME}")))
    return out


@lru_cache(maxsize=1)
def load_qwen_token_counter() -> TokenCounter | None:
    """Load Qwen2.5-7B-Instruct tokenizer.json from disk only (no Hub fetch)."""
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return None
    for path in _candidate_tokenizer_files():
        if not path.is_file():
            continue
        try:
            tokenizer = Tokenizer.from_file(str(path))
        except Exception:
            continue
        return TokenCounter(tokenizer.encode)
    return None


def count_tokens(text: str, counter: TokenCounter | None) -> int | None:
    if counter is None:
        return None
    return counter.count(text)


def packed_evidence_text(units: tuple[EvidenceUnit, ...]) -> str:
    return "\n\n".join(unit.packed_text for unit in units)


def _piece(text: str, counter: TokenCounter | None) -> dict:
    chars = len(text)
    return {"chars": chars, "tokens": count_tokens(text, counter)}


def separated_token_report(
    *,
    fields: RequestFields,
    assessment_policy: tuple[EvidenceUnit, ...],
    assessment_evidence: tuple[EvidenceUnit, ...],
    generation_policy: tuple[EvidenceUnit, ...],
    config: PackingConfig,
    counter: TokenCounter | None,
    empty_policy: str = "explicit",
) -> dict:
    request_text = build_request_query(fields, empty_policy=empty_policy)
    policy_text = packed_evidence_text(assessment_policy)
    evidence_text = packed_evidence_text(assessment_evidence)
    generation_text = packed_evidence_text(generation_policy)
    assessment_text = packed_evidence_text(assessment_policy + assessment_evidence)
    request_tokens = count_tokens(request_text, counter)
    generation_tokens = count_tokens(generation_text, counter)
    assessment_tokens = count_tokens(assessment_text, counter)
    scaffold = config.scaffold_placeholder_tokens
    reserved = config.reserved_output_tokens
    assessment_total = None
    combined_total = None
    if request_tokens is not None and assessment_tokens is not None:
        assessment_total = request_tokens + scaffold + assessment_tokens + reserved
        if generation_tokens is not None:
            combined_total = assessment_total + generation_tokens
    return {
        "tokenizer": QWEN_HF_ID if counter is not None else None,
        "request": _piece(request_text, counter),
        "assessment_policy": _piece(policy_text, counter),
        "assessment_evidence": _piece(evidence_text, counter),
        "assessment_packed": _piece(assessment_text, counter),
        "generation_policy": _piece(generation_text, counter),
        "scaffold_placeholder_tokens": scaffold,
        "reserved_output_tokens": reserved,
        "estimated_assessment_total_tokens": assessment_total,
        "estimated_combined_total_tokens": combined_total,
        "generation_context_tokens": config.generation_context_tokens,
        "fits_assessment_context": (
            assessment_total < config.generation_context_tokens
            if assessment_total is not None
            else None
        ),
        "fits_combined_context": (
            combined_total < config.generation_context_tokens
            if combined_total is not None
            else None
        ),
        # Aliases used by packing-style aggregation
        "request_tokens": request_tokens,
        "packed_evidence_tokens": assessment_tokens,
        "estimated_total_tokens": assessment_total,
        "fits_context": (
            assessment_total < config.generation_context_tokens
            if assessment_total is not None
            else None
        ),
    }


def context_token_report(
    *,
    fields: RequestFields,
    packed: tuple[EvidenceUnit, ...],
    config: PackingConfig,
    counter: TokenCounter | None,
    empty_policy: str = "explicit",
) -> dict:
    request_text = build_request_query(fields, empty_policy=empty_policy)
    evidence_text = packed_evidence_text(packed)
    request_tokens = count_tokens(request_text, counter)
    evidence_tokens = count_tokens(evidence_text, counter)
    scaffold = config.scaffold_placeholder_tokens
    reserved = config.reserved_output_tokens
    total = None
    if request_tokens is not None and evidence_tokens is not None:
        total = request_tokens + scaffold + evidence_tokens + reserved
    return {
        "tokenizer": QWEN_HF_ID if counter is not None else None,
        "request_tokens": request_tokens,
        "scaffold_placeholder_tokens": scaffold,
        "packed_evidence_tokens": evidence_tokens,
        "reserved_output_tokens": reserved,
        "estimated_total_tokens": total,
        "generation_context_tokens": config.generation_context_tokens,
        "fits_context": (
            total < config.generation_context_tokens if total is not None else None
        ),
    }
