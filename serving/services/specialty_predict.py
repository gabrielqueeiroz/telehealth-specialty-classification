"""Orchestrate specialty prediction for the serving API."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from teleconsultations.slm_benchmark_specialty_prompt import (
    PROMPT_VERSION_CHAT_JSON_V3,
    build_chat_messages,
)

from serving.adapters.llamacpp_client import (
    LlamaCppTimeoutError,
    LlamaCppUnavailableError,
    chat_completion,
)
from serving.config import ServingSettings
from serving.parsing.specialty_output import (
    MalformedSpecialtyOutputError,
    parse_specialty_content,
)
from serving.services.primary_text import build_primary_text_from_fields

logger = logging.getLogger("serving.predict")


@dataclass(frozen=True)
class PredictResult:
    specialty: str | None
    abstained: bool
    model_id: str
    prompt_version: str
    latency_ms: float
    request_id: str


def predict_specialty(
    *,
    settings: ServingSettings,
    doubts: str | None,
    casedescription: str | None,
    clinicalexam: str | None,
    diagnostichypothesis: str | None,
    medicalprescription: str | None,
    request_id: str | None = None,
) -> PredictResult:
    """Run end-to-end prediction. May raise EmptyClinicalTextError / llama errors / parse errors."""
    rid = request_id or str(uuid.uuid4())
    primary_text = build_primary_text_from_fields(
        doubts=doubts,
        casedescription=casedescription,
        clinicalexam=clinicalexam,
        diagnostichypothesis=diagnostichypothesis,
        medicalprescription=medicalprescription,
    )

    specialty_list = settings.specialty_list()
    known = set(specialty_list)
    messages = build_chat_messages(
        primary_text=primary_text,
        specialty_list=specialty_list,
        prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
        model_id=settings.chat_model_id,
    )

    try:
        raw = chat_completion(
            llama_url=settings.llama_url,
            messages=messages,
            timeout_s=settings.timeout_s,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
            force_json_object=settings.force_json_object,
        )
    except LlamaCppTimeoutError:
        logger.warning(
            "predict_failed",
            extra={
                "request_id": rid,
                "model_id": settings.model_id,
                "status": "timeout",
                "error_category": "llama_timeout",
            },
        )
        raise
    except LlamaCppUnavailableError:
        logger.warning(
            "predict_failed",
            extra={
                "request_id": rid,
                "model_id": settings.model_id,
                "status": "unavailable",
                "error_category": "llama_unavailable",
            },
        )
        raise

    try:
        parsed = parse_specialty_content(raw.content, known)
    except MalformedSpecialtyOutputError:
        logger.warning(
            "predict_failed",
            extra={
                "request_id": rid,
                "model_id": settings.model_id,
                "status": "bad_upstream",
                "latency_ms": raw.latency_ms,
                "error_category": "malformed_output",
            },
        )
        raise

    logger.info(
        "predict_ok",
        extra={
            "request_id": rid,
            "model_id": settings.model_id,
            "status": "ok",
            "latency_ms": raw.latency_ms,
            "abstained": parsed.abstained,
            "error_category": None,
        },
    )
    return PredictResult(
        specialty=parsed.specialty,
        abstained=parsed.abstained,
        model_id=settings.model_id,
        prompt_version=PROMPT_VERSION_CHAT_JSON_V3,
        latency_ms=raw.latency_ms,
        request_id=rid,
    )
