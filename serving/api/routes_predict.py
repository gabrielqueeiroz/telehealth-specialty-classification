"""POST /v1/predict — specialty classification."""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from serving.adapters.llamacpp_client import (
    LlamaCppTimeoutError,
    LlamaCppUnavailableError,
)
from serving.api.schemas import ErrorResponse, PredictRequest, PredictResponse
from serving.config import ServingSettings
from serving.parsing.specialty_output import MalformedSpecialtyOutputError
from serving.services.primary_text import EmptyClinicalTextError
from serving.services.specialty_predict import predict_specialty

router = APIRouter(prefix="/v1", tags=["predict"])
logger = logging.getLogger("serving.api")


def _error(
    *,
    status_code: int,
    detail: str,
    error_category: str,
    request_id: str,
) -> JSONResponse:
    body = ErrorResponse(
        detail=detail,
        error_category=error_category,
        request_id=request_id,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


@router.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def predict(payload: PredictRequest, request: Request) -> PredictResponse | JSONResponse:
    settings: ServingSettings = request.app.state.settings
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

    try:
        result = predict_specialty(
            settings=settings,
            doubts=payload.doubts,
            casedescription=payload.casedescription,
            clinicalexam=payload.clinicalexam,
            diagnostichypothesis=payload.diagnostichypothesis,
            medicalprescription=payload.medicalprescription,
            request_id=request_id,
        )
    except EmptyClinicalTextError:
        logger.info(
            "predict_rejected",
            extra={
                "request_id": request_id,
                "model_id": settings.model_id,
                "status": "rejected",
                "error_category": "empty_clinical_text",
            },
        )
        return _error(
            status_code=400,
            detail="Effective clinical text is empty after preprocessing.",
            error_category="empty_clinical_text",
            request_id=request_id,
        )
    except LlamaCppTimeoutError:
        return _error(
            status_code=504,
            detail="Inference backend timed out.",
            error_category="llama_timeout",
            request_id=request_id,
        )
    except LlamaCppUnavailableError:
        return _error(
            status_code=503,
            detail="Inference backend unavailable.",
            error_category="llama_unavailable",
            request_id=request_id,
        )
    except MalformedSpecialtyOutputError:
        return _error(
            status_code=502,
            detail="Inference backend returned an unusable response.",
            error_category="malformed_output",
            request_id=request_id,
        )
    except Exception:
        logger.exception(
            "predict_internal_error",
            extra={
                "request_id": request_id,
                "model_id": settings.model_id,
                "status": "error",
                "error_category": "internal_error",
            },
        )
        return _error(
            status_code=500,
            detail="Internal server error.",
            error_category="internal_error",
            request_id=request_id,
        )

    return PredictResponse(
        specialty=result.specialty,
        abstained=result.abstained,
        model_id=result.model_id,
        prompt_version=result.prompt_version,
        latency_ms=result.latency_ms,
    )
