"""Pydantic request/response models for the serving API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Canonical client contract: five structured clinical fields.

    Fields follow the same optional/empty semantics as the dataset pipeline:
    omitted or blank fields are skipped when building primary_text.
    """

    model_config = ConfigDict(extra="forbid")

    doubts: str | None = Field(default=None, description="Dúvidas / questions")
    casedescription: str | None = Field(default=None, description="Case description")
    clinicalexam: str | None = Field(default=None, description="Clinical exam")
    diagnostichypothesis: str | None = Field(
        default=None, description="Diagnostic hypothesis"
    )
    medicalprescription: str | None = Field(
        default=None, description="Medical prescription"
    )


class PredictResponse(BaseModel):
    specialty: str | None
    abstained: bool
    model_id: str
    prompt_version: str
    latency_ms: float


class ErrorResponse(BaseModel):
    detail: str
    error_category: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    app: str
    model_id: str
    llama_reachable: bool
    vocab_loaded: bool
    vocab_size: int | None = None
