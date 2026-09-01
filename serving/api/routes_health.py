"""GET /health — application and llama.cpp reachability (no inference)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from serving.adapters.llamacpp_client import check_llama_reachable
from serving.api.schemas import HealthResponse
from serving.config import ServingSettings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings: ServingSettings = request.app.state.settings
    vocab_loaded = False
    vocab_size: int | None = None
    try:
        labels = settings.specialty_list()
        vocab_loaded = True
        vocab_size = len(labels)
    except Exception:
        vocab_loaded = False

    llama_ok = check_llama_reachable(settings.llama_url, timeout_s=2.0)
    status = "ok" if llama_ok and vocab_loaded else "degraded"
    return HealthResponse(
        status=status,
        app="up",
        model_id=settings.model_id,
        llama_reachable=llama_ok,
        vocab_loaded=vocab_loaded,
        vocab_size=vocab_size,
    )
