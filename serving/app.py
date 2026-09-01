"""FastAPI application factory for specialty classification serving."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from serving.api.routes_health import router as health_router
from serving.api.routes_predict import router as predict_router
from serving.config import ServingSettings, get_settings


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s request_id=%(request_id)s "
        "model_id=%(model_id)s status=%(status)s latency_ms=%(latency_ms)s "
        "abstained=%(abstained)s error_category=%(error_category)s %(message)s",
    )

    class _DefaultsFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            for key, default in (
                ("request_id", "-"),
                ("model_id", "-"),
                ("status", "-"),
                ("latency_ms", "-"),
                ("abstained", "-"),
                ("error_category", "-"),
            ):
                if not hasattr(record, key):
                    setattr(record, key, default)
            return True

    root = logging.getLogger()
    for handler in root.handlers:
        handler.addFilter(_DefaultsFilter())


def create_app(settings: ServingSettings | None = None) -> FastAPI:
    """Build the ASGI app. Pass settings explicitly in tests."""
    _configure_logging()
    resolved = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = resolved
        yield

    app = FastAPI(
        title="Specialty Classification API",
        description=(
            "Decision-support specialty suggestion for Telessaúde requests. "
            "Not autonomous clinical routing. Phase 1: Qwen2.5-7B GGUF via llama.cpp."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.include_router(health_router)
    app.include_router(predict_router)
    return app


app = create_app()
