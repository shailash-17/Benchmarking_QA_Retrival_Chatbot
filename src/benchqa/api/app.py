"""FastAPI application factory for BenchQA Phase 9 (localhost-only, read-only defaults)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from benchqa.api.config import API_VERSION, ApiSettings
from benchqa.api.errors import register_exception_handlers
from benchqa.api.routers import benchmark, charts, demo, health, retrieval, validation
from benchqa.api.services.artifacts import ResearchArtifactService
from benchqa.api.services.db import ReadOnlyDatabaseService
from benchqa.api.services.retrieval_demo import LocalRetrievalDemoService

logger = logging.getLogger("benchqa.api")


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    """Construct the BenchQA FastAPI app without loading embedding models at startup."""
    resolved = settings or ApiSettings.from_repo()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting BenchQA API v%s (host=%s, live_qa=%s)",
            API_VERSION,
            resolved.host,
            resolved.live_qa_enabled,
        )
        yield
        # Cleanly unload any lazily loaded embedding model on shutdown
        svc: LocalRetrievalDemoService | None = getattr(app.state, "demo_service", None)
        if svc is not None and svc._active_engine is not None:  # noqa: SLF001
            unload = getattr(svc._active_engine, "unload", None)  # noqa: SLF001
            if callable(unload):
                unload()

    app = FastAPI(
        title="BenchQA Research API",
        version=API_VERSION,
        description=(
            "Read-only research artifact API and local CPU dev-only retrieval sandbox "
            "for BenchQA (Phase 9). Zero live AI calls authorized by default."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.artifacts = ResearchArtifactService(resolved)
    app.state.db = ReadOnlyDatabaseService(resolved.db_path)
    app.state.demo_service = LocalRetrievalDemoService(resolved, app.state.artifacts)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(benchmark.router)
    app.include_router(retrieval.router)
    app.include_router(validation.router)
    app.include_router(charts.router)
    app.include_router(demo.router)
    return app


app = create_app()
