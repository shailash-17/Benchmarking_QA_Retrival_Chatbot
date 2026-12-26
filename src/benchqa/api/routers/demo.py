"""Interactive local `dev`-only retrieval demo and gated QA endpoint (live AI disabled)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from benchqa.api.config import ApiSettings
from benchqa.api.dependencies import get_demo_service, get_settings
from benchqa.api.errors import ApiError
from benchqa.api.schemas import (
    DemoQaRequest,
    DemoQaResponse,
    DemoRetrieveRequest,
    DemoRetrieveResponse,
)
from benchqa.api.services.retrieval_demo import LocalRetrievalDemoService

router = APIRouter(prefix="/api/demo", tags=["demo"])


@router.post("/retrieve", response_model=DemoRetrieveResponse)
def demo_retrieve(
    req: DemoRetrieveRequest,
    service: LocalRetrievalDemoService = Depends(get_demo_service),  # noqa: B008
) -> DemoRetrieveResponse:
    return service.retrieve(req)


@router.post("/qa", response_model=DemoQaResponse)
def demo_qa(
    req: DemoQaRequest,
    settings: ApiSettings = Depends(get_settings),  # noqa: B008
    service: LocalRetrievalDemoService = Depends(get_demo_service),  # noqa: B008
) -> DemoQaResponse:
    # Always enforce dev-only paper guard even when disabled
    service._ensure_dev_paper(req.paper_id)  # noqa: SLF001
    if not settings.live_qa_enabled:
        raise ApiError(
            503,
            "live_generation_disabled",
            "Live AI answer generation is disabled by default in Phase 9. "
            "No cloud API calls were made.",
            details={
                "live_generation_enabled": False,
                "cache_only_requested": req.cache_only,
            },
        )
    raise ApiError(
        503,
        "live_generation_not_authorized",
        "Explicit project-owner authorization and free-tier quota guard are required.",
    )
