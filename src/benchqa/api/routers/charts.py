"""Allowlisted SVG chart serving and structured research findings report endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from benchqa.api.dependencies import get_artifacts
from benchqa.api.schemas import ChartItem, ChartListResponse, FindingsReportResponse
from benchqa.api.services.artifacts import ALLOWLISTED_CHARTS, ResearchArtifactService

router = APIRouter(tags=["charts", "reports"])


@router.get("/api/charts", response_model=ChartListResponse)
def list_charts() -> ChartListResponse:
    items = [
        ChartItem(chart_id=cid, title=title, filename=fn)
        for cid, (title, fn) in sorted(ALLOWLISTED_CHARTS.items())
    ]
    return ChartListResponse(count=len(items), items=items)


@router.get("/api/charts/{chart_id}", responses={200: {"content": {"image/svg+xml": {}}}})
def get_chart(
    chart_id: str,
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> Response:
    _, svg_text = artifacts.get_chart_svg(chart_id)
    return Response(
        content=svg_text,
        media_type="image/svg+xml",
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/api/reports/findings", response_model=FindingsReportResponse)
def get_findings_report(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> FindingsReportResponse:
    digest, md_text = artifacts.get_findings_markdown()
    return FindingsReportResponse(
        report_id="phase8a_research_findings",
        sha256=digest,
        markdown=md_text,
    )
