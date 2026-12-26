"""Allowlisted SVG chart serving and structured research findings report endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from benchqa.api.dependencies import get_artifacts
from benchqa.api.schemas import ChartItem, ChartListResponse, FindingsReportResponse
from benchqa.api.services.artifacts import (
    ALLOWLISTED_CHARTS,
    ALLOWLISTED_CHARTS_V2,
    ResearchArtifactService,
)

router = APIRouter(tags=["charts", "reports"])


@router.get("/api/charts", response_model=ChartListResponse)
def list_charts() -> ChartListResponse:
    items = [
        ChartItem(chart_id=cid, title=title, filename=fn, group="final_phase8b")
        for cid, (title, fn) in sorted(ALLOWLISTED_CHARTS_V2.items())
    ] + [
        ChartItem(chart_id=cid, title=title, filename=fn, group="historical_phase8a")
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
    version: str = Query(default="v2", pattern="^(v1|v2)$"),
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> FindingsReportResponse:
    digest, md_text = artifacts.get_findings_markdown(version=version)
    rid = "phase8a_research_findings" if version == "v1" else "final_research_findings"
    return FindingsReportResponse(
        report_id=rid,
        sha256=digest,
        markdown=md_text,
    )


@router.get("/api/reports/limitations", response_model=FindingsReportResponse)
def get_limitations_report(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> FindingsReportResponse:
    digest, md_text = artifacts.get_limitations_markdown()
    return FindingsReportResponse(
        report_id="research_limitations",
        sha256=digest,
        markdown=md_text,
    )
