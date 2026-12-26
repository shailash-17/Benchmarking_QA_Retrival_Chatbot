"""Retrieval research data endpoints serving verified Phase 7A & 7A.1 results."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from benchqa.api.dependencies import get_artifacts
from benchqa.api.schemas import (
    BootstrapResponse,
    BreakdownsResponse,
    EfficiencyResponse,
    MatchedBudgetResponse,
    RetrievalDataResponse,
)
from benchqa.api.services.artifacts import ResearchArtifactService

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])


@router.get("/primary", response_model=RetrievalDataResponse)
def get_primary_retrieval(
    study: str | None = Query(default=None, max_length=64),
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> RetrievalDataResponse:
    dash = artifacts.get_dashboard()
    rows = list(dict(dash["retrieval"])["primary_10"])  # type: ignore[arg-type]
    if study is not None:
        rows = [r for r in rows if str(r.get("study", "")) == study]
    return RetrievalDataResponse(
        schema_version=str(dash["schema_version"]),
        count=len(rows),
        authoritative_source="artifacts/frozen_retrieval_phase7a/primary_10_comparison.json",
        rows=rows,
    )


@router.get("/extended", response_model=RetrievalDataResponse)
def get_extended_retrieval(
    strategy: Literal["fixed_size", "section_aware", "semantic"] | None = Query(default=None),
    method: Literal["bm25", "dense", "hybrid"] | None = Query(default=None),
    embedding: Literal["minilm_l6_v2", "bge_small_en_v1_5", "gte_small", "none"] | None = Query(
        default=None
    ),
    top_k: int | None = Query(default=None, ge=1, le=20),
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> RetrievalDataResponse:
    dash = artifacts.get_dashboard()
    rows = list(dict(dash["retrieval"])["extended_28"])  # type: ignore[arg-type]
    if strategy is not None:
        rows = [r for r in rows if r.get("strategy") == strategy]
    if method is not None:
        rows = [r for r in rows if r.get("method") == method]
    if embedding is not None:
        rows = [r for r in rows if r.get("embedding") == embedding]
    if top_k is not None:
        rows = [r for r in rows if int(r["top_k"]) == top_k]
    return RetrievalDataResponse(
        schema_version=str(dash["schema_version"]),
        count=len(rows),
        authoritative_source="artifacts/frozen_retrieval_phase7a/extended_28_comparison.json",
        rows=rows,
    )


@router.get("/matched-budget", response_model=MatchedBudgetResponse)
def get_matched_budget(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> MatchedBudgetResponse:
    dash = artifacts.get_dashboard()
    ret = dict(dash["retrieval"])  # type: ignore[arg-type]
    return MatchedBudgetResponse(
        schema_version=str(dash["schema_version"]),
        amendment_note=str(
            ret.get("amendment_note")
            or "Post-execution amendment removing top_10 cap; historical table retained."
        ),
        authoritative_rows=list(ret["matched_budget_authoritative_phase7a1"]),
        historical_top10_rows=list(ret["matched_budget_historical_top10_phase7a"]),
        bootstrap_confidence_intervals=dict(ret["bootstrap_matched_budget_phase7a1"]),
    )


@router.get("/breakdowns", response_model=BreakdownsResponse)
def get_breakdowns(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> BreakdownsResponse:
    dash = artifacts.get_dashboard()
    ret = dict(dash["retrieval"])  # type: ignore[arg-type]
    return BreakdownsResponse(
        schema_version=str(dash["schema_version"]),
        answer_type_breakdowns_k8=dict(ret["answer_type_breakdowns_k8"]),
        note="Computed across n=400 primary retrieval-eligible frozen questions at K=8.",
    )


@router.get("/efficiency", response_model=EfficiencyResponse)
def get_efficiency(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> EfficiencyResponse:
    dash = artifacts.get_dashboard()
    ret = dict(dash["retrieval"])  # type: ignore[arg-type]
    return EfficiencyResponse(
        schema_version=str(dash["schema_version"]),
        topk_efficiency=list(ret["topk_efficiency"]),
        embedding_efficiency=list(ret["embedding_efficiency"]),
        note="Search-only latency is reported separately from document/query embedding time.",
    )


@router.get("/bootstrap", response_model=BootstrapResponse)
def get_bootstrap_cis(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> BootstrapResponse:
    dash = artifacts.get_dashboard()
    ret = dict(dash["retrieval"])  # type: ignore[arg-type]
    return BootstrapResponse(
        schema_version=str(dash["schema_version"]),
        multiple_comparisons_note=(
            "Marginal 95% paper-clustered bootstrap intervals are unadjusted; "
            "CIs spanning zero are neither statistically significant nor proof of equivalence."
        ),
        primary_k8=dict(ret["bootstrap_primary"]),
        matched_budget_phase7a1=dict(ret["bootstrap_matched_budget_phase7a1"]),
    )
