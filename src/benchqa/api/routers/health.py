"""Health & Phase 7C status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from benchqa.api.config import API_VERSION, ApiSettings
from benchqa.api.dependencies import get_artifacts, get_db, get_settings
from benchqa.api.schemas import HealthResponse, Phase7CStatusResponse
from benchqa.api.services.artifacts import ResearchArtifactService
from benchqa.api.services.db import ReadOnlyDatabaseService
from benchqa.benchmark.builder import benchmark_content_hash
from benchqa.schemas import BenchmarkManifest

router = APIRouter(tags=["health", "experiments"])


@router.get("/api/health", response_model=HealthResponse)
def health_check(
    settings: ApiSettings = Depends(get_settings),  # noqa: B008
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
    db: ReadOnlyDatabaseService = Depends(get_db),  # noqa: B008
) -> HealthResponse:
    art_ok = artifacts.artifacts_available()
    db_ok = db.is_available()
    counts = db.get_dashboard_counts() if db_ok else {}
    bmk_valid = False
    idx_valid = False
    p7c_status = "pending"
    if art_ok:
        dash = artifacts.get_dashboard_v2()
        bmk_meta = dict(dash.get("benchmark_metadata", {}))  # type: ignore[arg-type]
        idx_valid = bool(bmk_meta.get("frozen_indexes_valid", False))
        p7c_raw = str(dict(dash.get("phase7c_end_to_end", {})).get("status", "pending")).lower()  # type: ignore[arg-type]
        p7c_status = "completed" if p7c_raw == "completed" else "pending"
        bmk_m = artifacts.get_benchmark_manifest()
        bmk_sha = str(bmk_m.get("content_sha256") or bmk_m.get("manifest_content_sha256") or "")
        if not bmk_sha:
            bmk_sha = benchmark_content_hash(BenchmarkManifest.model_validate(bmk_m))
        bmk_valid = len(bmk_sha) == 64
    return HealthResponse(
        status="ok" if (art_ok and db_ok) else "degraded",
        api_version=API_VERSION,
        artifacts_available=art_ok,
        database_available=db_ok,
        benchmark_id=settings.benchmark_id,
        benchmark_integrity_valid=bmk_valid,
        frozen_indexes_valid=idx_valid,
        phase7c_status="completed" if p7c_status == "completed" else "pending",
        live_generation_enabled=settings.live_qa_enabled,
        db_counts=counts,
    )


@router.get("/api/dashboard/v2")
def get_dashboard_v2_endpoint(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> dict[str, object]:
    """Return the validated Phase 8B `benchqa_dashboard_v2.json` payload (read-only)."""
    return artifacts.get_dashboard_v2()


@router.get("/api/experiments/phase7c", response_model=Phase7CStatusResponse)
def get_phase7c_status(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> Phase7CStatusResponse:
    dash = artifacts.get_dashboard_v2()
    p7c = dict(dash.get("phase7c_end_to_end", {}))  # type: ignore[arg-type]
    limitations = [str(x) for x in list(dash.get("limitations", []))]  # type: ignore[arg-type]
    return Phase7CStatusResponse(
        status="completed" if str(p7c.get("status", "")).lower() == "completed" else "pending",
        selected_option=str(p7c.get("selected_option") or "Option_C"),
        planned_configurations=3,
        planned_questions=96,
        planned_generations=int(p7c.get("total_jobs") or 288),
        planned_judgments=0,
        completed_generations=int(p7c.get("successful_jobs") or 0),
        completed_judgments=0,
        failed_jobs=int(p7c.get("failed_jobs") or 0),
        missing_jobs=int(p7c.get("missing_jobs") or 0),
        cumulative_stage2_attempts=int(p7c.get("cumulative_stage2_attempts") or 0),
        transient_retries=int(p7c.get("transient_retries") or 0),
        faculty_approval_method=str(p7c.get("faculty_approval_method") or ""),
        returned_model_versions=dict(p7c.get("returned_model_versions") or {}),  # type: ignore[arg-type]
        judge_validation_status="INCONCLUSIVE_PROVISIONAL",
        faithfulness_status="NOT_EVALUATED",
        exact_match=None,
        token_f1=None,
        automated_faithfulness=None,
        supported_answer_coverage=None,
        faithfulness_substantive_valid=None,
        judge_based_abstention_appropriateness=None,
        answerable_abstention_rate=None,
        unanswerable_abstention_rate=None,
        citation_completeness_rate=None,
        final_configuration_ranking=None,
        objective_metrics=list(p7c.get("objective_metrics") or []),  # type: ignore[arg-type]
        answer_type_breakdown=dict(p7c.get("answer_type_breakdown") or {}),  # type: ignore[arg-type]
        abstention_analysis=dict(p7c.get("abstention_analysis") or {}),  # type: ignore[arg-type]
        citation_integrity_audit=dict(p7c.get("citation_integrity_audit") or {}),  # type: ignore[arg-type]
        retrieval_answer_gap_audit=dict(p7c.get("retrieval_answer_gap_audit") or {}),  # type: ignore[arg-type]
        paired_statistical_results=dict(p7c.get("paired_statistical_results") or {}),  # type: ignore[arg-type]
        latency_summary=dict(p7c.get("latency_summary") or {}),  # type: ignore[arg-type]
        expenditure=dict(p7c.get("expenditure") or {}),  # type: ignore[arg-type]
        recommendations=dict(p7c.get("recommendations") or {}),  # type: ignore[arg-type]
        limitations=limitations,
    )
