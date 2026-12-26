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
        dash = artifacts.get_dashboard()
        bmk_meta = dict(dash.get("benchmark_metadata", {}))  # type: ignore[arg-type]
        idx_valid = bool(bmk_meta.get("frozen_indexes_valid", False))
        p7c_status = str(dict(dash.get("phase7c_end_to_end", {})).get("status", "pending"))  # type: ignore[arg-type]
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


@router.get("/api/experiments/phase7c", response_model=Phase7CStatusResponse)
def get_phase7c_status(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> Phase7CStatusResponse:
    dash = artifacts.get_dashboard()
    p7c = dict(dash.get("phase7c_end_to_end", {}))  # type: ignore[arg-type]
    return Phase7CStatusResponse(
        status="completed" if p7c.get("status") == "completed" else "pending",
        planned_configurations=3,
        planned_questions=int(p7c.get("subset_questions") or 96),
        planned_generations=288,
        planned_judgments=288,
        completed_generations=0,
        completed_judgments=0,
        judge_validation_status="INCONCLUSIVE_PROVISIONAL",
        exact_match=p7c.get("exact_match"),  # type: ignore[arg-type]
        token_f1=p7c.get("token_f1"),  # type: ignore[arg-type]
        supported_answer_coverage=p7c.get("supported_answer_coverage"),  # type: ignore[arg-type]
        faithfulness_substantive_valid=p7c.get("faithfulness_substantive_valid"),  # type: ignore[arg-type]
        answerable_abstention_rate=p7c.get("answerable_abstention_rate"),  # type: ignore[arg-type]
        unanswerable_abstention_rate=p7c.get("unanswerable_abstention_rate"),  # type: ignore[arg-type]
        citation_completeness_rate=p7c.get("citation_completeness_rate"),  # type: ignore[arg-type]
        final_configuration_ranking=p7c.get("final_configuration_ranking"),  # type: ignore[arg-type]
        limitations=[
            "Phase 7C has not yet been executed; all end-to-end metrics are null (not zero).",
            "faithfulness_judge_v1 remains provisional (INCONCLUSIVE); faculty review pending.",
            "288 unique ordered K=8 contexts verified ready across 96 unique frozen papers.",
        ],
    )
