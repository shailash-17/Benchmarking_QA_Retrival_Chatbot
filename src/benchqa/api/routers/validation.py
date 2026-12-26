"""Human validation summary endpoint (aggregate metrics only; no raw private comments)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from benchqa.api.dependencies import get_artifacts
from benchqa.api.schemas import ValidationSummaryResponse
from benchqa.api.services.artifacts import ResearchArtifactService

router = APIRouter(prefix="/api/validation", tags=["validation"])


@router.get("/summary", response_model=ValidationSummaryResponse)
def validation_summary(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> ValidationSummaryResponse:
    dash = artifacts.get_dashboard()
    hv = dict(dash["human_validation"])  # type: ignore[arg-type]
    return ValidationSummaryResponse(
        schema_version=str(dash["schema_version"]),
        judge_model=str(hv.get("judge_model", "openai/gpt-oss-120b")),
        judge_prompt=str(hv.get("judge_prompt", "faithfulness_judge_v1")),
        validated_independently=False,
        faculty_mentor_review_status="pending",
        cohorts=list(hv.get("rows", [])),
        union_macro_f1_sensitivity=dict(hv.get("union_macro_f1_sensitivity", {})),
        provenance_limitations=[
            "Both K=5 (v3) and K=8 (v1) rounds showed 24/24 identical free-text comments across "
            "annotator pairs; do NOT treat duplicated evaluator records as independent evidence.",
            "K=8 substantive human reference collapsed to single class (supported=16/16), "
            "leaving Cohen's kappa=0.0 and Macro F1 restricted to 1 class (0.9333).",
            "Raw evaluator comments and identifiable records are excluded from public API output.",
            "faithfulness_judge_v1 remains INCONCLUSIVE and provisional pending mentor review.",
        ],
    )
