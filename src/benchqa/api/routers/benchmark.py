"""Benchmark metadata and read-only paper browsing endpoints (no gold leakage)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from benchqa.api.dependencies import get_artifacts
from benchqa.api.errors import ApiError
from benchqa.api.schemas import (
    BenchmarkSummaryResponse,
    PaperDetailResponse,
    PaperListResponse,
    PaperSectionPreview,
    PaperSummaryItem,
)
from benchqa.api.services.artifacts import ResearchArtifactService
from benchqa.benchmark.builder import benchmark_content_hash
from benchqa.schemas import BenchmarkManifest

router = APIRouter(prefix="/api/benchmark", tags=["benchmark"])


@router.get("/summary", response_model=BenchmarkSummaryResponse)
def benchmark_summary(
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> BenchmarkSummaryResponse:
    bmk = artifacts.get_benchmark_manifest()
    dash = artifacts.get_dashboard()
    meta = dict(dash["benchmark_metadata"])  # type: ignore[arg-type]
    ret = dict(dash["retrieval"])  # type: ignore[arg-type]
    split_counts = dict(bmk.get("split_counts", {}))
    dev_c = dict(split_counts.get("dev", {}))
    eval_c = dict(split_counts.get("eval", {}))
    dev_p = int(dev_c.get("paper_count") or bmk.get("dev_paper_count") or 36)
    eval_p = int(eval_c.get("paper_count") or meta.get("paper_count_eval") or 144)
    dev_q = int(dev_c.get("question_count") or bmk.get("dev_question_count") or 124)
    eval_q = int(eval_c.get("question_count") or meta.get("question_count_eval") or 470)
    manifest_sha = str(bmk.get("content_sha256") or bmk.get("manifest_content_sha256") or "")
    if not manifest_sha:
        manifest_sha = benchmark_content_hash(BenchmarkManifest.model_validate(bmk))
    return BenchmarkSummaryResponse(
        benchmark_id=str(bmk.get("benchmark_id", "qasper_en_180_v1")),
        benchmark_version=str(bmk.get("benchmark_version", "1.0.0")),
        dataset_source=str(bmk.get("dataset_repo") or bmk.get("dataset_name") or "allenai/qasper"),
        dataset_revision=bmk.get("dataset_revision"),  # type: ignore[arg-type]
        manifest_sha256=manifest_sha,
        total_papers=dev_p + eval_p,
        total_questions=dev_q + eval_q,
        dev_papers=dev_p,
        eval_papers=eval_p,
        dev_questions=dev_q,
        eval_questions=eval_q,
        primary_eval_eligible_count=int(meta["primary_eval_eligible_count"]),
        undefined_retrieval_count=int(meta["undefined_retrieval_count"]),
        metric_definitions={
            "recall_at_k": "Fraction of gold paragraph IDs hit by top-K retrieved chunks.",
            "mrr_at_k": "Reciprocal rank of first chunk hitting any gold paragraph ID in top-K.",
            "coverage_weighted_recall_at_k": "Mean fraction of gold paragraph characters covered.",
            "exact_match": "Normalized exact match against human reference answers (Phase 7C).",
            "token_f1": "Token-level F1 against human reference answers (Phase 7C).",
        },
        answer_type_breakdowns_k8=dict(ret.get("answer_type_breakdowns_k8", {})),
    )


@router.get("/papers", response_model=PaperListResponse)
def list_papers(
    split: Literal["dev", "eval"] | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=50),
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> PaperListResponse:
    papers = artifacts.get_papers()
    items: list[PaperSummaryItem] = []
    q_low = search.strip().lower() if search else None
    for pid in sorted(papers.keys()):
        p = papers[pid]
        p_split = str(p.get("split", "eval"))
        if split is not None and p_split != split:
            continue
        title = str(p.get("title", ""))
        if q_low and q_low not in pid.lower() and q_low not in title.lower():
            continue
        sections = list(p.get("sections", []))
        paragraphs = list(p.get("paragraphs", []))
        items.append(
            PaperSummaryItem(
                paper_id=pid,
                title=title,
                split="dev" if p_split == "dev" else "eval",
                section_count=len(sections),
                paragraph_count=len(paragraphs),
                demo_retrieval_allowed=p_split == "dev",
            )
        )
    sliced = items[offset : offset + limit]
    return PaperListResponse(total=len(items), offset=offset, limit=limit, items=sliced)


@router.get("/papers/{paper_id}", response_model=PaperDetailResponse)
def get_paper_detail(
    paper_id: str,
    artifacts: ResearchArtifactService = Depends(get_artifacts),  # noqa: B008
) -> PaperDetailResponse:
    p = artifacts.get_papers().get(paper_id)
    if p is None:
        raise ApiError(404, "paper_not_found", f"Paper '{paper_id}' was not found.")
    p_split = "dev" if str(p.get("split")) == "dev" else "eval"
    paragraphs = list(p.get("paragraphs", []))
    sec_counts: dict[str, int] = {}
    for par in paragraphs:
        sname = str(par.get("section_name") or "Untitled")
        sec_counts[sname] = sec_counts.get(sname, 0) + 1
    sec_previews = [
        PaperSectionPreview(section_name=k, paragraph_count=v) for k, v in sec_counts.items()
    ]
    note = (
        None
        if p_split == "dev"
        else "Frozen evaluation paper: questions & gold references excluded from demo endpoints."
    )
    return PaperDetailResponse(
        paper_id=paper_id,
        title=str(p.get("title", "")),
        abstract=str(p.get("abstract", "")),
        split=p_split,
        section_count=len(list(p.get("sections", []))),
        paragraph_count=len(paragraphs),
        sections=sec_previews,
        demo_retrieval_allowed=p_split == "dev",
        note=note,
    )
