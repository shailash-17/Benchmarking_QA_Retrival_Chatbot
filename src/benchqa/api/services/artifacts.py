"""SHA-256-verified read-only cache over Phase 8A analysis outputs & benchmark metadata."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from benchqa.api.config import ApiSettings
from benchqa.api.errors import ApiError
from benchqa.config import sha256_file

ALLOWLISTED_CHARTS: dict[str, tuple[str, str]] = {
    "01_chunking_recall_k8": (
        "Study A — Chunking Recall@8 (Fixed K=8)",
        "01_chunking_recall_k8.svg",
    ),
    "02_chunking_mrr_k8": ("Study A — Chunking MRR@8 (Fixed K=8)", "02_chunking_mrr_k8.svg"),
    "03_retrieval_method_comparison": (
        "Study B — Retrieval Method Comparison",
        "03_retrieval_method_comparison.svg",
    ),
    "04_embedding_model_comparison": (
        "Study C — Embedding Model Comparison",
        "04_embedding_model_comparison.svg",
    ),
    "05_topk_vs_recall": ("Study D — Top-K vs. Recall & MRR", "05_topk_vs_recall.svg"),
    "06_topk_vs_context_tokens": (
        "Study D — Top-K vs. Mean Context Tokens",
        "06_topk_vs_context_tokens.svg",
    ),
    "07_matched_budget_recall": (
        "Matched Token Budget — Recall (Phase 7A.1)",
        "07_matched_budget_recall.svg",
    ),
    "08_matched_budget_coverage": (
        "Matched Token Budget — Coverage (Phase 7A.1)",
        "08_matched_budget_coverage.svg",
    ),
    "09_retrieval_efficiency_pareto": (
        "Embedding Efficiency vs. Recall@8",
        "09_retrieval_efficiency_pareto.svg",
    ),
    "10_bootstrap_ci_forest": (
        "Paired Bootstrap 95% CIs (Recall@8)",
        "10_bootstrap_ci_forest.svg",
    ),
    "11_answer_type_breakdown_k8": (
        "Answer-Type Recall@8 Breakdown",
        "11_answer_type_breakdown_k8.svg",
    ),
    "12_human_judge_agreement_comparison": (
        "Human–Judge Agreement (Dev Only — INCONCLUSIVE)",
        "12_human_judge_agreement_comparison.svg",
    ),
}

ALLOWLISTED_CHARTS_V2: dict[str, tuple[str, str]] = {
    "p8b_01_frozen_retrieval_strategies_full_eval": (
        "Study B — Retrieval Strategies (Full Eval, n=400)",
        "01_frozen_retrieval_strategies_full_eval.svg",
    ),
    "p8b_02_chunking_strategies_fixed_k8": (
        "Study A — Chunking Strategies (Fixed K=8, n=400)",
        "02_chunking_strategies_fixed_k8.svg",
    ),
    "p8b_03_matched_token_budget_phase7a1": (
        "Study A — Full-Depth Matched Token Budget (Phase 7A.1)",
        "03_matched_token_budget_phase7a1.svg",
    ),
    "p8b_04_embedding_models_k8": (
        "Study C — Embedding Models (Fixed K=8, n=400)",
        "04_embedding_models_k8.svg",
    ),
    "p8b_05_topk_recall_vs_tokens": (
        "Study D — Top-K Sensitivity vs Context Tokens (n=400)",
        "05_topk_recall_vs_tokens.svg",
    ),
    "p8b_06_generation_subset_retrieval_k8": (
        "Study B/E — Retrieval on Generation Subset (n=96)",
        "06_generation_subset_retrieval_k8.svg",
    ),
    "p8b_07_exact_match_and_token_f1": (
        "Study E — Exact Match & Token F1 (n=80 answerable)",
        "07_exact_match_and_token_f1.svg",
    ),
    "p8b_08_answer_type_token_f1": (
        "Study E — Token F1 by Answer Type (n=80 answerable)",
        "08_answer_type_token_f1.svg",
    ),
    "p8b_09_abstention_rates": (
        "Study E — Abstention Behavior (n=96/config)",
        "09_abstention_rates.svg",
    ),
    "p8b_10_citation_integrity": (
        "Study E — Citation ID Integrity (Chunk Membership Only)",
        "10_citation_integrity.svg",
    ),
    "p8b_11_retrieval_answer_gap_4tier": (
        "Study F — 4-Tier Evidence Retrieval Breakdown (n=80)",
        "11_retrieval_answer_gap_4tier.svg",
    ),
    "p8b_12_paired_bootstrap_cis": (
        "Paired Paper-Clustered Bootstrap 95% CIs (n=80)",
        "12_paired_bootstrap_cis.svg",
    ),
    "p8b_13_generation_latency_ms": (
        "Study E — Gemini Generation API Latency (ms)",
        "13_generation_latency_ms.svg",
    ),
    "p8b_14_retrieval_vs_answer_quality": (
        "Study F — Mean Recall@8 vs Mean Token F1 (n=96)",
        "14_retrieval_vs_answer_quality.svg",
    ),
    "p8b_15_stage2_token_consumption": (
        "Stage 2 Total Provider Tokens (n=288 successful)",
        "15_stage2_token_consumption.svg",
    ),
}

_REQUIRED_DASH_V2_KEYS = (
    "schema_version",
    "benchmark_metadata",
    "retrieval",
    "human_validation",
    "phase7c_end_to_end",
    "source_hashes",
    "limitations",
)

_REQUIRED_DASH_KEYS = (
    "schema_version",
    "benchmark_metadata",
    "retrieval",
    "human_validation",
    "phase7c_end_to_end",
    "source_hashes",
)


class ResearchArtifactService:
    """Thread-safe read-only loader for Phase 8A dashboard JSON, reports, SVG charts & papers."""

    def __init__(self, settings: ApiSettings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._dashboard: dict[str, object] | None = None
        self._manifest: dict[str, object] | None = None
        self._bmk_manifest: dict[str, object] | None = None
        self._papers_by_id: dict[str, dict[str, object]] | None = None

    def refresh(self) -> None:
        """Clear cached read-only snapshots so next call reloads from disk."""
        with self._lock:
            self._dashboard = None
            self._manifest = None
            self._bmk_manifest = None
            self._papers_by_id = None

    def artifacts_available(self) -> bool:
        try:
            self.get_dashboard()
            self.get_dashboard_v2()
            self.get_benchmark_manifest()
            return True
        except ApiError:
            return False

    def get_dashboard(self) -> dict[str, object]:
        with self._lock:
            if self._dashboard is not None:
                return self._dashboard
            path = self._settings.analysis_dir / "dashboard_data" / "benchqa_dashboard_v1.json"
            if not path.is_file():
                raise ApiError(
                    503,
                    "artifact_missing",
                    "Phase 8A dashboard data artifact is missing.",
                )
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ApiError(
                    500,
                    "artifact_corrupt",
                    "Phase 8A dashboard data artifact contains invalid JSON.",
                ) from exc
            missing = [k for k in _REQUIRED_DASH_KEYS if k not in payload]
            if missing or payload.get("schema_version") != "1.0.0":
                raise ApiError(
                    500,
                    "artifact_invalid_schema",
                    "Phase 8A dashboard data failed schema validation.",
                    details={"missing_keys": missing},
                )
            self._dashboard = payload
            return payload

    def get_analysis_manifest(self) -> dict[str, object]:
        with self._lock:
            if self._manifest is not None:
                return self._manifest
            path = self._settings.analysis_dir / "manifests" / "analysis_manifest.json"
            if not path.is_file():
                raise ApiError(503, "artifact_missing", "Phase 8A analysis manifest is missing.")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._manifest = payload
            return payload

    def get_benchmark_manifest(self) -> dict[str, object]:
        with self._lock:
            if self._bmk_manifest is not None:
                return self._bmk_manifest
            path = self._settings.benchmark_dir / "benchmark_manifest.json"
            if not path.is_file():
                raise ApiError(503, "benchmark_missing", "Benchmark manifest is missing.")
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._bmk_manifest = payload
            return payload

    def get_papers(self) -> dict[str, dict[str, object]]:
        with self._lock:
            if self._papers_by_id is not None:
                return self._papers_by_id
            path = self._settings.benchmark_dir / "papers.jsonl"
            if not path.is_file():
                raise ApiError(503, "papers_missing", "Benchmark papers file is missing.")
            out: dict[str, dict[str, object]] = {}
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        out[str(row["paper_id"])] = row
            self._papers_by_id = out
            return out

    def get_chart_svg(self, chart_id: str) -> tuple[str, str]:
        """Return validated SVG content for an allowlisted v1 or v2 chart ID."""
        if chart_id in ALLOWLISTED_CHARTS_V2:
            title, filename = ALLOWLISTED_CHARTS_V2[chart_id]
            base_dir = self._settings.analysis_v2_dir / "charts"
        elif chart_id in ALLOWLISTED_CHARTS:
            title, filename = ALLOWLISTED_CHARTS[chart_id]
            base_dir = self._settings.analysis_dir / "charts"
        else:
            raise ApiError(
                404,
                "chart_not_found",
                "Requested chart ID is not in the allowlist.",
            )
        path: Path = (base_dir / filename).resolve()
        expected_dir = base_dir.resolve()
        if path.parent != expected_dir or not path.is_file():
            raise ApiError(404, "chart_missing", "Requested chart file is unavailable.")
        svg_text = path.read_text(encoding="utf-8")
        # Basic SVG safety check: reject embedded script tags
        if "<script" in svg_text.lower() or "javascript:" in svg_text.lower():
            raise ApiError(500, "unsafe_svg", "SVG failed safety check.")
        return title, svg_text

    def get_dashboard_v2(self) -> dict[str, object]:
        """Load and strictly validate Phase 8B `benchqa_dashboard_v2.json` (no silent fallback)."""
        with self._lock:
            path = (
                self._settings.analysis_v2_dir / "dashboard_data" / "benchqa_dashboard_v2.json"
            )
            if not path.is_file():
                raise ApiError(
                    503,
                    "artifact_v2_missing",
                    "Phase 8B dashboard v2 artifact is missing.",
                )
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ApiError(
                    500,
                    "artifact_v2_corrupt",
                    "Phase 8B dashboard v2 artifact contains invalid JSON.",
                ) from exc
            if not isinstance(payload, dict):
                raise ApiError(
                    500,
                    "artifact_v2_invalid_schema",
                    "Phase 8B dashboard v2 artifact must be a JSON object.",
                )
            missing = [k for k in _REQUIRED_DASH_V2_KEYS if k not in payload]
            if missing or payload.get("schema_version") != "2.0.0":
                raise ApiError(
                    500,
                    "artifact_v2_invalid_schema",
                    "Phase 8B dashboard v2 failed schema validation.",
                    details={"missing_keys": missing},
                )
            p7c = payload.get("phase7c_end_to_end")
            if not isinstance(p7c, dict) or p7c.get("faithfulness_status") != "NOT_EVALUATED":
                raise ApiError(
                    500,
                    "artifact_v2_invalid_schema",
                    "Dashboard v2 phase7c_end_to_end block failed validation.",
                )
            for null_key in (
                "automated_faithfulness",
                "supported_answer_coverage",
                "judge_based_abstention_appropriateness",
            ):
                if p7c.get(null_key) is not None:
                    raise ApiError(
                        500,
                        "artifact_v2_invalid_schema",
                        f"Dashboard v2 field '{null_key}' must be null under Option C.",
                    )
            return payload

    def get_findings_markdown(self, version: str = "v2") -> tuple[str, str]:
        if version == "v1":
            path = self._settings.analysis_dir / "reports" / "phase8a_research_findings.md"
            label = "Phase 8A findings report"
        else:
            path = self._settings.analysis_v2_dir / "reports" / "final_research_findings.md"
            label = "Phase 8B final findings report"
        if not path.is_file():
            raise ApiError(404, "report_missing", f"{label} is unavailable.")
        return sha256_file(path), path.read_text(encoding="utf-8")

    def get_limitations_markdown(self) -> tuple[str, str]:
        path = self._settings.analysis_v2_dir / "reports" / "research_limitations.md"
        if not path.is_file():
            raise ApiError(404, "report_missing", "Phase 8B limitations report is unavailable.")
        return sha256_file(path), path.read_text(encoding="utf-8")
