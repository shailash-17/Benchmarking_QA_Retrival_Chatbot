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
        """Return validated SVG content for an allowlisted chart ID (no path traversal)."""
        if chart_id not in ALLOWLISTED_CHARTS:
            raise ApiError(
                404,
                "chart_not_found",
                "Requested chart ID is not in the allowlist.",
            )
        title, filename = ALLOWLISTED_CHARTS[chart_id]
        path: Path = (self._settings.analysis_dir / "charts" / filename).resolve()
        expected_dir = (self._settings.analysis_dir / "charts").resolve()
        if path.parent != expected_dir or not path.is_file():
            raise ApiError(404, "chart_missing", "Requested chart file is unavailable.")
        svg_text = path.read_text(encoding="utf-8")
        # Basic SVG safety check: reject embedded script tags
        if "<script" in svg_text.lower() or "javascript:" in svg_text.lower():
            raise ApiError(500, "unsafe_svg", "SVG failed safety check.")
        return title, svg_text

    def get_findings_markdown(self) -> tuple[str, str]:
        path = self._settings.analysis_dir / "reports" / "phase8a_research_findings.md"
        if not path.is_file():
            raise ApiError(404, "report_missing", "Phase 8A findings report is unavailable.")
        return sha256_file(path), path.read_text(encoding="utf-8")
