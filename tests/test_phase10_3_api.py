"""Backend regression tests for Phase 10.3 Dashboard v2 FastAPI integration."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from benchqa.api.app import create_app
from benchqa.api.config import ApiSettings


def _client(settings: ApiSettings | None = None) -> TestClient:
    return TestClient(create_app(settings or ApiSettings.from_repo()))


def test_dashboard_v2_endpoint_and_null_faithfulness() -> None:
    with _client() as client:
        r = client.get("/api/dashboard/v2")
        assert r.status_code == 200
        d = r.json()
        assert d["schema_version"] == "2.0.0"
        p7 = d["phase7c_end_to_end"]
        assert p7["status"] == "COMPLETED"
        assert p7["total_jobs"] == 288
        assert p7["successful_jobs"] == 288
        assert p7["failed_jobs"] == 0
        assert p7["faithfulness_status"] == "NOT_EVALUATED"
        assert p7["automated_faithfulness"] is None
        assert p7["supported_answer_coverage"] is None
        assert p7["judge_based_abstention_appropriateness"] is None
        # Ensure proper numeric types (never stringified numbers)
        assert isinstance(p7["objective_metrics"][0]["total_records"], int)
        assert isinstance(p7["objective_metrics"][0]["token_f1_mean"], float)
        # Ensure full benchmark (n=400) strictly separated from subset (n=96)
        assert d["retrieval"]["primary_10"][0]["defined_denominator"] == 400
        assert p7["objective_metrics"][0]["total_records"] == 96


def test_corrupted_v2_artifact_fails_closed_without_fallback(tmp_path: Path) -> None:
    bad_dir = tmp_path / "phase8b_bad" / "dashboard_data"
    bad_dir.mkdir(parents=True)
    (bad_dir / "benchqa_dashboard_v2.json").write_text("{invalid json", encoding="utf-8")
    settings = replace(ApiSettings.from_repo(), analysis_v2_dir=tmp_path / "phase8b_bad")
    with _client(settings) as client:
        r = client.get("/api/dashboard/v2")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "artifact_v2_corrupt"
        p7 = client.get("/api/experiments/phase7c")
        assert p7.status_code == 500
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["artifacts_available"] is False


def test_non_null_faithfulness_in_v2_is_rejected(tmp_path: Path) -> None:
    base = ApiSettings.from_repo()
    real_v2 = json.loads(
        (base.analysis_v2_dir / "dashboard_data" / "benchqa_dashboard_v2.json").read_text(
            encoding="utf-8"
        )
    )
    real_v2["phase7c_end_to_end"]["automated_faithfulness"] = 0.0
    bad_dir = tmp_path / "phase8b_fake" / "dashboard_data"
    bad_dir.mkdir(parents=True)
    (bad_dir / "benchqa_dashboard_v2.json").write_text(json.dumps(real_v2), encoding="utf-8")
    settings = replace(base, analysis_v2_dir=tmp_path / "phase8b_fake")
    with _client(settings) as client:
        r = client.get("/api/dashboard/v2")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "artifact_v2_invalid_schema"


def test_charts_27_allowlist_and_v2_v1_reports() -> None:
    with _client() as client:
        cl = client.get("/api/charts")
        assert cl.status_code == 200
        data = cl.json()
        assert data["count"] == 27
        final_charts = [x for x in data["items"] if x["group"] == "final_phase8b"]
        hist_charts = [x for x in data["items"] if x["group"] == "historical_phase8a"]
        assert len(final_charts) == 15
        assert len(hist_charts) == 12

        svg = client.get("/api/charts/p8b_07_exact_match_and_token_f1")
        assert svg.status_code == 200
        assert svg.headers["content-type"].startswith("image/svg+xml")
        assert "<svg" in svg.text

        traversal = client.get("/api/charts/..%2F..%2F.env")
        assert traversal.status_code == 404

        f2 = client.get("/api/reports/findings")
        assert f2.status_code == 200
        assert f2.json()["report_id"] == "final_research_findings"
        assert "Option C" in f2.json()["markdown"]

        f1 = client.get("/api/reports/findings?version=v1")
        assert f1.status_code == 200
        assert f1.json()["report_id"] == "phase8a_research_findings"

        lim = client.get("/api/reports/limitations")
        assert lim.status_code == 200
        assert lim.json()["report_id"] == "research_limitations"
        assert "NOT_EVALUATED" in lim.json()["markdown"]


def test_citation_denominators_and_live_qa_disabled() -> None:
    with _client() as client:
        p7 = client.get("/api/experiments/phase7c").json()
        ca = p7["citation_integrity_audit"]
        assert ca["C1_bm25_k8"]["total_substantive_answers"] == 65
        assert ca["C1_bm25_k8"]["substantive_answerable_items"] == 58
        assert ca["C2_dense_minilm_k8"]["substantive_answerable_items"] == 59
        assert ca["C3_hybrid_rrf_k8"]["substantive_answerable_items"] == 61

        qa = client.post(
            "/api/demo/qa",
            json={"paper_id": "1601.02543", "query": "test question"},
        )
        assert qa.status_code in (200, 403)
        if qa.status_code == 200:
            assert qa.json()["live_generation_enabled"] is False
            assert qa.json()["status"] == "disabled"
