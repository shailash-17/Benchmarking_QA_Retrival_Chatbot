"""Automated tests for the Phase 9 FastAPI backend (offline, zero live AI API calls)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from benchqa.api.app import create_app
from benchqa.api.config import ApiSettings


def _real_client() -> TestClient:
    return TestClient(create_app(ApiSettings.from_repo()))


def test_health_benchmark_and_phase7c_pending() -> None:
    with _real_client() as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        h = r.json()
        assert h["status"] == "ok"
        assert h["artifacts_available"] is True
        assert h["database_available"] is True
        assert h["frozen_indexes_valid"] is True
        assert h["phase7c_status"] == "completed"
        assert h["live_generation_enabled"] is False
        # Stage 2 added 288 cached responses / 311 Gemini attempts; judge & Groq unchanged
        assert h["db_counts"]["generation_cache_count"] == 407
        assert h["db_counts"]["judge_cache_count"] == 110
        assert h["db_counts"]["gemini_api_attempts"] == 439
        assert h["db_counts"]["groq_api_attempts"] == 111

        b = client.get("/api/benchmark/summary")
        assert b.status_code == 200
        bs = b.json()
        assert bs["dev_papers"] == 36
        assert bs["eval_papers"] == 144
        assert bs["primary_eval_eligible_count"] == 400
        assert (
            bs["manifest_sha256"]
            == "06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a"
        )

        p7c = client.get("/api/experiments/phase7c")
        assert p7c.status_code == 200
        pd = p7c.json()
        assert pd["status"] == "completed"
        assert pd["completed_generations"] == 288
        assert pd["completed_judgments"] == 0
        assert pd["faithfulness_status"] == "NOT_EVALUATED"
        assert pd["automated_faithfulness"] is None
        assert pd["supported_answer_coverage"] is None
        assert pd["judge_based_abstention_appropriateness"] is None
        assert len(pd["objective_metrics"]) == 3
        assert pd["final_configuration_ranking"] is None


def test_papers_pagination_retrieval_filters_and_validation() -> None:
    with _real_client() as client:
        pl = client.get("/api/benchmark/papers?split=dev&offset=0&limit=5")
        assert pl.status_code == 200
        plj = pl.json()
        assert plj["total"] == 36
        assert len(plj["items"]) == 5
        assert all(i["demo_retrieval_allowed"] is True for i in plj["items"])

        assert client.get("/api/benchmark/papers/no_such_paper").status_code == 404

        pr = client.get("/api/retrieval/primary?study=Study_B_Retrieval")
        assert pr.status_code == 200
        assert pr.json()["count"] == 2

        ext = client.get("/api/retrieval/extended?method=bm25&top_k=8")
        assert ext.status_code == 200
        assert ext.json()["count"] == 1

        mb = client.get("/api/retrieval/matched-budget")
        assert mb.status_code == 200
        assert len(mb.json()["authoritative_rows"]) == 9
        assert len(mb.json()["historical_top10_rows"]) == 9

        assert client.get("/api/retrieval/breakdowns").status_code == 200
        assert client.get("/api/retrieval/efficiency").status_code == 200
        assert client.get("/api/retrieval/bootstrap").status_code == 200

        val = client.get("/api/validation/summary")
        assert val.status_code == 200
        vj = val.json()
        assert vj["final_judge_status"] == "INCONCLUSIVE"
        assert vj["validated_independently"] is False
        assert vj["faculty_mentor_review_status"] == "pending"
        assert len(vj["cohorts"]) == 3
        # Ensure raw private comments never appear
        assert "annotator_comments" not in json.dumps(vj)


def test_charts_allowlist_path_traversal_and_findings_report() -> None:
    with _real_client() as client:
        cl = client.get("/api/charts")
        assert cl.status_code == 200
        assert cl.json()["count"] == 27

        svg = client.get("/api/charts/01_chunking_recall_k8")
        assert svg.status_code == 200
        assert "image/svg+xml" in svg.headers["content-type"]
        assert "<svg " in svg.text

        assert client.get("/api/charts/..%2F..%2F.env").status_code in (400, 404)
        assert client.get("/api/charts/unknown_chart").status_code == 404

        rep = client.get("/api/reports/findings")
        assert rep.status_code == 200
        assert "Final Objective Research Findings" in rep.json()["markdown"]
        rep_v1 = client.get("/api/reports/findings?version=v1")
        assert rep_v1.status_code == 200
        assert "Phase 8A Research Findings" in rep_v1.json()["markdown"]


def test_demo_retrieve_bm25_dev_only_and_live_qa_disabled() -> None:
    with _real_client() as client:
        dev_pid = client.get("/api/benchmark/papers?split=dev&limit=1").json()["items"][0][
            "paper_id"
        ]
        eval_pid = client.get("/api/benchmark/papers?split=eval&limit=1").json()["items"][0][
            "paper_id"
        ]

        # Real BM25 dev retrieval (zero model loading, zero cloud APIs)
        ok = client.post(
            "/api/demo/retrieve",
            json={
                "paper_id": dev_pid,
                "query": "What dataset is used in this paper?",
                "strategy": "fixed_size",
                "method": "bm25",
                "top_k": 3,
            },
        )
        assert ok.status_code == 200
        oj = ok.json()
        assert oj["split"] == "dev"
        assert len(oj["chunks"]) == 3
        assert oj["chunks"][0]["score_type"] == "bm25"

        # Reject frozen eval paper!
        denied = client.post(
            "/api/demo/retrieve",
            json={"paper_id": eval_pid, "query": "test", "method": "bm25", "top_k": 3},
        )
        assert denied.status_code == 403

        # Reject unsupported method/k
        bad = client.post(
            "/api/demo/retrieve",
            json={"paper_id": dev_pid, "query": "test", "method": "magic", "top_k": 3},
        )
        assert bad.status_code == 422

        # Live QA disabled by default
        qa = client.post(
            "/api/demo/qa",
            json={"paper_id": dev_pid, "query": "What dataset?", "method": "bm25"},
        )
        assert qa.status_code == 503
        assert qa.json()["error"]["code"] == "live_generation_disabled"


def test_missing_and_corrupt_artifact_errors(tmp_path: Path) -> None:
    base = ApiSettings.from_repo()
    missing_settings = ApiSettings(
        repo_root=tmp_path,
        benchmark_id=base.benchmark_id,
        benchmark_dir=tmp_path / "bmk",
        db_path=tmp_path / "missing.db",
        analysis_dir=tmp_path / "analysis",
        analysis_v2_dir=tmp_path / "analysis_v2",
        chunk_dev_dir=tmp_path / "chunks",
        index_dev_dir=tmp_path / "indexes",
        hf_cache_dir=tmp_path / "hf",
    )
    with TestClient(create_app(missing_settings)) as client:
        assert client.get("/api/health").json()["status"] == "degraded"
        assert client.get("/api/retrieval/primary").status_code == 503

    # Corrupt dashboard JSON must return explicit 500 error (no fake fallback)
    bad_dash = tmp_path / "analysis" / "dashboard_data"
    bad_dash.mkdir(parents=True)
    (bad_dash / "benchqa_dashboard_v1.json").write_text("{corrupt", encoding="utf-8")
    with TestClient(create_app(missing_settings)) as client:
        r = client.get("/api/retrieval/primary")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "artifact_corrupt"


def test_demo_retrieve_timing_attribution_contract(monkeypatch) -> None:
    """Regression test: cold model init must be timed separately from search latency."""
    import time

    import numpy as np

    from benchqa.api.services.retrieval_demo import LocalRetrievalDemoService

    app = create_app(ApiSettings.from_repo())
    with TestClient(app) as client:
        dev_pid = client.get("/api/benchmark/papers?split=dev&limit=1").json()["items"][0][
            "paper_id"
        ]
        # 1) BM25 exposes all monotonic timing breakdown fields cleanly
        bm = client.post(
            "/api/demo/retrieve",
            json={"paper_id": dev_pid, "query": "neural network", "method": "bm25", "top_k": 3},
        )
        assert bm.status_code == 200
        bj = bm.json()
        for key in (
            "queue_wait_latency_ms",
            "model_load_latency_ms",
            "query_embedding_latency_ms",
            "index_load_latency_ms",
            "search_latency_ms",
            "end_to_end_latency_ms",
        ):
            assert isinstance(bj[key], float | int)
            assert bj[key] >= 0.0
        assert bj["model_load_latency_ms"] == 0.0
        assert bj["query_embedding_latency_ms"] == 0.0
        assert bj["end_to_end_latency_ms"] >= bj["search_latency_ms"]

        # 2) Mocked lazy dense engine (strictly inside tests/) proves cold init stays
        #    out of search_latency_ms and warm call reports model_load_latency_ms == 0.0.
        state = {"loaded": False, "loads": 0}

        class _FakeEngine:
            @property
            def model_loaded(self) -> bool:
                return state["loaded"]

            def ensure_loaded(self) -> None:
                if not state["loaded"]:
                    time.sleep(0.06)
                    state["loaded"] = True
                    state["loads"] += 1

            def embed_queries(self, ids, texts, use_cache=False, show_progress=False):
                time.sleep(0.015)
                vec = np.zeros((1, 384), dtype=np.float32)
                vec[0, 0] = 1.0
                return vec, {}, []

            def unload(self) -> None:
                state["loaded"] = False

        fake = _FakeEngine()

        def _fake_get_engine(self: LocalRetrievalDemoService, alias: str):
            t0 = time.perf_counter()
            if fake.model_loaded:
                return fake, 0.0
            fake.ensure_loaded()
            return fake, round((time.perf_counter() - t0) * 1000.0, 3)

        monkeypatch.setattr(LocalRetrievalDemoService, "_get_engine", _fake_get_engine)

        cold = client.post(
            "/api/demo/retrieve",
            json={
                "paper_id": dev_pid,
                "query": "dataset evaluation",
                "strategy": "fixed_size",
                "method": "dense",
                "embedding_model": "minilm_l6_v2",
                "top_k": 3,
            },
        )
        assert cold.status_code == 200
        cj = cold.json()
        assert state["loads"] == 1
        assert cj["model_load_latency_ms"] >= 50.0
        assert cj["query_embedding_latency_ms"] >= 10.0
        assert cj["search_latency_ms"] < 50.0
        assert cj["end_to_end_latency_ms"] >= cj["model_load_latency_ms"]

        warm = client.post(
            "/api/demo/retrieve",
            json={
                "paper_id": dev_pid,
                "query": "dataset evaluation",
                "strategy": "fixed_size",
                "method": "dense",
                "embedding_model": "minilm_l6_v2",
                "top_k": 3,
            },
        )
        assert warm.status_code == 200
        wj = warm.json()
        assert state["loads"] == 1
        assert wj["model_load_latency_ms"] == 0.0
        assert wj["query_embedding_latency_ms"] >= 10.0
        assert wj["search_latency_ms"] < 50.0
