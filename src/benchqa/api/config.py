"""Configuration for the BenchQA Phase 9 FastAPI backend (localhost-only defaults)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from benchqa.config import find_repo_root, load_base_config, load_benchmark_config, load_yaml

API_VERSION = "0.10.3"
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
ALLOWED_CHUNKING_STRATEGIES: tuple[str, ...] = ("fixed_size", "section_aware", "semantic")
ALLOWED_RETRIEVAL_METHODS: tuple[str, ...] = ("bm25", "dense", "hybrid")
ALLOWED_EMBEDDING_MODELS: tuple[str, ...] = (
    "minilm_l6_v2",
    "bge_small_en_v1_5",
    "gte_small",
)


@dataclass(frozen=True)
class ApiSettings:
    """Resolved backend settings with safe localhost-only and read-only defaults."""

    repo_root: Path
    benchmark_id: str
    benchmark_dir: Path
    db_path: Path
    analysis_dir: Path
    analysis_v2_dir: Path
    chunk_dev_dir: Path
    index_dev_dir: Path
    hf_cache_dir: Path
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    live_qa_enabled: bool = False
    cpu_threads: int = 2
    max_concurrent_retrievals: int = 1
    retrieval_timeout_seconds: float = 30.0
    max_query_length: int = 500
    max_top_k: int = 10
    max_page_size: int = 50

    @classmethod
    def from_repo(cls, repo_root: Path | None = None) -> ApiSettings:
        """Build settings from repository YAML configs and safe defaults."""
        root = (repo_root or find_repo_root()).resolve()
        base = load_base_config(repo_root=root)
        bmk = load_benchmark_config(repo_root=root)
        paths = base.paths.resolve(root)
        live_flag = os.environ.get("BENCHQA_ENABLE_LIVE_QA", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        api_raw = dict(load_yaml(root / "configs" / "base.yaml").get("api", {}))
        raw_origins = api_raw.get("cors_origins")
        origins = tuple(str(x) for x in raw_origins) if raw_origins else DEFAULT_CORS_ORIGINS
        return cls(
            repo_root=root,
            benchmark_id=bmk.benchmark_id,
            benchmark_dir=paths["benchmark_dir"] / bmk.benchmark_id,
            db_path=paths["db_path"],
            analysis_dir=paths["artifacts_dir"] / "phase8a_research_analysis",
            analysis_v2_dir=paths["artifacts_dir"] / "phase8b_final_research_analysis",
            chunk_dev_dir=paths["artifacts_dir"] / "chunking_dev_v1_1",
            index_dev_dir=paths["index_cache_dir"],
            hf_cache_dir=root / "models" / "hf_cache",
            host=str(api_raw.get("host") or "127.0.0.1"),
            port=int(api_raw.get("port") or 8000),
            cors_origins=origins,
            live_qa_enabled=live_flag,
        )
