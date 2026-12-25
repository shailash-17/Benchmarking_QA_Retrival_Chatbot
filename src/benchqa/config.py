"""Configuration loader and validation for BenchQA.

Loads YAML configuration files relative to the workspace root, resolves paths
deterministically, and computes SHA-256 fingerprints for reproducibility.
No API keys or secrets are stored in or printed from config objects.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the BenchQA repository root containing `pyproject.toml` and `configs/`."""
    candidate = (start or Path(__file__)).resolve()
    if candidate.is_file():
        candidate = candidate.parent
    for parent in (candidate, *candidate.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise FileNotFoundError(
        f"Could not locate BenchQA repo root starting from {candidate}. "
        "Expected pyproject.toml and configs/ directory."
    )


class ProjectSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = "benchqa"
    version: str = "0.1.0"
    environment: str = "development"


class PathSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    data_dir: str = "data"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    benchmark_dir: str = "data/benchmark"
    db_path: str = "data/benchqa.db"
    cache_dir: str = "cache"
    embedding_cache_dir: str = "cache/embeddings"
    index_cache_dir: str = "cache/indexes"
    artifacts_dir: str = "artifacts"
    logs_dir: str = "logs"

    def resolve(self, repo_root: Path) -> dict[str, Path]:
        """Resolve all configured relative paths against `repo_root`."""
        return {
            field_name: (repo_root / value).resolve()
            for field_name, value in self.model_dump().items()
        }


class RuntimeSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    device: str = "cpu"
    num_workers: int = 1
    deterministic: bool = True
    log_level: str = "INFO"
    redact_secrets_in_logs: bool = True


class BaseConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    seed: int = 42
    paths: PathSettings = Field(default_factory=PathSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)


class DatasetSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = "allenai/qasper"
    format: str = "parquet"
    revision: str | None = None
    source_splits: list[str] = Field(default_factory=lambda: ["train", "validation"])
    language: str = "en"
    domain: str = "nlp_research_papers"


class CorpusSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    target_paper_count: int = 180
    min_papers: int = 150
    max_papers: int = 200
    sampling_seed: int = 42
    require_title: bool = True
    require_abstract: bool = True
    require_full_text: bool = True
    min_paragraphs: int = 1
    min_questions: int = 1
    require_at_least_one_answerable_question_with_evidence: bool = True


class SplitSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    unit: str = "paper"
    dev_paper_count: int = 36
    eval_paper_count: int = 144
    dev_fraction: float = 0.20
    eval_fraction: float = 0.80
    stratify_by: str = "answer_type_presence"
    freeze_manifest: bool = True
    allow_overwrite_frozen: bool = False
    manifest_filename: str = "benchmark_manifest.json"


class QuestionPolicySettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    preserve_all_answer_types: list[str] = Field(
        default_factory=lambda: ["extractive", "abstractive", "yes_no", "unanswerable"]
    )
    primary_eval_filter: str = "answerable_with_evidence"
    report_unanswerable_separately: bool = True
    keep_all_eligible_questions_in_paper: bool = True


class RetrievalScopeSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    default: str = "within_paper"


class EvidenceMatchingSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")
    primary_method: str = "paragraph_id_overlap"
    secondary_method: str = "normalized_text_overlap"
    secondary_overlap_threshold: float = 0.80


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_version: str = "1.0.0"
    benchmark_version: str = "1.0.0"
    benchmark_id: str = "qasper_en_180_v1"
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    corpus: CorpusSettings = Field(default_factory=CorpusSettings)
    splits: SplitSettings = Field(default_factory=SplitSettings)
    question_policy: QuestionPolicySettings = Field(default_factory=QuestionPolicySettings)
    retrieval_scope: RetrievalScopeSettings = Field(default_factory=RetrievalScopeSettings)
    evidence_matching: EvidenceMatchingSettings = Field(default_factory=EvidenceMatchingSettings)


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file safely and return a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def load_base_config(path: Path | None = None, repo_root: Path | None = None) -> BaseConfig:
    """Load and validate `configs/base.yaml`."""
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "base.yaml")
    return BaseConfig.model_validate(load_yaml(cfg_path))


def load_benchmark_config(
    path: Path | None = None, repo_root: Path | None = None
) -> BenchmarkConfig:
    """Load and validate `configs/benchmark.yaml`."""
    root = repo_root or find_repo_root()
    cfg_path = path or (root / "configs" / "benchmark.yaml")
    return BenchmarkConfig.model_validate(load_yaml(cfg_path))


def canonical_json(data: Any) -> str:
    """Serialize data deterministically for hashing and manifests."""
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    """Compute hex SHA-256 hash of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 hash of a file's raw bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(model: BaseModel) -> str:
    """Return a deterministic SHA-256 hash for a validated Pydantic config object."""
    return sha256_text(canonical_json(model.model_dump(mode="json")))
