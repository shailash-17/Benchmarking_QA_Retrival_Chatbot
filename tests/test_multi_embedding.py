"""Isolated unit tests for Phase 4 multi-model profiles, unloading, isolation, and bootstrap."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from benchqa.chunking.schemas import ChunkRecord, SourceSpan
from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.config import find_repo_root
from benchqa.embeddings.comparison import paired_paper_bootstrap
from benchqa.embeddings.engine import (
    EmbeddingCache,
    EmbeddingEngine,
    compute_embedding_config_hash,
    load_model_profiles,
)
from benchqa.embeddings.schemas import EmbeddingConfig, EmbeddingModelProfile
from benchqa.embeddings.windowing import l2_normalize
from benchqa.retrieval.dense import FaissPaperIndex


class _UnloadableMockEncoder:
    def __init__(self, name: str, rev: str, dim: int = 8, max_seq: int = 32) -> None:
        self._name = name
        self._rev = rev
        self._dim = dim
        self._max_seq = max_seq
        self.unloaded = False
        self.seen: list[str] = []

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def model_revision(self) -> str:
        return self._rev

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def max_seq_length(self) -> int:
        return self._max_seq

    def encode_windows(
        self,
        texts: list[str],
        batch_size: int = 16,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        self.seen.extend(texts)
        rows = []
        for t in texts:
            rng = np.random.default_rng((sum(ord(c) for c in t) + len(self._name)) % 10000)
            rows.append(rng.standard_normal(self._dim).astype(np.float32))
        return l2_normalize(np.vstack(rows))

    def unload(self) -> None:
        self.unloaded = True


def test_yaml_model_profiles_valid_and_safe() -> None:
    root = find_repo_root()
    profiles, raw = load_model_profiles(root / "configs" / "embedding_models.yaml")
    assert set(profiles.keys()) == {"minilm_l6_v2", "bge_small_en_v1_5", "gte_small"}
    for p in profiles.values():
        assert p.trust_remote_code is False
        assert p.embedding_dim == 384
        assert p.estimated_download_mb <= 200.0
    assert profiles["bge_small_en_v1_5"].native_pooling == "cls_token"
    assert profiles["bge_small_en_v1_5"].query_prefix.startswith("Represent this sentence")
    assert profiles["minilm_l6_v2"].max_seq_length == 256
    assert profiles["gte_small"].max_seq_length == 512
    assert raw["runtime"]["cpu_threads"] == 2


def test_model_cache_isolation_and_native_pooling_hash(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb")
    c_mean = EmbeddingConfig(model_name="m", model_revision="r1", native_pooling="mean_tokens")
    c_cls = EmbeddingConfig(model_name="m", model_revision="r1", native_pooling="cls_token")
    c_pref = EmbeddingConfig(
        model_name="m",
        model_revision="r1",
        native_pooling="cls_token",
        query_prefix="Represent this sentence: ",
    )
    assert compute_embedding_config_hash(c_mean) != compute_embedding_config_hash(c_cls)
    assert compute_embedding_config_hash(c_cls) != compute_embedding_config_hash(c_pref)
    assert cache.make_key(c_mean, "query", ["q1"], ["hi"]) != cache.make_key(
        c_cls, "query", ["q1"], ["hi"]
    )
    assert cache.make_key(c_cls, "query", ["q1"], ["hi"]) != cache.make_key(
        c_pref, "query", ["q1"], ["hi"]
    )


def test_engine_unload_and_profile_formatting(tmp_path: Path) -> None:
    profile = EmbeddingModelProfile(
        alias="p_test",
        model_name="mock/bge",
        model_revision="rev1",
        tokenizer_name="mock/bge",
        tokenizer_revision="rev1",
        license="mit",
        architecture="BertModel",
        embedding_dim=8,
        max_seq_length=32,
        native_pooling="cls_token",
        query_prefix="Represent this sentence: ",
        document_prefix="",
        window_overlap_tokens=4,
    )
    enc = _UnloadableMockEncoder("mock/bge", "rev1", dim=8, max_seq=32)
    tok = WhitespaceOffsetTokenizer(max_length=32)
    engine = EmbeddingEngine(
        profile.to_embedding_config(), cache_dir=tmp_path / "c", tokenizer=tok, backend=enc
    )
    vecs, meta, _ = engine.embed_queries(["q1"], ["retrieval benchmark"])
    assert vecs.shape == (1, 8)
    assert meta.native_pooling == "cls_token"
    assert enc.seen[0] == "Represent this sentence: retrieval benchmark"
    assert engine.model_loaded is True
    engine.unload()
    assert enc.unloaded is True
    assert engine.model_loaded is False


def test_faiss_index_rejects_other_model_revision(tmp_path: Path) -> None:
    chunk = ChunkRecord(
        chunk_id="p1::fixed_size::abcd1234::0000",
        paper_id="p1",
        strategy="fixed_size",
        config_hash="a" * 64,
        chunk_order=0,
        section_name="S",
        section_path="S",
        source_paragraph_ids=["p1::s0::p0"],
        source_spans=[
            SourceSpan(
                paragraph_id="p1::s0::p0",
                section_index=0,
                section_name="S",
                section_path="S",
                para_char_start=0,
                para_char_end=5,
                paragraph_char_length=5,
                coverage_fraction=1.0,
            )
        ],
        text="hello",
        token_count=1,
        source_doc_hash="b" * 64,
    )
    vecs = l2_normalize(np.asarray([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    idx = FaissPaperIndex("p1", [chunk], vecs, "model-a", "rev-1")
    idx.save(tmp_path / "idx")
    assert FaissPaperIndex.load(tmp_path / "idx", [chunk], vecs, "model-b", "rev-1") is None
    assert FaissPaperIndex.load(tmp_path / "idx", [chunk], vecs, "model-a", "rev-2") is None
    assert FaissPaperIndex.load(tmp_path / "idx", [chunk], vecs, "model-a", "rev-1") is not None


def test_paired_paper_bootstrap_deterministic_and_exact() -> None:
    rows_a = [
        {
            "question_id": f"q{i}",
            "paper_id": f"p{i // 2}",
            "is_primary_eval_eligible": True,
            "metrics_by_k": {"5": {"defined": True, "recall_at_k": 0.5}},
        }
        for i in range(10)
    ]
    rows_b = [
        {
            "question_id": f"q{i}",
            "paper_id": f"p{i // 2}",
            "is_primary_eval_eligible": True,
            "metrics_by_k": {"5": {"defined": True, "recall_at_k": 1.0 if i < 6 else 0.5}},
        }
        for i in range(10)
    ]
    r1 = paired_paper_bootstrap(rows_a, rows_b, "recall_at_k", k=5, n_resamples=500, seed=42)
    r2 = paired_paper_bootstrap(rows_a, rows_b, "recall_at_k", k=5, n_resamples=500, seed=42)
    assert r1 == r2
    assert r1["improved"] == 6
    assert r1["unchanged"] == 4
    assert r1["worsened"] == 0
    assert r1["mean_diff_b_minus_a"] == pytest.approx(0.3)
    assert r1["paper_count"] == 5
