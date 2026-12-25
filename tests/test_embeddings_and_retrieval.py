"""Isolated unit tests for BenchQA Phase 3 embeddings and retrieval engines.

Synthetic vectors and mock encoders are permitted strictly inside `tests/`.
Real development evaluation runs against pinned `all-MiniLM-L6-v2` and QASPER questions.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from benchqa.chunking.schemas import ChunkRecord, SourceSpan
from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.embeddings.engine import (
    EmbeddingCache,
    EmbeddingEngine,
    compute_embedding_config_hash,
)
from benchqa.embeddings.schemas import EmbeddingConfig
from benchqa.embeddings.windowing import (
    l2_normalize,
    pool_window_embeddings,
    split_text_into_token_safe_windows,
)
from benchqa.retrieval.bm25 import BM25PaperIndex, BM25Retriever, tokenize_scientific_text
from benchqa.retrieval.dense import DenseFaissRetriever, FaissPaperIndex
from benchqa.retrieval.evaluator import evaluate_rankings_against_gold
from benchqa.retrieval.hybrid import HybridRRFRetriever, reciprocal_rank_fusion
from benchqa.retrieval.schemas import RetrievalConfig, RetrievalResultItem
from benchqa.schemas import AnswerAnnotation, GoldReference, QuestionInput


class _MockEncoder:
    """Deterministic unit-test encoder assigning repeatable float32 vectors."""

    def __init__(self, dim: int = 8, max_seq_length: int = 32) -> None:
        self._dim = dim
        self._max_seq_length = max_seq_length
        self.calls = 0
        self.seen_texts: list[str] = []

    @property
    def model_name(self) -> str:
        return "mock-encoder"

    @property
    def model_revision(self) -> str:
        return "mock-rev-1"

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def max_seq_length(self) -> int:
        return self._max_seq_length

    def encode_windows(
        self,
        texts: list[str],
        batch_size: int = 16,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        self.calls += 1
        self.seen_texts.extend(texts)
        rows = []
        for t in texts:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("cancelled")
            seed = sum(ord(ch) for ch in t) % 10000
            rng = np.random.default_rng(seed)
            rows.append(rng.standard_normal(self._dim).astype(np.float32))
        return l2_normalize(np.vstack(rows))


def _make_chunk(paper_id: str, idx: int, text: str, para_id: str | None = None) -> ChunkRecord:
    pid = para_id or f"{paper_id}::s0::p{idx}"
    return ChunkRecord(
        chunk_id=f"{paper_id}::fixed_size::deadbeef::{idx:04d}",
        paper_id=paper_id,
        strategy="fixed_size",
        config_hash="deadbeef" * 8,
        chunk_order=idx,
        section_name="Section",
        section_path="Section",
        source_paragraph_ids=[pid],
        source_spans=[
            SourceSpan(
                paragraph_id=pid,
                section_index=0,
                section_name="Section",
                section_path="Section",
                para_char_start=0,
                para_char_end=len(text),
                paragraph_char_length=len(text),
                coverage_fraction=1.0,
            )
        ],
        text=text,
        token_count=len(text.split()),
        source_doc_hash="0" * 64,
    )


class TestEmbeddingWindowingAndEngine:
    def test_oversized_input_windowed_without_truncation(self) -> None:
        tok = WhitespaceOffsetTokenizer(max_length=32)
        text = " ".join(f"w{i}" for i in range(85))
        wins, stats = split_text_into_token_safe_windows(
            text=text,
            tokenizer=tok,
            max_seq_length=32,
            overlap_tokens=6,
            prefix="passage: ",
            item_id="c1",
        )
        assert stats.used_windowing is True
        assert stats.window_count >= 4
        assert stats.all_tokens_covered is True
        assert stats.covered_tokens == 85
        assert all(w.text.startswith("passage: ") for w in wins)
        assert all(w.token_count <= stats.max_content_tokens for w in wins)

    def test_token_weighted_mean_pooling_normalized(self) -> None:
        vecs = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        pooled = pool_window_embeddings(vecs, token_counts=[3, 1], normalize=True)
        expected = l2_normalize(np.asarray([0.75, 0.25], dtype=np.float32))
        assert np.allclose(pooled, expected, atol=1e-6)
        assert float(np.linalg.norm(pooled)) == pytest.approx(1.0, abs=1e-6)

    def test_query_document_prefixes_and_cache_invalidation(self, tmp_path: Path) -> None:
        tok = WhitespaceOffsetTokenizer(max_length=32)
        enc = _MockEncoder(dim=8, max_seq_length=32)
        cfg1 = EmbeddingConfig(
            model_name="mock-encoder",
            model_revision="mock-rev-1",
            tokenizer_revision="unit-test-v1",
            query_prefix="query: ",
            document_prefix="passage: ",
            window_overlap_tokens=4,
        )
        engine = EmbeddingEngine(cfg1, cache_dir=tmp_path / "emb", tokenizer=tok, backend=enc)
        d_vecs, d_meta, _ = engine.embed_documents(["d1"], ["transformer retrieval model"])
        q_vecs, q_meta, _ = engine.embed_queries(["q1"], ["what is retrieval"])
        assert d_vecs.shape == (1, 8)
        assert q_vecs.shape == (1, 8)
        assert float(np.linalg.norm(d_vecs[0])) == pytest.approx(1.0, abs=1e-6)
        assert d_meta.cache_hit is False
        assert q_meta.cache_hit is False
        assert enc.seen_texts[0].startswith("passage: ")
        assert enc.seen_texts[1].startswith("query: ")
        assert enc.calls == 2

        # Cache hit avoids encoder call
        d_vecs2, d_meta2, _ = engine.embed_documents(["d1"], ["transformer retrieval model"])
        assert d_meta2.cache_hit is True
        assert enc.calls == 2
        assert np.allclose(d_vecs, d_vecs2, atol=1e-6)

        # Changing window overlap changes config hash & invalidates cache
        cfg2 = cfg1.model_copy(update={"window_overlap_tokens": 8})
        assert compute_embedding_config_hash(cfg1) != compute_embedding_config_hash(cfg2)
        cache = EmbeddingCache(tmp_path / "emb")
        k1 = cache.make_key(cfg1, "document", ["d1"], ["text"])
        k2 = cache.make_key(cfg2, "document", ["d1"], ["text"])
        assert k1 != k2


class TestBM25DenseAndHybrid:
    def test_scientific_tokenizer_handles_hyphens_and_models(self) -> None:
        toks = tokenize_scientific_text("BERT-base achieves F1 of 89.2 on BLEU-4.")
        assert "bert-base" in toks
        assert "bert" in toks and "base" in toks
        assert "f1" in toks
        assert "bleu-4" in toks

    def test_bm25_ranking_empty_query_and_large_topk(self) -> None:
        c0 = _make_chunk("p1", 0, "sparse retrieval uses lexical bm25 term matching")
        c1 = _make_chunk("p1", 1, "transformer attention computes dense embeddings")
        c2 = _make_chunk("p1", 2, "human annotation measures judge agreement")
        idx = BM25PaperIndex("p1", [c0, c1, c2])
        ret = BM25Retriever(RetrievalConfig(method="bm25", top_k=10), {"p1": idx})

        q = QuestionInput(
            question_id="q1", paper_id="p1", split="dev", question_text="lexical bm25"
        )
        hits = ret.retrieve(q, top_k=10)
        assert len(hits) == 3  # top_k > chunk count handled cleanly
        assert hits[0].chunk_id == c0.chunk_id
        assert hits[0].rank == 1

        # Empty query returns []
        q_empty = QuestionInput(question_id="q2", paper_id="p1", split="dev", question_text="   ")
        assert ret.retrieve(q_empty, top_k=5) == []

        # Wrong paper returns [] (within-paper isolation)
        q_other = QuestionInput(question_id="q3", paper_id="p2", split="dev", question_text="bm25")
        assert ret.retrieve(q_other, top_k=5) == []

    def test_faiss_matches_numpy_cosine_exact_and_persists(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(42)
        chunks = [_make_chunk("p1", i, f"chunk {i}") for i in range(12)]
        doc_vecs = l2_normalize(rng.standard_normal((12, 16)).astype(np.float32))
        q_vec = l2_normalize(rng.standard_normal(16).astype(np.float32))

        idx = FaissPaperIndex("p1", chunks, doc_vecs, "mock-emb", "rev-1")
        faiss_hits = idx.search(q_vec, top_k=12)

        # Independent NumPy cosine similarity reference
        np_scores = doc_vecs @ q_vec
        expected_order = sorted(
            zip([c.chunk_id for c in chunks], [float(s) for s in np_scores], strict=True),
            key=lambda x: (-round(x[1], 7), x[0]),
        )
        assert [c.chunk_id for c, _ in faiss_hits] == [cid for cid, _ in expected_order]
        assert np.allclose(
            [s for _, s in faiss_hits],
            [s for _, s in expected_order],
            atol=1e-5,
        )

        # Save, reload, and confirm identical rankings
        idx_dir = tmp_path / "faiss_p1"
        idx.save(idx_dir)
        reloaded = FaissPaperIndex.load(idx_dir, chunks, doc_vecs, "mock-emb", "rev-1")
        assert reloaded is not None
        assert [c.chunk_id for c, _ in reloaded.search(q_vec, top_k=5)] == [
            c.chunk_id for c, _ in faiss_hits[:5]
        ]
        # Stale revision invalidates persisted FAISS index
        assert FaissPaperIndex.load(idx_dir, chunks, doc_vecs, "mock-emb", "rev-OLD") is None

    def test_cross_paper_chunk_rejected(self) -> None:
        c_bad = _make_chunk("p_other", 0, "wrong paper")
        with pytest.raises(ValueError):
            BM25PaperIndex("p1", [c_bad])
        with pytest.raises(ValueError):
            FaissPaperIndex("p1", [c_bad], np.ones((1, 4), dtype=np.float32), "m", "r")

    def test_rrf_formula_duplicates_and_hybrid(self) -> None:
        c0 = _make_chunk("p1", 0, "alpha beta")
        c1 = _make_chunk("p1", 1, "beta gamma")
        c2 = _make_chunk("p1", 2, "gamma delta")

        def _item(c: ChunkRecord, rank: int, method: str, score: float) -> RetrievalResultItem:
            return RetrievalResultItem(
                question_id="q1",
                paper_id="p1",
                chunk_id=c.chunk_id,
                rank=rank,
                score=score,
                retrieval_method=method,  # type: ignore[arg-type]
                chunking_strategy="fixed_size",
                config_hash="abc",
                text=c.text,
                source_paragraph_ids=c.source_paragraph_ids,
                source_spans=c.source_spans,
                latency_ms=0.1,
                token_count=c.token_count,
            )

        # Duplicate c0 in bm25 list must be ignored
        fused = reciprocal_rank_fusion(
            rankings={
                "bm25": [
                    _item(c0, 1, "bm25", 5.0),
                    _item(c0, 2, "bm25", 4.0),
                    _item(c1, 3, "bm25", 2.0),
                ],
                "dense": [
                    _item(c1, 1, "dense", 0.9),
                    _item(c2, 2, "dense", 0.8),
                    _item(c0, 3, "dense", 0.7),
                ],
            },
            rrf_k=60,
            top_k=3,
        )
        score_map = {item.chunk_id: s for item, s, _ in fused}
        # Hand-computed: c0 = 1/61 + 1/63; c1 = 1/63 + 1/61 -> tie broken by chunk_id
        assert score_map[c0.chunk_id] == pytest.approx(1 / 61 + 1 / 63)
        assert score_map[c1.chunk_id] == pytest.approx(1 / 63 + 1 / 61)
        assert score_map[c2.chunk_id] == pytest.approx(1 / 62)

        # End-to-end HybridRRFRetriever with BM25 + FAISS
        bm25_idx = BM25PaperIndex("p1", [c0, c1, c2])
        bm25_ret = BM25Retriever(RetrievalConfig(method="bm25", top_k=3), {"p1": bm25_idx})
        vecs = np.asarray([[1, 0, 0, 0], [0.8, 0.2, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
        faiss_idx = FaissPaperIndex("p1", [c0, c1, c2], vecs, "mock", "r1")
        dense_ret = DenseFaissRetriever(
            RetrievalConfig(
                method="dense", top_k=3, embedding_model="mock", embedding_revision="r1"
            ),
            {"p1": faiss_idx},
            {"q1": l2_normalize(np.asarray([1, 0, 0, 0], dtype=np.float32))},
        )
        hybrid_ret = HybridRRFRetriever(
            RetrievalConfig(
                method="hybrid",
                top_k=2,
                candidate_depth=3,
                embedding_model="mock",
                embedding_revision="r1",
            ),
            bm25_retriever=bm25_ret,
            dense_retriever=dense_ret,
        )
        q = QuestionInput(question_id="q1", paper_id="p1", split="dev", question_text="alpha beta")
        out = hybrid_ret.retrieve(q, top_k=2)
        assert len(out) == 2
        assert out[0].chunk_id == c0.chunk_id
        assert len(out[0].component_ranks) == 2
        assert all(r.paper_id == "p1" for r in out)

    def test_retrieval_metric_integration_and_leakage_guard(self) -> None:
        c0 = _make_chunk("p1", 0, "gold evidence text", para_id="p1::s0::p0")
        q1 = QuestionInput(question_id="q1", paper_id="p1", split="dev", question_text="find it")
        q2 = QuestionInput(question_id="q2", paper_id="p1", split="dev", question_text="unans")
        g1 = GoldReference(
            question_id="q1",
            paper_id="p1",
            split="dev",
            annotations=[
                AnswerAnnotation(
                    annotation_index=0, answer_type="extractive", extractive_spans=["x"]
                )
            ],
            gold_paragraph_ids=["p1::s0::p0"],
            is_primary_eval_eligible=True,
        )
        g2 = GoldReference(
            question_id="q2",
            paper_id="p1",
            split="dev",
            annotations=[
                AnswerAnnotation(annotation_index=0, answer_type="unanswerable", unanswerable=True)
            ],
            gold_paragraph_ids=[],
            is_unanswerable=True,
            is_primary_eval_eligible=False,
        )
        item = RetrievalResultItem(
            question_id="q1",
            paper_id="p1",
            chunk_id=c0.chunk_id,
            rank=1,
            score=1.0,
            retrieval_method="bm25",
            chunking_strategy="fixed_size",
            config_hash="abc",
            text=c0.text,
            source_paragraph_ids=c0.source_paragraph_ids,
            source_spans=c0.source_spans,
            latency_ms=0.2,
            token_count=3,
        )
        stats, rows = evaluate_rankings_against_gold(
            questions=[q1, q2],
            gold_by_qid={"q1": g1, "q2": g2},
            rankings_by_qid={"q1": [item], "q2": []},
            paragraph_lengths={"p1::s0::p0": len(c0.text)},
            top_k_values=[3],
        )
        assert stats["total_questions"] == 2
        assert stats["questions_without_mapped_gold"] == 1
        k3 = stats["metrics_by_k"]["3"]["primary_eligible_subset"]  # type: ignore[index]
        assert k3["recall_at_k"] == pytest.approx(1.0)
        assert k3["coverage_weighted_recall_at_k"] == pytest.approx(1.0)
        assert k3["defined_count"] == 1
        assert k3["undefined_count"] == 1
        assert len(rows) == 2

        with pytest.raises(ValidationError):
            RetrievalConfig(method="bm25", scope="cross_paper")  # type: ignore[arg-type]
