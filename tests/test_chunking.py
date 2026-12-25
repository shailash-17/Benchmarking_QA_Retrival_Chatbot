"""Isolated unit tests for BenchQA Phase 2 chunking engine.

Uses lightweight test-only tokenizers and mock embedders permitted exclusively inside `tests/`.
Production semantic chunking runs against real `sentence-transformers/all-MiniLM-L6-v2`.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from benchqa.chunking.base import compute_config_hash
from benchqa.chunking.cache import ChunkCache, compute_chunk_cache_key
from benchqa.chunking.fixed import FixedSizeChunker
from benchqa.chunking.runner import run_chunking_batch
from benchqa.chunking.schemas import ChunkingConfig
from benchqa.chunking.section_aware import SectionAwareChunker
from benchqa.chunking.semantic import (
    SemanticChunker,
    UnitEmbeddingCache,
    build_semantic_units,
    compute_adjacent_cosine_similarities,
    split_paragraph_sentences_with_offsets,
)
from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.chunking.validation import (
    compute_paragraph_evidence_coverage,
    validate_paper_chunks,
)
from benchqa.schemas import PaperRecord, ParagraphRecord, SectionRecord


class _DeterministicTopicEmbedder:
    """Test-only mock embedder assigning orthogonal vectors based on topic keyword."""

    def __init__(self, max_seq_length: int = 128) -> None:
        self._max_seq_length = max_seq_length
        self.call_count = 0

    @property
    def model_name(self) -> str:
        return "mock-topic-embedder"

    @property
    def model_revision(self) -> str:
        return "test-rev-1"

    @property
    def embedding_dim(self) -> int:
        return 3

    @property
    def max_seq_length(self) -> int:
        return self._max_seq_length

    def embed(
        self,
        texts: list[str],
        batch_size: int = 16,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        self.call_count += 1
        vecs = []
        for t in texts:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("cancelled")
            low = t.lower()
            if "dataset" in low or "corpus" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "model" in low or "transformer" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def _make_rich_paper(paper_id: str = "paper1") -> PaperRecord:
    abs_text = "We introduce a retrieval benchmark for scientific papers."
    intro_1 = "Question answering over scientific papers requires accurate evidence retrieval."
    intro_2 = "Prior work relies on sparse keyword search without checking faithfulness."
    method_1 = " ".join([f"method_word_{i}" for i in range(60)]) + "."
    short_sec = "Ethics statement."
    paras = [
        ParagraphRecord(
            paragraph_id=f"{paper_id}::abs::0",
            paper_id=paper_id,
            section_index=-1,
            section_name="Abstract",
            paragraph_index=0,
            text=abs_text,
            is_abstract=True,
        ),
        ParagraphRecord(
            paragraph_id=f"{paper_id}::s0::p0",
            paper_id=paper_id,
            section_index=0,
            section_name="Introduction",
            paragraph_index=0,
            text=intro_1,
        ),
        ParagraphRecord(
            paragraph_id=f"{paper_id}::s0::p1",
            paper_id=paper_id,
            section_index=0,
            section_name="Introduction",
            paragraph_index=1,
            text=intro_2,
        ),
        ParagraphRecord(
            paragraph_id=f"{paper_id}::s1::p0",
            paper_id=paper_id,
            section_index=1,
            section_name="Methodology ::: Core Design",
            paragraph_index=0,
            text=method_1,
        ),
        ParagraphRecord(
            paragraph_id=f"{paper_id}::s2::p0",
            paper_id=paper_id,
            section_index=2,
            section_name="Ethics",
            paragraph_index=0,
            text=short_sec,
        ),
    ]
    sections = [
        SectionRecord(
            section_index=0,
            section_name="Introduction",
            paragraph_ids=[paras[1].paragraph_id, paras[2].paragraph_id],
        ),
        SectionRecord(
            section_index=1,
            section_name="Methodology ::: Core Design",
            paragraph_ids=[paras[3].paragraph_id],
        ),
        SectionRecord(
            section_index=2, section_name="Ethics", paragraph_ids=[paras[4].paragraph_id]
        ),
    ]
    return PaperRecord(
        paper_id=paper_id,
        source_split="train",
        title="Test Paper",
        abstract=abs_text,
        sections=sections,
        paragraphs=paras,
        raw_record_sha256="a" * 64,
    )


def _empty_paper() -> PaperRecord:
    return PaperRecord(
        paper_id="empty_p",
        source_split="train",
        title="Empty",
        abstract="",
        sections=[],
        paragraphs=[],
        raw_record_sha256="b" * 64,
    )


class TestFixedSizeChunker:
    def test_overlap_forward_progress_and_full_coverage(self) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="fixed_size",
            target_tokens=20,
            overlap_tokens=5,
            max_tokens=32,
            min_tokens=4,
            tokenizer_model=tok.identifier,
            tokenizer_revision=tok.revision,
        )
        chunker = FixedSizeChunker(cfg, tok)
        chunks = chunker.chunk_paper(paper)
        assert len(chunks) > 2
        report = validate_paper_chunks(paper, chunks, cfg)
        assert report.valid is True, report.errors
        assert report.char_coverage_ratio == pytest.approx(1.0)
        assert report.paragraph_coverage_ratio == pytest.approx(1.0)

        # Verify actual token overlap between first two consecutive chunks
        t0 = chunks[0].text.split()
        t1 = chunks[1].text.split()
        assert t0[-5:] == t1[:5]

    def test_empty_and_short_documents(self) -> None:
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="fixed_size",
            target_tokens=32,
            overlap_tokens=4,
            max_tokens=64,
            min_tokens=1,
            tokenizer_model=tok.identifier,
            tokenizer_revision=tok.revision,
        )
        chunker = FixedSizeChunker(cfg, tok)
        assert chunker.chunk_paper(_empty_paper()) == []

        short_p = _make_rich_paper("short")
        short_p.paragraphs = [short_p.paragraphs[0]]
        chunks = chunker.chunk_paper(short_p)
        assert len(chunks) == 1
        assert validate_paper_chunks(short_p, chunks, cfg).valid is True

    def test_invalid_overlap_raises(self) -> None:
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="fixed_size", target_tokens=16, overlap_tokens=16, max_tokens=32
        )
        with pytest.raises(ValueError):
            FixedSizeChunker(cfg, tok)

    def test_deterministic_ids(self) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="fixed_size", target_tokens=24, overlap_tokens=4, max_tokens=40
        )
        c1 = FixedSizeChunker(cfg, tok).chunk_paper(paper)
        c2 = FixedSizeChunker(cfg, tok).chunk_paper(paper)
        assert [c.chunk_id for c in c1] == [c.chunk_id for c in c2]
        assert [c.text for c in c1] == [c.text for c in c2]


class TestSectionAwareChunker:
    def test_preserves_section_boundaries_and_splits_oversized_para(self) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="section_aware",
            target_tokens=25,
            overlap_tokens=5,
            max_tokens=35,
            min_tokens=5,
            merge_short_sections=False,
            tokenizer_model=tok.identifier,
            tokenizer_revision=tok.revision,
        )
        chunks = SectionAwareChunker(cfg, tok).chunk_paper(paper)
        report = validate_paper_chunks(paper, chunks, cfg)
        assert report.valid is True, report.errors
        assert report.char_coverage_ratio == pytest.approx(1.0)
        # Abstract, Intro, Methodology (split into >1), Ethics stay separate
        paths = [c.section_path for c in chunks]
        assert paths[0] == "Abstract"
        assert "Methodology > Core Design" in paths
        assert paths[-1] == "Ethics"
        assert all(";" not in p for p in paths)

    def test_section_overlap_paragraphs_option(self) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="section_aware",
            target_tokens=16,
            overlap_tokens=4,
            max_tokens=32,
            section_overlap_paragraphs=1,
            tokenizer_model=tok.identifier,
            tokenizer_revision=tok.revision,
        )
        chunks = SectionAwareChunker(cfg, tok).chunk_paper(paper)
        assert validate_paper_chunks(paper, chunks, cfg).valid is True


class TestSemanticChunker:
    def test_sentence_splitter_respects_scientific_abbreviations(self) -> None:
        text = "As shown in Fig. 1 and Smith et al. (2020), F1 improves. Next we test recall."
        spans = split_paragraph_sentences_with_offsets(text)
        sents = [text[s:e] for s, e in spans]
        assert len(sents) == 2
        assert sents[0].startswith("As shown in Fig. 1")
        assert sents[1] == "Next we test recall."

    def test_semantic_boundaries_and_embedding_cache(self, tmp_path: Path) -> None:
        p = PaperRecord(
            paper_id="sem1",
            source_split="train",
            title="Sem",
            abstract="The dataset contains papers. The corpus covers NLP.",
            sections=[
                SectionRecord(
                    section_index=0,
                    section_name="Method",
                    paragraph_ids=["sem1::s0::p0"],
                )
            ],
            paragraphs=[
                ParagraphRecord(
                    paragraph_id="sem1::abs::0",
                    paper_id="sem1",
                    section_index=-1,
                    section_name="Abstract",
                    paragraph_index=0,
                    text="The dataset contains papers. The corpus covers NLP.",
                    is_abstract=True,
                ),
                ParagraphRecord(
                    paragraph_id="sem1::s0::p0",
                    paper_id="sem1",
                    section_index=0,
                    section_name="Method",
                    paragraph_index=0,
                    text=(
                        "Our transformer model encodes text. The model uses attention. "
                        "Finally we report latency. Evaluation takes seconds."
                    ),
                ),
            ],
            raw_record_sha256="c" * 64,
        )
        tok = WhitespaceOffsetTokenizer(max_length=128)
        embedder = _DeterministicTopicEmbedder(max_seq_length=128)
        emb_cache = UnitEmbeddingCache(tmp_path / "emb_cache")
        cfg = ChunkingConfig(
            strategy="semantic",
            target_tokens=20,
            overlap_tokens=0,
            max_tokens=40,
            min_tokens=4,
            semantic_threshold_mode="fixed",
            semantic_similarity_threshold=0.5,
            tokenizer_model=tok.identifier,
            tokenizer_revision=tok.revision,
            semantic_model=embedder.model_name,
            semantic_model_revision=embedder.model_revision,
        )
        chunker = SemanticChunker(cfg, tok, embedder, embedding_cache=emb_cache)
        chunks = chunker.chunk_paper(p)
        assert embedder.call_count == 1
        assert len(chunks) == 3  # dataset/corpus, model/transformer, latency/eval
        assert validate_paper_chunks(p, chunks, cfg).valid is True

        # Second call MUST reuse embedding cache (zero extra embed calls)
        chunks2 = chunker.chunk_paper(p)
        assert embedder.call_count == 1
        assert chunker.last_embedding_cache_hit is True
        assert [c.chunk_id for c in chunks] == [c.chunk_id for c in chunks2]

    def test_semantic_subsplits_long_sentence_without_truncation(self) -> None:
        long_sent = " ".join([f"tok{i}" for i in range(60)])
        p = _make_rich_paper("long")
        p.paragraphs = [
            ParagraphRecord(
                paragraph_id="long::s0::p0",
                paper_id="long",
                section_index=0,
                section_name="S",
                paragraph_index=0,
                text=long_sent,
            )
        ]
        tok = WhitespaceOffsetTokenizer(max_length=20)
        units = build_semantic_units(p, tok, embed_max_tokens=20)
        assert len(units) >= 4
        assert all(u.token_count <= 18 for u in units)

    def test_cosine_similarities_math(self) -> None:
        vecs = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        sims = compute_adjacent_cosine_similarities(vecs)
        assert sims[0] == pytest.approx(1.0)
        assert sims[1] == pytest.approx(0.0)


class TestCachingAndEvidenceCoverage:
    def test_chunk_cache_reuses_and_invalidates_on_config_change(self, tmp_path: Path) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg1 = ChunkingConfig(
            strategy="fixed_size", target_tokens=20, overlap_tokens=4, max_tokens=32
        )
        cfg2 = ChunkingConfig(
            strategy="fixed_size", target_tokens=30, overlap_tokens=4, max_tokens=40
        )

        cache = ChunkCache(tmp_path / "chunks")
        chunks = FixedSizeChunker(cfg1, tok).chunk_paper(paper)
        key1 = cache.save(paper, cfg1, chunks)
        loaded, loaded_key = cache.load(paper, cfg1)
        assert loaded is not None
        assert loaded_key == key1
        assert [c.chunk_id for c in loaded] == [c.chunk_id for c in chunks]

        # Config change yields distinct cache key (cache miss)
        miss, key2 = cache.load(paper, cfg2)
        assert miss is None
        assert key2 != key1
        assert compute_config_hash(cfg1) != compute_config_hash(cfg2)

        # Corrupted cached file triggers invalidation
        entry_file = next((tmp_path / "chunks").rglob("chunks.jsonl"))
        entry_file.write_text("{corrupt\n", encoding="utf-8")
        assert cache.load(paper, cfg1)[0] is None

    def test_runner_uses_cache_on_repeat(self, tmp_path: Path) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="fixed_size", target_tokens=20, overlap_tokens=4, max_tokens=32
        )

        s1 = run_chunking_batch(
            [paper],
            cfg,
            chunk_cache_dir=tmp_path / "c",
            embedding_cache_dir=tmp_path / "e",
            output_dir=tmp_path / "out",
            tokenizer=tok,
            show_progress=False,
        )
        s2 = run_chunking_batch(
            [paper],
            cfg,
            chunk_cache_dir=tmp_path / "c",
            embedding_cache_dir=tmp_path / "e",
            tokenizer=tok,
            show_progress=False,
        )
        assert s1["cache"]["chunk_cache_misses"] == 1  # type: ignore[index]
        assert s2["cache"]["chunk_cache_hits"] == 1  # type: ignore[index]
        assert s1["stats"]["all_papers_valid"] is True  # type: ignore[index]

    def test_partial_paragraph_coverage_extension(self) -> None:
        paper = _make_rich_paper()
        tok = WhitespaceOffsetTokenizer()
        cfg = ChunkingConfig(
            strategy="fixed_size", target_tokens=16, overlap_tokens=0, max_tokens=32
        )
        chunks = FixedSizeChunker(cfg, tok).chunk_paper(paper)
        target_pid = "paper1::s1::p0"
        para_len = len(paper.paragraphs[3].text)
        # Only one small chunk referencing target_pid should report partial coverage < 1.0
        one_chunk = [c for c in chunks if target_pid in c.source_paragraph_ids][:1]
        cov_partial = compute_paragraph_evidence_coverage(
            one_chunk, [target_pid], {target_pid: para_len}
        )
        assert 0.0 < cov_partial[target_pid] < 1.0
        # All chunks referencing target_pid cover ~100%
        all_cov = compute_paragraph_evidence_coverage(chunks, [target_pid], {target_pid: para_len})
        assert all_cov[target_pid] > 0.99

    def test_chunk_key_changes_with_model_revision(self) -> None:
        c1 = ChunkingConfig(strategy="semantic", semantic_model="m", semantic_model_revision="rev1")
        c2 = ChunkingConfig(strategy="semantic", semantic_model="m", semantic_model_revision="rev2")
        assert compute_chunk_cache_key("doc", c1) != compute_chunk_cache_key("doc", c2)
