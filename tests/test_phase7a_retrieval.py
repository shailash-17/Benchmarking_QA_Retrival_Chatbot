"""Isolated automated unit tests for Phase 7A retrieval helpers."""

from __future__ import annotations

from benchqa.chunking.schemas import ChunkRecord
from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.experiments.phase7a_retrieval import (
    PHASE7A_UNIQUE_CONFIGS,
    pack_chunks_under_token_budget,
)


def _chunk(cid: str, words: int) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=cid,
        paper_id="p1",
        strategy="fixed_size",
        config_hash="abc",
        chunk_order=0,
        section_name="Intro",
        section_path="Intro",
        source_paragraph_ids=["p1::s0::p0"],
        source_spans=[],
        text=" ".join(["tok"] * words),
        token_count=words,
        source_doc_hash="doc",
    )


def test_phase7a_has_7_unique_configs_and_bm25_uses_no_embeddings() -> None:
    ids = {c["config_id"] for c in PHASE7A_UNIQUE_CONFIGS}
    assert len(ids) == 7
    bm25 = next(c for c in PHASE7A_UNIQUE_CONFIGS if c["method"] == "bm25")
    assert bm25["embedding"] is None


def test_pack_chunks_under_token_budget_no_truncation() -> None:
    tok = WhitespaceOffsetTokenizer()
    chunks = [_chunk("c1", 60), _chunk("c2", 60), _chunk("c3", 60)]
    sup, exc, used = pack_chunks_under_token_budget(chunks, 130, tok)
    assert [c.chunk_id for c in sup] == ["c1", "c2"]
    assert [c.chunk_id for c in exc] == ["c3"]
    assert used == 120
