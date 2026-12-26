"""Isolated automated unit tests for Phase 7A.1 audit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from benchqa.experiments.phase7a1_audit import (
    _sha256_chunk_ids,
    validate_frozen_indexes_deep,
)


def test_validate_frozen_indexes_deep_passes_and_catches_leakage(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    vec_dim = 4
    rev_map = {
        "sentence-transformers/all-MiniLM-L6-v2": {"revision": "rev1", "dim": vec_dim},
    }

    for strat, chash in [
        ("fixed_size", "aaaaaaaa"),
        ("section_aware", "bbbbbbbb"),
        ("semantic", "cccccccc"),
    ]:
        c_file = chunks_dir / f"{strat}_{chash}_chunks.jsonl"
        c_file.write_text(
            json.dumps(
                {
                    "chunk_id": f"p1::{strat}::{chash}::0000",
                    "paper_id": "p1",
                    "strategy": strat,
                    "config_hash": chash,
                    "chunk_order": 0,
                    "section_name": "Intro",
                    "section_path": "Intro",
                    "source_paragraph_ids": ["p1::s0::p0"],
                    "source_spans": [],
                    "text": "hello",
                    "token_count": 1,
                    "source_doc_hash": "d1",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (chunks_dir / f"{strat}_{chash}_summary.json").write_text(
            json.dumps(
                {
                    "strategy": strat,
                    "config_hash": chash,
                    "output_chunks_file": str(c_file),
                }
            ),
            encoding="utf-8",
        )

    idx_root = tmp_path / "indexes"
    exp_ids = ["p1::fixed_size::aaaaaaaa::0000"]
    bm_dir = idx_root / "bm25" / "fixed_size_aaaaaaaa" / "p1"
    bm_dir.mkdir(parents=True)
    (bm_dir / "meta.json").write_text(
        json.dumps(
            {
                "paper_id": "p1",
                "chunk_count": 1,
                "chunk_ids": exp_ids,
                "chunk_ids_sha256": _sha256_chunk_ids(exp_ids),
                "tokenizer": "scientific_alnum_v1",
            }
        ),
        encoding="utf-8",
    )

    f_dir = idx_root / "faiss_eval" / "minilm_l6_v2_fixed_size_aaaaaaaa" / "p1"
    f_dir.mkdir(parents=True)
    index = faiss.IndexFlatIP(vec_dim)
    index.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    faiss.write_index(index, str(f_dir / "index.faiss"))
    (f_dir / "meta.json").write_text(
        json.dumps(
            {
                "paper_id": "p1",
                "index_type": "IndexFlatIP",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "embedding_revision": "rev1",
                "dim": vec_dim,
                "ntotal": 1,
                "chunk_ids": exp_ids,
                "chunk_ids_sha256": _sha256_chunk_ids(exp_ids),
            }
        ),
        encoding="utf-8",
    )

    ok = validate_frozen_indexes_deep(
        idx_root, chunks_dir, {"p1"}, {"dev_p"}, rev_map
    )
    assert ok["valid"] is True
    assert ok["bm25_index_count"] == 1
    assert ok["faiss_index_count"] == 1

    # Passing p1 as dev paper must flag split leakage!
    bad = validate_frozen_indexes_deep(
        idx_root, chunks_dir, {"p1"}, {"p1"}, rev_map
    )
    assert bad["valid"] is False
    assert any("leakage" in e for e in bad["errors_sample"])


def test_full_depth_matched_budget_and_top10_prefix_preservation() -> None:
    """Verify full-depth search preserves exact top-10 prefix and packs beyond 10 short chunks."""
    from benchqa.chunking.schemas import ChunkRecord
    from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
    from benchqa.experiments.phase7a_retrieval import (
        pack_chunks_under_token_budget,
    )

    rng = np.random.default_rng(42)
    vecs = rng.standard_normal((15, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(8)
    index.add(vecs)

    q = vecs[0:1]
    _, top10_ids = index.search(q, 10)
    _, full_ids = index.search(q, 15)
    assert list(full_ids[0][:10]) == list(top10_ids[0])

    # 15 short chunks (10 tokens each = 150 total): budget 120 must pack 12 chunks (>10 cap!)
    chunks = [
        ChunkRecord(
            chunk_id=f"p1::s::h::{i:04d}",
            paper_id="p1",
            strategy="semantic",
            config_hash="h",
            chunk_order=i,
            section_name="Intro",
            section_path="Intro",
            source_paragraph_ids=[f"p1::s0::p{i}"],
            source_spans=[],
            text=" ".join(["tok"] * 10),
            token_count=10,
            source_doc_hash="d1",
        )
        for i in range(15)
    ]
    tok = WhitespaceOffsetTokenizer()
    sup, exc, used = pack_chunks_under_token_budget(chunks, 120, tok)
    assert len(sup) == 12
    assert len(exc) == 3
    assert used == 120

    # Budget 200 exceeds total 150 tokens: all 15 supplied, 0 excluded (candidate exhaustion)
    sup2, exc2, used2 = pack_chunks_under_token_budget(chunks, 200, tok)
    assert len(sup2) == 15
    assert len(exc2) == 0
    assert used2 == 150

