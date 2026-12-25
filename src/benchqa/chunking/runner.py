"""Orchestration runner for chunking paper sets with caching, validation, and telemetry."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from tqdm import tqdm

from benchqa.chunking.base import compute_config_hash
from benchqa.chunking.cache import ChunkCache
from benchqa.chunking.fixed import FixedSizeChunker
from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord, ChunkValidationReport
from benchqa.chunking.section_aware import SectionAwareChunker
from benchqa.chunking.semantic import (
    LocalSentenceTransformerEmbedder,
    SemanticChunker,
    SentenceEmbedder,
    UnitEmbeddingCache,
)
from benchqa.chunking.stats import get_process_rss_mb, summarize_chunks
from benchqa.chunking.tokenizers import HuggingFaceTokenCounter, TokenCounter
from benchqa.chunking.validation import validate_paper_chunks
from benchqa.config import canonical_json, sha256_file
from benchqa.schemas import PaperRecord


def build_chunker(
    config: ChunkingConfig,
    tokenizer: TokenCounter,
    embedder: SentenceEmbedder | None = None,
    embedding_cache: UnitEmbeddingCache | None = None,
):
    """Instantiate the requested chunker strategy."""
    if config.strategy == "fixed_size":
        return FixedSizeChunker(config, tokenizer)
    if config.strategy == "section_aware":
        return SectionAwareChunker(config, tokenizer)
    if config.strategy == "semantic":
        if embedder is None:
            raise ValueError("SemanticChunker requires a loaded SentenceEmbedder.")
        return SemanticChunker(config, tokenizer, embedder, embedding_cache=embedding_cache)
    raise ValueError(f"Unsupported chunking strategy: {config.strategy}")


def run_chunking_batch(
    papers: Sequence[PaperRecord],
    config: ChunkingConfig,
    chunk_cache_dir: Path,
    embedding_cache_dir: Path,
    output_dir: Path | None = None,
    tokenizer: TokenCounter | None = None,
    embedder: SentenceEmbedder | None = None,
    use_cache: bool = True,
    show_progress: bool = True,
    cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    """Chunk a sequence of papers with persistent caching, provenance validation, and metrics."""
    t_start = time.perf_counter()
    rss_start = get_process_rss_mb()

    chunk_cache = ChunkCache(chunk_cache_dir)
    emb_cache = UnitEmbeddingCache(embedding_cache_dir)

    all_chunks: list[ChunkRecord] = []
    validations: list[ChunkValidationReport] = []
    cache_hits = 0
    cache_misses = 0
    embedding_cache_hits = 0

    tok = tokenizer
    emb = embedder
    chunker = None

    iterator = tqdm(papers, desc=f"Chunking ({config.strategy})", disable=not show_progress)
    for paper in iterator:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Chunking batch cancelled gracefully.")

        cached_chunks = None
        if use_cache:
            cached_chunks, _ = chunk_cache.load(paper, config)

        if cached_chunks is not None:
            cache_hits += 1
            chunks = cached_chunks
        else:
            cache_misses += 1
            # Lazy-load tokenizer & semantic model ONLY on cache miss
            if tok is None:
                tok = HuggingFaceTokenCounter(
                    model_name=config.tokenizer_model,
                    revision=config.tokenizer_revision,
                )
            if config.strategy == "semantic" and emb is None:
                emb = LocalSentenceTransformerEmbedder(
                    model_name=config.semantic_model,
                    revision=config.semantic_model_revision,
                    cpu_threads=config.cpu_threads,
                )
            if chunker is None:
                chunker = build_chunker(config, tok, embedder=emb, embedding_cache=emb_cache)

            if isinstance(chunker, SemanticChunker):
                chunks = chunker.chunk_paper(paper, cancel_event=cancel_event)
                if chunker.last_embedding_cache_hit:
                    embedding_cache_hits += 1
            else:
                chunks = chunker.chunk_paper(paper)

            chunk_cache.save(paper, config, chunks)

        report = validate_paper_chunks(paper, chunks, config)
        validations.append(report)
        all_chunks.extend(chunks)

    elapsed = round(time.perf_counter() - t_start, 3)
    rss_end = get_process_rss_mb()
    stats = summarize_chunks(all_chunks, validations)
    cfg_hash = compute_config_hash(config)

    summary: dict[str, object] = {
        "strategy": config.strategy,
        "config_hash": cfg_hash,
        "config": config.model_dump(mode="json"),
        "paper_ids": [p.paper_id for p in papers],
        "cache": {
            "enabled": use_cache,
            "chunk_cache_hits": cache_hits,
            "chunk_cache_misses": cache_misses,
            "embedding_cache_hits": embedding_cache_hits,
        },
        "runtime": {
            "elapsed_seconds": elapsed,
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
            "tokenizer_loaded": tok is not None,
            "semantic_model_loaded": emb is not None,
            "semantic_embedding_dim": emb.embedding_dim if emb is not None else None,
            "semantic_max_seq_length": emb.max_seq_length if emb is not None else None,
        },
        "stats": stats,
        "validation_errors": [
            {"paper_id": v.paper_id, "errors": v.errors} for v in validations if not v.valid
        ],
        "validation_warnings_sample": [
            {"paper_id": v.paper_id, "warnings": v.warnings[:3]} for v in validations if v.warnings
        ][:5],
        "created_at": datetime.now(UTC).isoformat(),
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = output_dir / f"{config.strategy}_{cfg_hash[:8]}_chunks.jsonl"
        with chunks_path.open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in all_chunks:
                handle.write(canonical_json(chunk.model_dump(mode="json")) + "\n")
        summary["output_chunks_file"] = str(chunks_path)
        summary["output_chunks_sha256"] = sha256_file(chunks_path)
        summary_path = output_dir / f"{config.strategy}_{cfg_hash[:8]}_summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["output_summary_file"] = str(summary_path)

    return summary
