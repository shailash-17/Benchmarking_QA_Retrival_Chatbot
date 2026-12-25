"""Persistent per-paper chunk caching with integrity verification and auto-invalidation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from benchqa.chunking.base import compute_config_hash, compute_paper_content_hash
from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord, PaperChunkCacheEntry
from benchqa.config import canonical_json, sha256_file, sha256_text
from benchqa.schemas import PaperRecord


def compute_chunk_cache_key(paper_doc_hash: str, config: ChunkingConfig) -> str:
    """Compute a deterministic cache key incorporating all reproducibility inputs."""
    cfg_hash = compute_config_hash(config)
    payload: dict[str, object] = {
        "paper_doc_hash": paper_doc_hash,
        "strategy": config.strategy,
        "config_hash": cfg_hash,
        "tokenizer_model": config.tokenizer_model,
        "tokenizer_revision": config.tokenizer_revision,
        "chunking_version": config.chunking_version,
    }
    if config.strategy == "semantic":
        payload["semantic_model"] = config.semantic_model
        payload["semantic_model_revision"] = config.semantic_model_revision
    return sha256_text(canonical_json(payload))


class ChunkCache:
    """Disk-backed JSONL chunk cache with SHA-256 verification."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, strategy: str, cache_key: str) -> Path:
        return self.cache_root / strategy / cache_key[:2] / cache_key

    def load(
        self,
        paper: PaperRecord,
        config: ChunkingConfig,
    ) -> tuple[list[ChunkRecord] | None, str]:
        """Load validated cached chunks for `(paper, config)`. Returns `(chunks_or_None, key)`."""
        doc_hash = compute_paper_content_hash(paper)
        cache_key = compute_chunk_cache_key(doc_hash, config)
        entry_dir = self._entry_dir(config.strategy, cache_key)
        meta_path = entry_dir / "meta.json"
        chunks_path = entry_dir / "chunks.jsonl"

        if not (meta_path.is_file() and chunks_path.is_file()):
            return None, cache_key

        try:
            meta = PaperChunkCacheEntry.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None, cache_key

        expected_cfg_hash = compute_config_hash(config)
        if (
            meta.cache_key != cache_key
            or meta.source_doc_hash != doc_hash
            or meta.config_hash != expected_cfg_hash
            or meta.chunking_version != config.chunking_version
            or meta.tokenizer_model != config.tokenizer_model
            or meta.tokenizer_revision != config.tokenizer_revision
        ):
            return None, cache_key

        if config.strategy == "semantic" and (
            meta.semantic_model != config.semantic_model
            or meta.semantic_model_revision != config.semantic_model_revision
        ):
            return None, cache_key

        if sha256_file(chunks_path) != meta.chunks_sha256:
            return None, cache_key

        chunks: list[ChunkRecord] = []
        with chunks_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    chunks.append(ChunkRecord.model_validate_json(line))
        if len(chunks) != meta.chunk_count:
            return None, cache_key
        return chunks, cache_key

    def save(
        self,
        paper: PaperRecord,
        config: ChunkingConfig,
        chunks: list[ChunkRecord],
    ) -> str:
        """Persist chunks atomically with metadata and SHA-256 checksum."""
        doc_hash = compute_paper_content_hash(paper)
        cache_key = compute_chunk_cache_key(doc_hash, config)
        entry_dir = self._entry_dir(config.strategy, cache_key)
        entry_dir.mkdir(parents=True, exist_ok=True)

        chunks_path = entry_dir / "chunks.jsonl"
        tmp_chunks = entry_dir / "chunks.jsonl.tmp"
        with tmp_chunks.open("w", encoding="utf-8", newline="\n") as handle:
            for chunk in chunks:
                handle.write(canonical_json(chunk.model_dump(mode="json")) + "\n")
        tmp_chunks.replace(chunks_path)

        chunks_hash = sha256_file(chunks_path)
        meta = PaperChunkCacheEntry(
            cache_key=cache_key,
            paper_id=paper.paper_id,
            source_doc_hash=doc_hash,
            strategy=config.strategy,
            config_hash=compute_config_hash(config),
            chunking_version=config.chunking_version,
            tokenizer_model=config.tokenizer_model,
            tokenizer_revision=config.tokenizer_revision,
            semantic_model=config.semantic_model if config.strategy == "semantic" else None,
            semantic_model_revision=(
                config.semantic_model_revision if config.strategy == "semantic" else None
            ),
            chunk_count=len(chunks),
            chunks_sha256=chunks_hash,
            created_at=datetime.now(UTC).isoformat(),
        )
        meta_path = entry_dir / "meta.json"
        tmp_meta = entry_dir / "meta.json.tmp"
        tmp_meta.write_text(
            json.dumps(meta.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_meta.replace(meta_path)
        return cache_key
