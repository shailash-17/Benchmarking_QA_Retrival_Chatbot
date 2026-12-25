"""Base chunker contract and deterministic hashing/ID helpers.

Anti-leakage rule:
All chunkers accept strictly `PaperRecord` (document text + section/paragraph structure).
Questions, reference answers, and gold evidence are never passed into chunking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from benchqa.chunking.schemas import (
    CHUNKING_VERSION,
    ChunkingConfig,
    ChunkRecord,
    SourceSpan,
)
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import canonical_json, sha256_text
from benchqa.schemas import PaperRecord, ParagraphRecord


def compute_paper_content_hash(paper: PaperRecord) -> str:
    """Deterministic hash of a paper's canonical paragraphs and section structure."""
    payload = [
        {
            "paragraph_id": p.paragraph_id,
            "section_index": p.section_index,
            "section_name": p.section_name,
            "paragraph_index": p.paragraph_index,
            "is_abstract": p.is_abstract,
            "text": p.text,
        }
        for p in paper.paragraphs
    ]
    return sha256_text(canonical_json(payload))


def compute_config_hash(config: ChunkingConfig) -> str:
    """Deterministic SHA-256 hash of effective strategy-relevant chunking configuration."""
    payload: dict[str, object] = {
        "strategy": config.strategy,
        "chunking_version": config.chunking_version,
        "target_tokens": config.target_tokens,
        "overlap_tokens": config.overlap_tokens,
        "max_tokens": config.max_tokens,
        "min_tokens": config.min_tokens,
        "tokenizer_model": config.tokenizer_model,
        "tokenizer_revision": config.tokenizer_revision,
    }
    if config.strategy == "section_aware":
        payload["merge_short_sections"] = config.merge_short_sections
        payload["section_overlap_paragraphs"] = config.section_overlap_paragraphs
    elif config.strategy == "semantic":
        payload["semantic_model"] = config.semantic_model
        payload["semantic_model_revision"] = config.semantic_model_revision
        payload["semantic_threshold_mode"] = config.semantic_threshold_mode
        if config.semantic_threshold_mode == "fixed":
            payload["semantic_similarity_threshold"] = config.semantic_similarity_threshold
        else:
            payload["semantic_similarity_percentile"] = config.semantic_similarity_percentile
    return sha256_text(canonical_json(payload))


def build_chunk_id(paper_id: str, strategy: str, config_hash: str, chunk_order: int) -> str:
    """Build a stable, reproducible chunk identifier."""
    return f"{paper_id}::{strategy}::{config_hash[:8]}::{chunk_order:04d}"


def build_section_path(section_name: str, is_abstract: bool = False) -> str:
    """Normalize QASPER section hierarchy separators (`:::`) into clean readable paths."""
    if is_abstract:
        return "Abstract"
    parts = [part.strip() for part in section_name.split(":::") if part.strip()]
    return " > ".join(parts) if parts else section_name.strip() or "Untitled"


def make_source_span(
    para: ParagraphRecord,
    char_start: int,
    char_end: int,
) -> SourceSpan:
    """Construct a validated `SourceSpan` with exact paragraph coverage fraction."""
    para_len = len(para.text)
    s = max(0, min(char_start, para_len))
    e = max(s, min(char_end, para_len))
    covered = e - s
    fraction = (covered / para_len) if para_len > 0 else 0.0
    return SourceSpan(
        paragraph_id=para.paragraph_id,
        section_index=para.section_index,
        section_name=para.section_name,
        section_path=build_section_path(para.section_name, para.is_abstract),
        para_char_start=s,
        para_char_end=e,
        paragraph_char_length=para_len,
        coverage_fraction=round(fraction, 6),
    )


def split_paragraph_by_token_window(
    para: ParagraphRecord,
    tokenizer: TokenCounter,
    target_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, int, int]]:
    """Split a paragraph into exact character-span windows using real tokenizer offsets.

    Returns list of `(slice_text, char_start, char_end, token_count)`.
    Guarantees forward progress and zero dropped characters across non-empty text.
    """
    text = para.text
    if not text or not text.strip():
        return []
    if overlap_tokens >= target_tokens:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be < target_tokens ({target_tokens})."
        )

    offsets = tokenizer.encode_offsets(text)
    if not offsets:
        # Rare whitespace/symbol-only paragraph fallback
        return [(text, 0, len(text), 0)]

    n_tokens = len(offsets)
    if n_tokens <= target_tokens:
        return [(text, 0, len(text), n_tokens)]

    windows: list[tuple[str, int, int, int]] = []
    step = max(1, target_tokens - overlap_tokens)
    start_tok = 0
    while start_tok < n_tokens:
        end_tok = min(n_tokens, start_tok + target_tokens)
        # Preserve leading text before first token and trailing text after last token
        char_start = 0 if start_tok == 0 else offsets[start_tok][0]
        char_end = len(text) if end_tok == n_tokens else offsets[end_tok - 1][1]
        slice_text = text[char_start:char_end]
        windows.append((slice_text, char_start, char_end, end_tok - start_tok))
        if end_tok >= n_tokens:
            break
        start_tok += step

    return windows


def assemble_chunk_record(
    paper_id: str,
    strategy: str,
    config_hash: str,
    source_doc_hash: str,
    chunk_order: int,
    spans_with_text: list[tuple[ParagraphRecord, int, int, str]],
    tokenizer: TokenCounter,
    chunking_version: str = CHUNKING_VERSION,
) -> ChunkRecord:
    """Assemble a canonical `ChunkRecord` from `(paragraph, start, end, text)` segments."""
    spans = [make_source_span(p, s, e) for p, s, e, _ in spans_with_text]
    unique_pids: list[str] = []
    unique_sections: list[str] = []
    unique_paths: list[str] = []
    for sp in spans:
        if sp.paragraph_id not in unique_pids:
            unique_pids.append(sp.paragraph_id)
        if sp.section_name not in unique_sections:
            unique_sections.append(sp.section_name)
        if sp.section_path not in unique_paths:
            unique_paths.append(sp.section_path)

    joined_text = "\n\n".join(seg_text for _, _, _, seg_text in spans_with_text)
    section_name = unique_sections[0] if len(unique_sections) == 1 else " ; ".join(unique_sections)
    section_path = unique_paths[0] if len(unique_paths) == 1 else " ; ".join(unique_paths)

    return ChunkRecord(
        chunk_id=build_chunk_id(paper_id, strategy, config_hash, chunk_order),
        paper_id=paper_id,
        strategy=strategy,  # type: ignore[arg-type]
        chunking_version=chunking_version,
        config_hash=config_hash,
        chunk_order=chunk_order,
        section_name=section_name,
        section_path=section_path,
        source_paragraph_ids=unique_pids,
        source_spans=spans,
        text=joined_text,
        token_count=tokenizer.count_tokens(joined_text),
        source_doc_hash=source_doc_hash,
    )


class BaseChunker(ABC):
    """Abstract base class for all BenchQA chunking strategies."""

    def __init__(self, config: ChunkingConfig, tokenizer: TokenCounter) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.config_hash = compute_config_hash(config)

    @abstractmethod
    def chunk_paper(self, paper: PaperRecord) -> list[ChunkRecord]:
        """Split a single paper into deterministic chunks with full provenance."""
        ...
