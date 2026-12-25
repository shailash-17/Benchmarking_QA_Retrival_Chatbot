"""Token-based fixed-size sliding-window chunker preserving exact paragraph spans."""

from __future__ import annotations

from benchqa.chunking.base import (
    BaseChunker,
    assemble_chunk_record,
    compute_paper_content_hash,
)
from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.schemas import PaperRecord, ParagraphRecord


class FixedSizeChunker(BaseChunker):
    """Splits a paper into contiguous fixed-size token windows with configurable overlap.

    Every token maps back to its exact `(paragraph_id, char_start, char_end)` offset in the
    source paragraph using the pinned tokenizer's offset mapping, so zero characters are lost
    or silently truncated and multi-paragraph chunks keep exact per-paragraph provenance.
    """

    def __init__(self, config: ChunkingConfig, tokenizer: TokenCounter) -> None:
        if config.strategy != "fixed_size":
            raise ValueError(
                f"FixedSizeChunker requires strategy='fixed_size', got {config.strategy}"
            )
        if config.overlap_tokens >= config.target_tokens:
            raise ValueError(
                f"overlap_tokens ({config.overlap_tokens}) must be < "
                f"target_tokens ({config.target_tokens})."
            )
        if config.target_tokens > config.max_tokens:
            raise ValueError(
                f"target_tokens ({config.target_tokens}) must be <= "
                f"max_tokens ({config.max_tokens})."
            )
        super().__init__(config, tokenizer)

    def chunk_paper(self, paper: PaperRecord) -> list[ChunkRecord]:
        doc_hash = compute_paper_content_hash(paper)
        non_empty_paras = [p for p in paper.paragraphs if p.text and p.text.strip()]
        if not non_empty_paras:
            return []

        # Flatten real token offsets across all non-empty paragraphs
        # Each entry: (para_list_idx, char_start, char_end)
        token_refs: list[tuple[int, int, int]] = []
        para_token_bounds: dict[int, tuple[int, int]] = {}
        for p_idx, para in enumerate(non_empty_paras):
            offsets = self.tokenizer.encode_offsets(para.text)
            if not offsets:
                continue
            start_i = len(token_refs)
            for cs, ce in offsets:
                token_refs.append((p_idx, cs, ce))
            para_token_bounds[p_idx] = (start_i, len(token_refs))

        if not token_refs:
            return []

        n_tokens = len(token_refs)
        target = self.config.target_tokens

        chunks: list[ChunkRecord] = []
        tok_start = 0
        chunk_order = 0

        while tok_start < n_tokens:
            tok_end = min(n_tokens, tok_start + target)

            def _build_segments(
                t_start: int, t_end: int
            ) -> list[tuple[ParagraphRecord, int, int, str]]:
                window_refs = token_refs[t_start:t_end]
                segs: list[tuple[ParagraphRecord, int, int, str]] = []
                i = 0
                while i < len(window_refs):
                    p_idx = window_refs[i][0]
                    para = non_empty_paras[p_idx]
                    p_tok_start, p_tok_end = para_token_bounds[p_idx]
                    seg_tok_start = t_start + i
                    j = i
                    while j < len(window_refs) and window_refs[j][0] == p_idx:
                        j += 1
                    seg_tok_end = t_start + j

                    cs = 0 if seg_tok_start == p_tok_start else window_refs[i][1]
                    ce = len(para.text) if seg_tok_end == p_tok_end else window_refs[j - 1][2]
                    segs.append((para, cs, ce, para.text[cs:ce]))
                    i = j
                return segs

            segments = _build_segments(tok_start, tok_end)
            chunk = assemble_chunk_record(
                paper_id=paper.paper_id,
                strategy=self.config.strategy,
                config_hash=self.config_hash,
                source_doc_hash=doc_hash,
                chunk_order=chunk_order,
                spans_with_text=segments,
                tokenizer=self.tokenizer,
                chunking_version=self.config.chunking_version,
            )
            # WordPiece re-tokenization across joined `\n\n` paragraph boundaries can occasionally
            # add 1-2 tokens relative to isolated paragraph counts. Shrink the window end while
            # strictly preserving forward progress and full source coverage.
            while chunk.token_count > target and (tok_end - tok_start) > 1:
                tok_end -= 1
                segments = _build_segments(tok_start, tok_end)
                chunk = assemble_chunk_record(
                    paper_id=paper.paper_id,
                    strategy=self.config.strategy,
                    config_hash=self.config_hash,
                    source_doc_hash=doc_hash,
                    chunk_order=chunk_order,
                    spans_with_text=segments,
                    tokenizer=self.tokenizer,
                    chunking_version=self.config.chunking_version,
                )

            chunks.append(chunk)
            chunk_order += 1

            if tok_end >= n_tokens:
                break
            next_start = tok_end - self.config.overlap_tokens
            tok_start = max(tok_start + 1, next_start)

        return chunks
