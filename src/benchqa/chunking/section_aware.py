"""Section-aware chunker preserving original QASPER paper section boundaries.

Short-section policy:
    By default (`merge_short_sections=False`), sections shorter than `min_tokens` remain their
    own section-coherent chunk rather than merging unrelated section headings (e.g., Abstract
    with Introduction or Limitations with References).

Oversized section/paragraph policy:
    - Paragraphs are packed greedily within the same section up to `target_tokens` (and never
      exceeding `max_tokens` when adding an extra paragraph).
    - Single paragraphs exceeding `max_tokens` are split via exact tokenizer-offset windows
      using `target_tokens` and `overlap_tokens`, preserving the parent section path and ID.
"""

from __future__ import annotations

from benchqa.chunking.base import (
    BaseChunker,
    assemble_chunk_record,
    compute_paper_content_hash,
    split_paragraph_by_token_window,
)
from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.schemas import PaperRecord, ParagraphRecord


class SectionAwareChunker(BaseChunker):
    """Groups paragraphs strictly inside their original QASPER section boundaries."""

    def __init__(self, config: ChunkingConfig, tokenizer: TokenCounter) -> None:
        if config.strategy != "section_aware":
            raise ValueError(
                f"SectionAwareChunker requires strategy='section_aware', got {config.strategy}"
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

        # Group paragraphs preserving original section order and non-standard section names
        section_groups: list[list[ParagraphRecord]] = []
        current_key: tuple[int, str, bool] | None = None
        current_group: list[ParagraphRecord] = []

        for para in non_empty_paras:
            key = (para.section_index, para.section_name, para.is_abstract)
            if current_key is None or key == current_key:
                current_group.append(para)
                current_key = key
            else:
                section_groups.append(current_group)
                current_group = [para]
                current_key = key
        if current_group:
            section_groups.append(current_group)

        chunks: list[ChunkRecord] = []
        chunk_order = 0

        target = self.config.target_tokens
        max_tokens = self.config.max_tokens
        overlap = self.config.overlap_tokens

        def _flush(segments: list[tuple[ParagraphRecord, int, int, str]]) -> None:
            nonlocal chunk_order
            if not segments:
                return
            chunks.append(
                assemble_chunk_record(
                    paper_id=paper.paper_id,
                    strategy=self.config.strategy,
                    config_hash=self.config_hash,
                    source_doc_hash=doc_hash,
                    chunk_order=chunk_order,
                    spans_with_text=segments,
                    tokenizer=self.tokenizer,
                    chunking_version=self.config.chunking_version,
                )
            )
            chunk_order += 1

        # Optional merge pass for short sections only when explicitly enabled
        if self.config.merge_short_sections:
            merged_groups: list[list[ParagraphRecord]] = []
            for group in section_groups:
                g_tokens = sum(self.tokenizer.count_tokens(p.text) for p in group)
                if merged_groups and g_tokens < self.config.min_tokens:
                    prev_tokens = sum(
                        self.tokenizer.count_tokens(p.text) for p in merged_groups[-1]
                    )
                    if prev_tokens + g_tokens <= target:
                        merged_groups[-1].extend(group)
                        continue
                merged_groups.append(list(group))
            section_groups = merged_groups

        for group in section_groups:
            buffer: list[tuple[ParagraphRecord, int, int, str]] = []
            buffer_text = ""

            for para in group:
                p_tokens = self.tokenizer.count_tokens(para.text)
                if p_tokens > max_tokens:
                    # Flush current section buffer before splitting oversized paragraph
                    _flush(buffer)
                    buffer = []
                    buffer_text = ""

                    windows = split_paragraph_by_token_window(
                        para=para,
                        tokenizer=self.tokenizer,
                        target_tokens=target,
                        overlap_tokens=overlap,
                    )
                    for slice_text, cs, ce, _tok in windows:
                        _flush([(para, cs, ce, slice_text)])
                    continue

                if not buffer:
                    buffer.append((para, 0, len(para.text), para.text))
                    buffer_text = para.text
                    continue

                candidate_text = buffer_text + "\n\n" + para.text
                candidate_tokens = self.tokenizer.count_tokens(candidate_text)
                if candidate_tokens <= target:
                    buffer.append((para, 0, len(para.text), para.text))
                    buffer_text = candidate_text
                else:
                    overlap_segs: list[tuple[ParagraphRecord, int, int, str]] = []
                    if self.config.section_overlap_paragraphs > 0:
                        k_ov = self.config.section_overlap_paragraphs
                        candidate_tail = buffer[-k_ov:]
                        tail_text = "\n\n".join(t for _, _, _, t in candidate_tail)
                        if self.tokenizer.count_tokens(tail_text + "\n\n" + para.text) <= target:
                            overlap_segs = list(candidate_tail)
                    _flush(buffer)
                    buffer = overlap_segs + [(para, 0, len(para.text), para.text)]
                    buffer_text = "\n\n".join(t for _, _, _, t in buffer)

            _flush(buffer)

        return chunks
