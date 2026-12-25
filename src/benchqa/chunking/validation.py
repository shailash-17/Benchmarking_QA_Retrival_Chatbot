"""Chunk provenance validation and partial-paragraph evidence coverage extension."""

from __future__ import annotations

from collections.abc import Sequence

from benchqa.chunking.base import compute_paper_content_hash
from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord, ChunkValidationReport
from benchqa.schemas import PaperRecord


def validate_paper_chunks(
    paper: PaperRecord,
    chunks: Sequence[ChunkRecord],
    config: ChunkingConfig,
) -> ChunkValidationReport:
    """Validate IDs, ordering, token limits, exact character spans, and source coverage."""
    errors: list[str] = []
    warnings: list[str] = []

    non_empty_paras = {p.paragraph_id: p for p in paper.paragraphs if p.text and p.text.strip()}
    expected_doc_hash = compute_paper_content_hash(paper)

    if not non_empty_paras:
        return ChunkValidationReport(
            paper_id=paper.paper_id,
            strategy=config.strategy,
            valid=(len(chunks) == 0),
            chunk_count=len(chunks),
            total_source_paragraphs=0,
            covered_source_paragraphs=0,
            total_source_chars=0,
            covered_source_chars=0,
            char_coverage_ratio=1.0 if len(chunks) == 0 else 0.0,
            paragraph_coverage_ratio=1.0 if len(chunks) == 0 else 0.0,
            max_chunk_tokens=0,
            min_chunk_tokens=0,
            errors=[] if len(chunks) == 0 else ["Expected 0 chunks for empty paper."],
        )

    if not chunks:
        return ChunkValidationReport(
            paper_id=paper.paper_id,
            strategy=config.strategy,
            valid=False,
            chunk_count=0,
            total_source_paragraphs=len(non_empty_paras),
            covered_source_paragraphs=0,
            total_source_chars=sum(len(p.text.strip()) for p in non_empty_paras.values()),
            covered_source_chars=0,
            char_coverage_ratio=0.0,
            paragraph_coverage_ratio=0.0,
            max_chunk_tokens=0,
            min_chunk_tokens=0,
            errors=["No chunks produced for non-empty paper."],
        )

    seen_ids: set[str] = set()
    covered_intervals: dict[str, list[tuple[int, int]]] = {pid: [] for pid in non_empty_paras}
    token_counts: list[int] = []

    for expected_order, chunk in enumerate(chunks):
        if chunk.chunk_id in seen_ids:
            errors.append(f"Duplicate chunk_id: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

        if chunk.paper_id != paper.paper_id:
            errors.append(f"Chunk {chunk.chunk_id} paper_id mismatch: {chunk.paper_id}")
        if chunk.strategy != config.strategy:
            errors.append(f"Chunk {chunk.chunk_id} strategy mismatch: {chunk.strategy}")
        if chunk.chunk_order != expected_order:
            errors.append(
                f"Chunk {chunk.chunk_id} chunk_order={chunk.chunk_order}, expected {expected_order}"
            )
        if chunk.source_doc_hash != expected_doc_hash:
            errors.append(f"Chunk {chunk.chunk_id} source_doc_hash mismatch.")
        if not chunk.text or not chunk.text.strip():
            errors.append(f"Chunk {chunk.chunk_id} has empty text.")
        if not chunk.source_spans:
            errors.append(f"Chunk {chunk.chunk_id} has empty source_spans.")

        token_counts.append(chunk.token_count)
        if chunk.token_count > config.max_tokens:
            warnings.append(
                f"Chunk {chunk.chunk_id} token_count={chunk.token_count} > "
                f"max_tokens={config.max_tokens}"
            )

        reconstructed_parts: list[str] = []
        span_pids: set[str] = set()
        for span in chunk.source_spans:
            para = non_empty_paras.get(span.paragraph_id)
            if para is None:
                errors.append(
                    f"Chunk {chunk.chunk_id} references unknown paragraph_id {span.paragraph_id}"
                )
                continue
            span_pids.add(span.paragraph_id)
            if not (0 <= span.para_char_start < span.para_char_end <= len(para.text)):
                errors.append(
                    f"Chunk {chunk.chunk_id} invalid char bounds "
                    f"[{span.para_char_start}:{span.para_char_end}] for {span.paragraph_id}"
                )
                continue
            reconstructed_parts.append(para.text[span.para_char_start : span.para_char_end])
            covered_intervals[span.paragraph_id].append((span.para_char_start, span.para_char_end))

        if set(chunk.source_paragraph_ids) != span_pids:
            errors.append(f"Chunk {chunk.chunk_id} source_paragraph_ids mismatch source_spans.")

        reconstructed = "\n\n".join(reconstructed_parts)
        if reconstructed != chunk.text:
            errors.append(
                f"Chunk {chunk.chunk_id} text does not match exact concatenation of source_spans."
            )

    # Verify non-whitespace character coverage across every source paragraph
    total_chars = 0
    covered_chars = 0
    covered_paras = 0
    for pid, para in non_empty_paras.items():
        text = para.text
        covered_mask = [False] * len(text)
        for s, e in covered_intervals[pid]:
            for idx in range(s, e):
                covered_mask[idx] = True

        para_non_ws = 0
        para_cov_non_ws = 0
        for idx, ch in enumerate(text):
            if not ch.isspace():
                para_non_ws += 1
                if covered_mask[idx]:
                    para_cov_non_ws += 1
        total_chars += para_non_ws
        covered_chars += para_cov_non_ws
        if para_non_ws > 0 and para_cov_non_ws == para_non_ws:
            covered_paras += 1

    char_ratio = (covered_chars / total_chars) if total_chars > 0 else 1.0
    para_ratio = (covered_paras / len(non_empty_paras)) if non_empty_paras else 1.0
    if char_ratio < 1.0:
        errors.append(
            f"Incomplete source non-whitespace char coverage: "
            f"{covered_chars}/{total_chars} ({char_ratio:.4f})"
        )

    return ChunkValidationReport(
        paper_id=paper.paper_id,
        strategy=config.strategy,
        valid=(len(errors) == 0),
        chunk_count=len(chunks),
        total_source_paragraphs=len(non_empty_paras),
        covered_source_paragraphs=covered_paras,
        total_source_chars=total_chars,
        covered_source_chars=covered_chars,
        char_coverage_ratio=round(char_ratio, 6),
        paragraph_coverage_ratio=round(para_ratio, 6),
        max_chunk_tokens=max(token_counts),
        min_chunk_tokens=min(token_counts),
        errors=errors,
        warnings=warnings,
    )


def compute_paragraph_evidence_coverage(
    chunks: Sequence[ChunkRecord],
    gold_paragraph_ids: Sequence[str],
    paragraph_lengths: dict[str, int],
) -> dict[str, float]:
    """Documented extension metric: union character coverage per gold paragraph.

    Unlike Phase 1 binary paragraph-ID Recall@K (preserved unchanged in `evaluation/metrics.py`),
    this computes what fraction of each gold paragraph's characters are actually covered by the
    union of retrieved chunks' `source_spans`.
    """
    gold_set = {pid for pid in gold_paragraph_ids if pid}
    intervals: dict[str, list[tuple[int, int]]] = {pid: [] for pid in gold_set}
    for chunk in chunks:
        for span in chunk.source_spans:
            if span.paragraph_id in intervals:
                intervals[span.paragraph_id].append((span.para_char_start, span.para_char_end))

    coverage: dict[str, float] = {}
    for pid in sorted(gold_set):
        length = paragraph_lengths.get(pid, 0)
        if length <= 0:
            coverage[pid] = 0.0
            continue
        merged: list[tuple[int, int]] = []
        for s, e in sorted(intervals[pid]):
            s_c = max(0, min(s, length))
            e_c = max(s_c, min(e, length))
            if not merged or s_c > merged[-1][1]:
                merged.append((s_c, e_c))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_c))
        covered = sum(e - s for s, e in merged)
        coverage[pid] = round(covered / length, 6)
    return coverage
