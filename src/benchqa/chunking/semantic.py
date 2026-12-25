"""Embedding-based semantic chunker with CPU safety, zero truncation, and vector caching."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from benchqa.chunking.base import (
    BaseChunker,
    assemble_chunk_record,
    compute_paper_content_hash,
    split_paragraph_by_token_window,
)
from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import canonical_json, sha256_text
from benchqa.schemas import PaperRecord, ParagraphRecord

# Scientific abbreviations that should not trigger false sentence breaks
_ABBREVIATIONS = frozenset(
    {
        "fig",
        "figs",
        "eq",
        "eqs",
        "sec",
        "secs",
        "tab",
        "ref",
        "refs",
        "al",
        "vs",
        "etc",
        "mr",
        "mrs",
        "dr",
        "prof",
        "no",
        "vol",
        "pp",
        "cf",
        "approx",
        "dept",
    }
)
_SENT_BOUNDARY_RE = re.compile(r"([.!?]+)(\s+)(?=[\"'(]*[A-Z0-9])")


@dataclass(frozen=True)
class SemanticUnit:
    """Single sentence (or non-truncated sub-span) with exact source paragraph offsets."""

    paragraph: ParagraphRecord
    char_start: int
    char_end: int
    text: str
    token_count: int


class SentenceEmbedder(Protocol):
    """Protocol for CPU sentence embedders (mocked ONLY inside isolated unit tests)."""

    @property
    def model_name(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def max_seq_length(self) -> int: ...

    def embed(
        self,
        texts: list[str],
        batch_size: int = 16,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape `(len(texts), embedding_dim)`."""
        ...


class LocalSentenceTransformerEmbedder:
    """CPU-only single-model SentenceTransformer embedder with explicit thread limiting."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        cpu_threads: int = 2,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Safe to ignore if already set in the current Python process
            pass

        self._model_name = model_name
        self._revision = revision
        self._model = SentenceTransformer(
            model_name,
            revision=revision,
            device="cpu",
        )
        dim_fn = (
            getattr(self._model, "get_embedding_dimension", None)
            or self._model.get_sentence_embedding_dimension
        )
        self._embedding_dim = int(dim_fn())
        self._max_seq_length = int(self._model.max_seq_length)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_revision(self) -> str:
        return self._revision

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def max_seq_length(self) -> int:
        return self._max_seq_length

    def embed(
        self,
        texts: list[str],
        batch_size: int = 16,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._embedding_dim), dtype=np.float32)

        batches: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Semantic embedding cancelled gracefully.")
            batch = texts[start : start + batch_size]
            vecs = self._model.encode(
                batch,
                batch_size=len(batch),
                device="cpu",
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            batches.append(np.asarray(vecs, dtype=np.float32))
        return np.vstack(batches)


class UnitEmbeddingCache:
    """Disk-backed `.npz` cache preventing redundant semantic embedding inference."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def _path(self, model_name: str, revision: str, key: str) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)
        return self.cache_root / f"{slug}_{revision[:8]}" / f"{key}.npz"

    def make_key(
        self, paper_doc_hash: str, texts: list[str], model_name: str, revision: str
    ) -> str:
        payload = {
            "paper_doc_hash": paper_doc_hash,
            "model_name": model_name,
            "revision": revision,
            "texts_sha256": sha256_text(canonical_json(texts)),
        }
        return sha256_text(canonical_json(payload))

    def load(
        self, model_name: str, revision: str, key: str, expected_rows: int
    ) -> np.ndarray | None:
        path = self._path(model_name, revision, key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                arr = np.asarray(data["embeddings"], dtype=np.float32)
            if arr.shape[0] != expected_rows:
                return None
            return arr
        except Exception:
            return None

    def save(self, model_name: str, revision: str, key: str, embeddings: np.ndarray) -> Path:
        path = self._path(model_name, revision, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, embeddings=np.asarray(embeddings, dtype=np.float32))
        tmp.replace(path)
        return path


def split_paragraph_sentences_with_offsets(text: str) -> list[tuple[int, int]]:
    """Split text into sentence `(char_start, char_end)` spans preserving exact characters."""
    if not text or not text.strip():
        return []

    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENT_BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        end = match.end(1)
        # Skip common scientific abbreviations (`Fig. 1`, `et al. We`, `e.g. ...`)
        if punct == ".":
            prefix = text[start : match.start(1)]
            last_word_match = re.search(r"([A-Za-z]+)$", prefix)
            if last_word_match:
                last_word = last_word_match.group(1).lower()
                if last_word in _ABBREVIATIONS or len(last_word) == 1:
                    continue
        if text[start:end].strip():
            spans.append((start, end))
            start = match.end()

    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    elif not spans:
        spans.append((0, len(text)))
    return spans


def build_semantic_units(
    paper: PaperRecord,
    tokenizer: TokenCounter,
    embed_max_tokens: int,
) -> list[SemanticUnit]:
    """Convert paper paragraphs into non-truncated semantic units for safe embedding."""
    units: list[SemanticUnit] = []
    # Reserve 2 tokens for model special tokens ([CLS]/[SEP])
    safe_limit = max(16, embed_max_tokens - 2)
    for para in paper.paragraphs:
        if not para.text or not para.text.strip():
            continue
        sent_spans = split_paragraph_sentences_with_offsets(para.text)
        for cs, ce in sent_spans:
            sent_text = para.text[cs:ce]
            tok_count = tokenizer.count_tokens(sent_text)
            if tok_count <= safe_limit:
                units.append(
                    SemanticUnit(
                        paragraph=para,
                        char_start=cs,
                        char_end=ce,
                        text=sent_text,
                        token_count=tok_count,
                    )
                )
            else:
                # Sub-split long sentences so the embedding model NEVER silently truncates text
                sub_para = ParagraphRecord(
                    paragraph_id=para.paragraph_id,
                    paper_id=para.paper_id,
                    section_index=para.section_index,
                    section_name=para.section_name,
                    paragraph_index=para.paragraph_index,
                    text=sent_text,
                    is_abstract=para.is_abstract,
                )
                sub_windows = split_paragraph_by_token_window(
                    para=sub_para,
                    tokenizer=tokenizer,
                    target_tokens=safe_limit,
                    overlap_tokens=0,
                )
                for sub_text, scs, sce, sub_tok in sub_windows:
                    units.append(
                        SemanticUnit(
                            paragraph=para,
                            char_start=cs + scs,
                            char_end=cs + sce,
                            text=sub_text,
                            token_count=sub_tok,
                        )
                    )
    return units


def compute_adjacent_cosine_similarities(embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between every adjacent pair `(i, i+1)` of embeddings."""
    if embeddings.shape[0] < 2:
        return np.zeros((0,), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    normed = embeddings / safe_norms
    return np.sum(normed[:-1] * normed[1:], axis=1)


def _merge_unit_segments(units: list[SemanticUnit]) -> list[tuple[ParagraphRecord, int, int, str]]:
    """Collapse consecutive units from the same paragraph into contiguous exact character spans."""
    segments: list[tuple[ParagraphRecord, int, int, str]] = []
    for unit in units:
        if segments and segments[-1][0].paragraph_id == unit.paragraph.paragraph_id:
            prev_p, prev_s, prev_e, _ = segments[-1]
            # Span covers continuously from previous start to current end (preserving whitespace)
            new_e = max(prev_e, unit.char_end)
            segments[-1] = (prev_p, prev_s, new_e, prev_p.text[prev_s:new_e])
        else:
            segments.append((unit.paragraph, unit.char_start, unit.char_end, unit.text))
    return segments


class SemanticChunker(BaseChunker):
    """Embedding-based semantic chunker grouping related adjacent sentences/units."""

    def __init__(
        self,
        config: ChunkingConfig,
        tokenizer: TokenCounter,
        embedder: SentenceEmbedder,
        embedding_cache: UnitEmbeddingCache | None = None,
    ) -> None:
        if config.strategy != "semantic":
            raise ValueError(f"SemanticChunker requires strategy='semantic', got {config.strategy}")
        if config.min_tokens > config.max_tokens:
            raise ValueError("min_tokens must be <= max_tokens.")
        super().__init__(config, tokenizer)
        self.embedder = embedder
        self.embedding_cache = embedding_cache
        self.last_embedding_cache_hit = False

    def _get_embeddings(
        self,
        paper_doc_hash: str,
        texts: list[str],
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        if self.embedding_cache is not None:
            key = self.embedding_cache.make_key(
                paper_doc_hash=paper_doc_hash,
                texts=texts,
                model_name=self.embedder.model_name,
                revision=self.embedder.model_revision,
            )
            cached = self.embedding_cache.load(
                model_name=self.embedder.model_name,
                revision=self.embedder.model_revision,
                key=key,
                expected_rows=len(texts),
            )
            if cached is not None:
                self.last_embedding_cache_hit = True
                return cached

        self.last_embedding_cache_hit = False
        embeddings = self.embedder.embed(
            texts=texts,
            batch_size=self.config.batch_size,
            cancel_event=cancel_event,
        )
        if self.embedding_cache is not None:
            self.embedding_cache.save(
                model_name=self.embedder.model_name,
                revision=self.embedder.model_revision,
                key=key,
                embeddings=embeddings,
            )
        return embeddings

    def chunk_paper(
        self,
        paper: PaperRecord,
        cancel_event: threading.Event | None = None,
    ) -> list[ChunkRecord]:
        doc_hash = compute_paper_content_hash(paper)
        embed_limit = min(self.embedder.max_seq_length, self.tokenizer.max_length)
        units = build_semantic_units(paper, self.tokenizer, embed_max_tokens=embed_limit)
        if not units:
            return []

        unit_texts = [u.text for u in units]
        embeddings = self._get_embeddings(doc_hash, unit_texts, cancel_event=cancel_event)
        sims = compute_adjacent_cosine_similarities(embeddings)

        # Compute effective similarity boundary threshold
        if len(sims) == 0:
            threshold = -2.0
        elif self.config.semantic_threshold_mode == "fixed":
            threshold = self.config.semantic_similarity_threshold
        else:
            threshold = float(np.percentile(sims, self.config.semantic_similarity_percentile))

        raw_groups: list[list[SemanticUnit]] = []
        current_units: list[SemanticUnit] = []
        current_tokens = 0
        max_tokens = self.config.max_tokens
        min_tokens = self.config.min_tokens

        def _flush() -> None:
            nonlocal current_units, current_tokens
            if not current_units:
                return
            raw_groups.append(current_units)
            current_units = []
            current_tokens = 0

        for idx, unit in enumerate(units):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Semantic chunking cancelled gracefully.")

            # If a single unit exceeds max_tokens, flush current and split cleanly
            if unit.token_count > max_tokens:
                _flush()
                sub_para = ParagraphRecord(
                    paragraph_id=unit.paragraph.paragraph_id,
                    paper_id=unit.paragraph.paper_id,
                    section_index=unit.paragraph.section_index,
                    section_name=unit.paragraph.section_name,
                    paragraph_index=unit.paragraph.paragraph_index,
                    text=unit.text,
                    is_abstract=unit.paragraph.is_abstract,
                )
                for sub_text, scs, sce, sub_tok in split_paragraph_by_token_window(
                    para=sub_para,
                    tokenizer=self.tokenizer,
                    target_tokens=min(self.config.target_tokens, max_tokens),
                    overlap_tokens=0,
                ):
                    raw_groups.append(
                        [
                            SemanticUnit(
                                paragraph=unit.paragraph,
                                char_start=unit.char_start + scs,
                                char_end=unit.char_start + sce,
                                text=sub_text,
                                token_count=sub_tok,
                            )
                        ]
                    )
                continue

            if not current_units:
                current_units.append(unit)
                current_tokens = unit.token_count
                continue

            sim = float(sims[idx - 1])
            would_exceed_max = (current_tokens + unit.token_count) > max_tokens
            is_semantic_break = sim < threshold and current_tokens >= min_tokens

            if would_exceed_max or is_semantic_break:
                _flush()
            current_units.append(unit)
            current_tokens += unit.token_count

        _flush()

        # Merge undersized trailing/interior fragments (< min_tokens) into adjacent groups
        # whenever doing so stays strictly within max_tokens.
        def _group_tokens(group: list[SemanticUnit]) -> int:
            segs = _merge_unit_segments(group)
            joined = "\n\n".join(seg_text for _, _, _, seg_text in segs)
            return self.tokenizer.count_tokens(joined)

        merged_groups: list[list[SemanticUnit]] = [list(g) for g in raw_groups]
        changed = True
        while changed and len(merged_groups) > 1:
            changed = False
            i = 0
            while i < len(merged_groups) and len(merged_groups) > 1:
                g_tok = _group_tokens(merged_groups[i])
                if g_tok >= min_tokens:
                    i += 1
                    continue
                can_prev = (
                    i > 0 and _group_tokens(merged_groups[i - 1] + merged_groups[i]) <= max_tokens
                )
                can_next = (
                    i + 1 < len(merged_groups)
                    and _group_tokens(merged_groups[i] + merged_groups[i + 1]) <= max_tokens
                )
                if can_prev and can_next:
                    prev_tok = _group_tokens(merged_groups[i - 1])
                    next_tok = _group_tokens(merged_groups[i + 1])
                    if prev_tok <= next_tok:
                        merged_groups[i - 1] = merged_groups[i - 1] + merged_groups[i]
                        merged_groups.pop(i)
                    else:
                        merged_groups[i + 1] = merged_groups[i] + merged_groups[i + 1]
                        merged_groups.pop(i)
                    changed = True
                    break
                if can_prev:
                    merged_groups[i - 1] = merged_groups[i - 1] + merged_groups[i]
                    merged_groups.pop(i)
                    changed = True
                    break
                if can_next:
                    merged_groups[i + 1] = merged_groups[i] + merged_groups[i + 1]
                    merged_groups.pop(i)
                    changed = True
                    break
                i += 1

        chunks: list[ChunkRecord] = []
        for chunk_order, group in enumerate(merged_groups):
            segments = _merge_unit_segments(group)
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
        return chunks
