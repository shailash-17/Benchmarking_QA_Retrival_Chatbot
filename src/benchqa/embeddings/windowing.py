"""Token-safe windowing to prevent silent truncation in dense embedding models.

Limitations of token-weighted mean pooling over sliding windows:
- Cross-window attention interactions are lost between tokens in separate windows.
- Boundary tokens in overlapping spans contribute proportionally to their window token weight
  (no down-weighting of overlap tokens), which slightly emphasizes interior overlap regions.
- All source tokens are guaranteed to appear in at least one window — zero silent truncation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchqa.chunking.tokenizers import TokenCounter
from benchqa.embeddings.schemas import WindowEmbeddingStats


@dataclass(frozen=True)
class TokenSafeWindow:
    """Single non-truncated text slice ready for model encoding."""

    text: str
    token_start: int
    token_end: int
    token_count: int


def split_text_into_token_safe_windows(
    text: str,
    tokenizer: TokenCounter,
    max_seq_length: int,
    overlap_tokens: int = 32,
    prefix: str = "",
    special_tokens_reserve: int = 2,
    item_id: str = "",
) -> tuple[list[TokenSafeWindow], WindowEmbeddingStats]:
    """Split `text` into exact character windows guaranteed to fit `max_seq_length`.

    Every content token in `text` is guaranteed to be covered by at least one window.
    """
    prefix_tokens = tokenizer.count_tokens(prefix) if prefix else 0
    max_content = max_seq_length - special_tokens_reserve - prefix_tokens
    if max_content < 16:
        raise ValueError(
            f"Effective max content tokens ({max_content}) is too small for "
            f"max_seq_length={max_seq_length}, prefix_tokens={prefix_tokens}."
        )
    if overlap_tokens >= max_content:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be < max_content_tokens ({max_content})."
        )

    if not text or not text.strip():
        stats = WindowEmbeddingStats(
            item_id=item_id,
            total_tokens=0,
            prefix_tokens=prefix_tokens,
            max_content_tokens=max_content,
            window_count=0,
            covered_tokens=0,
            all_tokens_covered=True,
            used_windowing=False,
        )
        return [], stats

    offsets = tokenizer.encode_offsets(text)
    if not offsets:
        win = TokenSafeWindow(text=prefix + text, token_start=0, token_end=0, token_count=0)
        stats = WindowEmbeddingStats(
            item_id=item_id,
            total_tokens=0,
            prefix_tokens=prefix_tokens,
            max_content_tokens=max_content,
            window_count=1,
            covered_tokens=0,
            all_tokens_covered=True,
            used_windowing=False,
        )
        return [win], stats

    total_tokens = len(offsets)
    if total_tokens <= max_content:
        win = TokenSafeWindow(
            text=prefix + text,
            token_start=0,
            token_end=total_tokens,
            token_count=total_tokens,
        )
        stats = WindowEmbeddingStats(
            item_id=item_id,
            total_tokens=total_tokens,
            prefix_tokens=prefix_tokens,
            max_content_tokens=max_content,
            window_count=1,
            covered_tokens=total_tokens,
            all_tokens_covered=True,
            used_windowing=False,
        )
        return [win], stats

    # Sliding token-offset windows with strict coverage of every token
    windows: list[TokenSafeWindow] = []
    covered = np.zeros(total_tokens, dtype=bool)
    tok_start = 0

    while tok_start < total_tokens:
        tok_end = min(total_tokens, tok_start + max_content)
        char_start = 0 if tok_start == 0 else offsets[tok_start][0]
        char_end = len(text) if tok_end == total_tokens else offsets[tok_end - 1][1]
        slice_text = text[char_start:char_end]
        # Defensive guard: verify combined token count (prefix + slice) fits max_seq_length
        while (
            tokenizer.count_tokens(slice_text) > max_content
            and (tok_end - tok_start) > 1
        ):
            tok_end -= 1
            char_end = offsets[tok_end - 1][1]
            slice_text = text[char_start:char_end]

        covered[tok_start:tok_end] = True
        windows.append(
            TokenSafeWindow(
                text=prefix + slice_text,
                token_start=tok_start,
                token_end=tok_end,
                token_count=tok_end - tok_start,
            )
        )
        if tok_end >= total_tokens:
            break
        tok_start = max(tok_start + 1, tok_end - overlap_tokens)

    covered_count = int(covered.sum())
    stats = WindowEmbeddingStats(
        item_id=item_id,
        total_tokens=total_tokens,
        prefix_tokens=prefix_tokens,
        max_content_tokens=max_content,
        window_count=len(windows),
        covered_tokens=covered_count,
        all_tokens_covered=(covered_count == total_tokens),
        used_windowing=len(windows) > 1,
    )
    return windows, stats


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 vectors row-wise (safe on zero vectors)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe).astype(np.float32)


def pool_window_embeddings(
    window_vectors: np.ndarray,
    token_counts: list[int],
    normalize: bool = True,
) -> np.ndarray:
    """Combine multiple window embeddings via token-weighted mean pooling."""
    if window_vectors.shape[0] == 0:
        raise ValueError("Cannot pool zero window embeddings.")
    if window_vectors.shape[0] == 1:
        vec = np.asarray(window_vectors[0], dtype=np.float32)
        return l2_normalize(vec) if normalize else vec

    weights = np.asarray([max(1, c) for c in token_counts], dtype=np.float32)
    weights /= weights.sum()
    pooled = np.sum(window_vectors.astype(np.float32) * weights[:, None], axis=0)
    return l2_normalize(pooled) if normalize else pooled.astype(np.float32)
