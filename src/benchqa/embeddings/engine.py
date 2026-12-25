"""CPU-only single-model embedding engine with token-safe windowing and persistent caching."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from tqdm import tqdm

from benchqa.chunking.tokenizers import HuggingFaceTokenCounter, TokenCounter
from benchqa.config import canonical_json, sha256_text
from benchqa.embeddings.schemas import (
    EmbeddingBatchResult,
    EmbeddingConfig,
    WindowEmbeddingStats,
)
from benchqa.embeddings.windowing import (
    l2_normalize,
    pool_window_embeddings,
    split_text_into_token_safe_windows,
)


def compute_embedding_config_hash(config: EmbeddingConfig) -> str:
    """Deterministic SHA-256 hash of effective embedding + windowing configuration."""
    payload = {
        "embedding_version": config.embedding_version,
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "query_prefix": config.query_prefix,
        "document_prefix": config.document_prefix,
        "window_overlap_tokens": config.window_overlap_tokens,
        "pooling_method": config.pooling_method,
        "normalize_l2": config.normalize_l2,
        "device": config.device,
    }
    return sha256_text(canonical_json(payload))


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


class TextEncoderBackend(Protocol):
    """Protocol for single-model CPU text encoders (mocked ONLY inside isolated tests)."""

    @property
    def model_name(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def max_seq_length(self) -> int: ...

    def encode_windows(
        self,
        texts: list[str],
        batch_size: int = 16,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        """Encode already token-safe windows into float32 vectors."""
        ...


class SentenceTransformerBackend:
    """Lazy single-model CPU SentenceTransformer backend (one model loaded at a time)."""

    def __init__(self, model_name: str, revision: str, cpu_threads: int = 2) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(cpu_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        self._model_name = model_name
        self._revision = revision
        self._model = SentenceTransformer(model_name, revision=revision, device="cpu")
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

    def encode_windows(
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
                raise InterruptedError("Embedding inference cancelled gracefully.")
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


class EmbeddingCache:
    """Disk-backed `.npz` + SHA-256 `meta.json` cache for query & document embeddings."""

    def __init__(self, cache_root: Path) -> None:
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, model_name: str, revision: str, role: str, key: str) -> Path:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)
        return self.cache_root / f"{slug}_{revision[:8]}" / role / key[:2] / key

    def make_key(
        self,
        config: EmbeddingConfig,
        role: Literal["document", "query"],
        item_ids: Sequence[str],
        texts: Sequence[str],
        extra_fingerprint: str = "",
    ) -> str:
        payload = {
            "config_hash": compute_embedding_config_hash(config),
            "role": role,
            "extra_fingerprint": extra_fingerprint,
            "items_sha256": sha256_text(
                canonical_json(list(zip(item_ids, texts, strict=True)))
            ),
        }
        return sha256_text(canonical_json(payload))

    def load(
        self,
        config: EmbeddingConfig,
        role: Literal["document", "query"],
        key: str,
        expected_rows: int,
    ) -> tuple[np.ndarray, EmbeddingBatchResult, list[WindowEmbeddingStats]] | None:
        entry_dir = self._entry_dir(config.model_name, config.model_revision, role, key)
        vec_path = entry_dir / "vectors.npz"
        meta_path = entry_dir / "meta.json"
        if not (vec_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = EmbeddingBatchResult.model_validate_json(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

        if (
            meta.cache_key != key
            or meta.config_hash != compute_embedding_config_hash(config)
            or meta.model_name != config.model_name
            or meta.model_revision != config.model_revision
            or meta.tokenizer_revision != config.tokenizer_revision
            or meta.item_count != expected_rows
        ):
            return None

        try:
            with np.load(vec_path, allow_pickle=False) as data:
                vecs = np.asarray(data["embeddings"], dtype=np.float32)
        except Exception:
            return None

        if vecs.shape != (expected_rows, meta.embedding_dim):
            return None
        if _sha256_array(vecs) != meta.vectors_sha256:
            return None

        win_stats: list[WindowEmbeddingStats] = []
        win_path = entry_dir / "window_stats.jsonl"
        if win_path.is_file():
            with win_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        win_stats.append(WindowEmbeddingStats.model_validate_json(line))
        meta = meta.model_copy(update={"cache_hit": True})
        return vecs, meta, win_stats

    def save(
        self,
        config: EmbeddingConfig,
        role: Literal["document", "query"],
        key: str,
        vectors: np.ndarray,
        window_stats: list[WindowEmbeddingStats],
        embedding_dim: int,
        max_seq_length: int,
    ) -> EmbeddingBatchResult:
        entry_dir = self._entry_dir(config.model_name, config.model_revision, role, key)
        entry_dir.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(vectors, dtype=np.float32)

        vec_path = entry_dir / "vectors.npz"
        tmp_vec = entry_dir / "vectors.tmp.npz"
        np.savez_compressed(tmp_vec, embeddings=arr)
        tmp_vec.replace(vec_path)

        win_path = entry_dir / "window_stats.jsonl"
        tmp_win = entry_dir / "window_stats.tmp.jsonl"
        with tmp_win.open("w", encoding="utf-8", newline="\n") as handle:
            for ws in window_stats:
                handle.write(canonical_json(ws.model_dump(mode="json")) + "\n")
        tmp_win.replace(win_path)

        meta = EmbeddingBatchResult(
            cache_key=key,
            config_hash=compute_embedding_config_hash(config),
            model_name=config.model_name,
            model_revision=config.model_revision,
            tokenizer_revision=config.tokenizer_revision,
            embedding_dim=embedding_dim,
            max_seq_length=max_seq_length,
            pooling_method=config.pooling_method,
            role=role,
            item_count=arr.shape[0],
            windowed_item_count=sum(1 for ws in window_stats if ws.used_windowing),
            total_windows_encoded=sum(ws.window_count for ws in window_stats),
            all_tokens_covered=all(ws.all_tokens_covered for ws in window_stats),
            cache_hit=False,
            vectors_sha256=_sha256_array(arr),
            created_at=datetime.now(UTC).isoformat(),
        )
        meta_path = entry_dir / "meta.json"
        tmp_meta = entry_dir / "meta.tmp.json"
        tmp_meta.write_text(
            json.dumps(meta.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_meta.replace(meta_path)
        return meta


class EmbeddingEngine:
    """Reusable CPU-only embedding engine enforcing token-safe windowing & caching."""

    def __init__(
        self,
        config: EmbeddingConfig,
        cache_dir: Path | None = None,
        tokenizer: TokenCounter | None = None,
        backend: TextEncoderBackend | None = None,
    ) -> None:
        self.config = config
        self.config_hash = compute_embedding_config_hash(config)
        self.cache = EmbeddingCache(cache_dir) if cache_dir is not None else None
        self._tokenizer = tokenizer
        self._backend = backend

    @property
    def model_loaded(self) -> bool:
        return self._backend is not None

    def _ensure_tokenizer(self) -> TokenCounter:
        if self._tokenizer is None:
            self._tokenizer = HuggingFaceTokenCounter(
                model_name=self.config.model_name,
                revision=self.config.tokenizer_revision,
            )
        return self._tokenizer

    def _ensure_backend(self) -> TextEncoderBackend:
        if self._backend is None:
            self._backend = SentenceTransformerBackend(
                model_name=self.config.model_name,
                revision=self.config.model_revision,
                cpu_threads=self.config.cpu_threads,
            )
        return self._backend

    def embed_documents(
        self,
        doc_ids: Sequence[str],
        texts: Sequence[str],
        extra_fingerprint: str = "",
        use_cache: bool = True,
        show_progress: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, EmbeddingBatchResult, list[WindowEmbeddingStats]]:
        """Embed document texts with `document_prefix` and token-safe windowing."""
        return self._embed_batch(
            role="document",
            prefix=self.config.document_prefix,
            item_ids=doc_ids,
            texts=texts,
            extra_fingerprint=extra_fingerprint,
            use_cache=use_cache,
            show_progress=show_progress,
            cancel_event=cancel_event,
        )

    def embed_queries(
        self,
        query_ids: Sequence[str],
        texts: Sequence[str],
        extra_fingerprint: str = "",
        use_cache: bool = True,
        show_progress: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> tuple[np.ndarray, EmbeddingBatchResult, list[WindowEmbeddingStats]]:
        """Embed query texts with `query_prefix` and token-safe windowing."""
        return self._embed_batch(
            role="query",
            prefix=self.config.query_prefix,
            item_ids=query_ids,
            texts=texts,
            extra_fingerprint=extra_fingerprint,
            use_cache=use_cache,
            show_progress=show_progress,
            cancel_event=cancel_event,
        )

    def _embed_batch(
        self,
        role: Literal["document", "query"],
        prefix: str,
        item_ids: Sequence[str],
        texts: Sequence[str],
        extra_fingerprint: str,
        use_cache: bool,
        show_progress: bool,
        cancel_event: threading.Event | None,
    ) -> tuple[np.ndarray, EmbeddingBatchResult, list[WindowEmbeddingStats]]:
        if len(item_ids) != len(texts):
            raise ValueError(
                f"item_ids length ({len(item_ids)}) != texts length ({len(texts)})."
            )
        if not item_ids:
            empty_meta = EmbeddingBatchResult(
                cache_key="empty",
                config_hash=self.config_hash,
                model_name=self.config.model_name,
                model_revision=self.config.model_revision,
                tokenizer_revision=self.config.tokenizer_revision,
                embedding_dim=self._backend.embedding_dim if self._backend else 0,
                max_seq_length=self._backend.max_seq_length if self._backend else 0,
                pooling_method=self.config.pooling_method,
                role=role,
                item_count=0,
                windowed_item_count=0,
                total_windows_encoded=0,
                all_tokens_covered=True,
                cache_hit=False,
                vectors_sha256=_sha256_array(np.zeros((0,), dtype=np.float32)),
                created_at=datetime.now(UTC).isoformat(),
            )
            return np.zeros((0, empty_meta.embedding_dim), dtype=np.float32), empty_meta, []

        cache_key = ""
        if self.cache is not None:
            cache_key = self.cache.make_key(
                config=self.config,
                role=role,
                item_ids=item_ids,
                texts=texts,
                extra_fingerprint=extra_fingerprint,
            )
            if use_cache:
                cached = self.cache.load(self.config, role, cache_key, expected_rows=len(texts))
                if cached is not None:
                    return cached

        tok = self._ensure_tokenizer()
        backend = self._ensure_backend()
        max_seq_len = min(backend.max_seq_length, tok.max_length)

        all_window_texts: list[str] = []
        item_slices: list[tuple[int, int, list[int]]] = []
        window_stats: list[WindowEmbeddingStats] = []

        for item_id, text in zip(item_ids, texts, strict=True):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Embedding windowing cancelled gracefully.")
            wins, stats = split_text_into_token_safe_windows(
                text=text,
                tokenizer=tok,
                max_seq_length=max_seq_len,
                overlap_tokens=self.config.window_overlap_tokens,
                prefix=prefix,
                item_id=item_id,
            )
            if not stats.all_tokens_covered:
                raise RuntimeError(f"Token coverage check failed for item {item_id}.")
            start_idx = len(all_window_texts)
            all_window_texts.extend(w.text for w in wins)
            end_idx = len(all_window_texts)
            item_slices.append((start_idx, end_idx, [w.token_count for w in wins]))
            window_stats.append(stats)

        # Encode all windows in bounded CPU batches with progress & graceful cancellation
        win_batches: list[np.ndarray] = []
        batch_size = self.config.batch_size
        indices = range(0, len(all_window_texts), batch_size)
        iterator = tqdm(
            indices,
            desc=f"Embedding {role}s ({len(all_window_texts)} windows)",
            disable=not show_progress,
        )
        for b_start in iterator:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Embedding inference cancelled gracefully.")
            batch = all_window_texts[b_start : b_start + batch_size]
            vecs = backend.encode_windows(
                batch, batch_size=len(batch), cancel_event=cancel_event
            )
            win_batches.append(np.asarray(vecs, dtype=np.float32))

        window_matrix = (
            np.vstack(win_batches)
            if win_batches
            else np.zeros((0, backend.embedding_dim), dtype=np.float32)
        )

        # Pool window embeddings per original item without silent truncation
        output_rows: list[np.ndarray] = []
        for start_idx, end_idx, tok_counts in item_slices:
            if start_idx == end_idx:
                output_rows.append(np.zeros((backend.embedding_dim,), dtype=np.float32))
            else:
                pooled = pool_window_embeddings(
                    window_matrix[start_idx:end_idx],
                    tok_counts,
                    normalize=self.config.normalize_l2,
                )
                output_rows.append(pooled)

        output_matrix = np.vstack(output_rows).astype(np.float32)
        if self.config.normalize_l2:
            output_matrix = l2_normalize(output_matrix)

        if self.cache is not None:
            meta = self.cache.save(
                config=self.config,
                role=role,
                key=cache_key,
                vectors=output_matrix,
                window_stats=window_stats,
                embedding_dim=backend.embedding_dim,
                max_seq_length=max_seq_len,
            )
        else:
            meta = EmbeddingBatchResult(
                cache_key=cache_key or "uncached",
                config_hash=self.config_hash,
                model_name=self.config.model_name,
                model_revision=self.config.model_revision,
                tokenizer_revision=self.config.tokenizer_revision,
                embedding_dim=backend.embedding_dim,
                max_seq_length=max_seq_len,
                pooling_method=self.config.pooling_method,
                role=role,
                item_count=output_matrix.shape[0],
                windowed_item_count=sum(1 for ws in window_stats if ws.used_windowing),
                total_windows_encoded=len(all_window_texts),
                all_tokens_covered=all(ws.all_tokens_covered for ws in window_stats),
                cache_hit=False,
                vectors_sha256=_sha256_array(output_matrix),
                created_at=datetime.now(UTC).isoformat(),
            )
        return output_matrix, meta, window_stats
