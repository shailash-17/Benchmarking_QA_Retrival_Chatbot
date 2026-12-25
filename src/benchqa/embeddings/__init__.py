"""CPU-only embedding engine with token-safe windowing and persistent caching."""

from benchqa.embeddings.engine import (
    EmbeddingCache,
    EmbeddingEngine,
    SentenceTransformerBackend,
    compute_embedding_config_hash,
)
from benchqa.embeddings.schemas import (
    EMBEDDING_VERSION,
    EmbeddingBatchResult,
    EmbeddingConfig,
    WindowEmbeddingStats,
)
from benchqa.embeddings.windowing import (
    l2_normalize,
    pool_window_embeddings,
    split_text_into_token_safe_windows,
)

__all__ = [
    "EMBEDDING_VERSION",
    "EmbeddingBatchResult",
    "EmbeddingCache",
    "EmbeddingConfig",
    "EmbeddingEngine",
    "SentenceTransformerBackend",
    "WindowEmbeddingStats",
    "compute_embedding_config_hash",
    "l2_normalize",
    "pool_window_embeddings",
    "split_text_into_token_safe_windows",
]
