"""CPU-only embedding engine with model profiles, windowing, unloading, and caching."""

from benchqa.embeddings.engine import (
    EmbeddingCache,
    EmbeddingEngine,
    SentenceTransformerBackend,
    compute_embedding_config_hash,
    download_model_profile,
    load_model_profiles,
)
from benchqa.embeddings.schemas import (
    EMBEDDING_VERSION,
    EmbeddingBatchResult,
    EmbeddingConfig,
    EmbeddingModelProfile,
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
    "EmbeddingModelProfile",
    "SentenceTransformerBackend",
    "WindowEmbeddingStats",
    "compute_embedding_config_hash",
    "download_model_profile",
    "l2_normalize",
    "load_model_profiles",
    "pool_window_embeddings",
    "split_text_into_token_safe_windows",
]
