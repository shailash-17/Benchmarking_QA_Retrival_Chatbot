"""CPU-only embedding providers and persistent vector caching.

Responsibilities (Phase 2):
- Wrap configurable `sentence-transformers` models strictly on CPU (`device="cpu"`).
- Produce L2-normalized dense embeddings with model ID and revision fingerprinting.
- Cache vectors on disk keyed by `(model_id, model_revision, chunk_set_hash)`.
"""
