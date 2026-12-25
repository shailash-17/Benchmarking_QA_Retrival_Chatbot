"""Sparse, dense, and hybrid retrieval engines.

Responsibilities (Phase 2):
- Provide a unified `Retriever` interface supporting within-paper and cross-paper scopes.
- Implement BM25 (`rank-bm25`), dense cosine search (`faiss-cpu`), and hybrid fusion (RRF / weighted).
- Accept only `QuestionInput` and chunks; never expose gold evidence or reference answers.
"""
