"""Retrieval, answer quality, and faithfulness evaluation metrics.

Responsibilities (Phases 1-2):
- Phase 1: QASPER normalization, chunk-to-gold evidence alignment, Recall@K, MRR, Exact Match, token F1.
- Phase 2: Independent LLM-as-judge faithfulness evaluator via official `groq` SDK with strict JSON output.
- Enforce judge isolation: pass `(question, retrieved_context, generated_answer)` only, never gold answers.
"""
