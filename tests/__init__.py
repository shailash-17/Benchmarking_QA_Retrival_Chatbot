"""Automated test suite for BenchQA.

Planned test categories (Phases 1-3):
- `unit/`: normalization, provenance, metrics (Recall@K, MRR, EM, token F1), config parsing.
- `leakage/`: separation of `QuestionInput`, `GoldReference`, and `JudgeInput`, plus split checks.
- `integration/`: isolated API tests (mocks strictly here), SQLite resumability, FastAPI schema.
"""
