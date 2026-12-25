"""Automated test suite for BenchQA.

Planned test categories (Phases 1-3):
- `unit/`: normalization, chunking provenance, metric math (Recall@K, MRR, EM, token F1), config parsing.
- `leakage/`: strict separation of `QuestionInput`, `GoldReference`, and `JudgeInput`, plus split checks.
- `integration/`: isolated API client tests (mocks permitted strictly here), SQLite resumability, FastAPI schema.
"""
