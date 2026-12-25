"""Benchmark construction and anti-leakage boundaries.

Responsibilities (Phase 1):
- Perform paper-level splitting into `dev` and `frozen_eval` sets.
- Build separate runtime input views (`QuestionInput`) and evaluation label tables (`GoldReference`).
- Generate immutable `benchmark_manifest.json` with SHA-256 integrity hashes.
"""
