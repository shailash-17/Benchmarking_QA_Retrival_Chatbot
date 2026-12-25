"""Controlled single-factor experiment runner and tracking.

Responsibilities (Phase 2):
- Execute single-factor sweeps defined in `configs/experiments.yaml`.
- Enforce invariant checks (fixed corpus manifest, question set, retrieval scope, seed, and model IDs).
- Persist atomic `(run_id, question_id)` checkpoints in SQLite for resumable execution.
"""
