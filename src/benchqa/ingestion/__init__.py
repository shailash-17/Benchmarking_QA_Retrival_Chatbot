"""Dataset ingestion for QASPER.

Responsibilities (Phase 1):
- Load `allenai/qasper` via Hugging Face Datasets Parquet backend (datasets 3.x/4.x compatible).
- Record exact Hub revision SHA and source split metadata.
- Normalize raw paper, section, paragraph, question, answer, and evidence records into typed schemas.
"""
