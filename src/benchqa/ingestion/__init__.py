"""Dataset ingestion for QASPER.

Responsibilities (Phase 1):
- Load `allenai/qasper` via Hugging Face Datasets Parquet backend (datasets 3.x/4.x compatible).
- Record exact Hub revision SHA and source split metadata.
- Normalize raw papers, sections, paragraphs, questions, answers, and evidence into typed schemas.
"""
