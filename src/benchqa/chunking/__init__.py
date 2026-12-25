"""Document chunking strategies with full evidence provenance.

Responsibilities (Phase 2):
- Provide a unified `Chunker` interface for `fixed_size`, `semantic`, and `section_aware` chunking.
- Track `paper_id`, `section_path`, `paragraph_ids`, and character offsets on every chunk.
- Report token/character length distributions across matched budgets.
"""
