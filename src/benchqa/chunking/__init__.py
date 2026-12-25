"""Document chunking engine with full evidence provenance and caching.

Strategies:
- `fixed_size`: token-offset sliding window across paper paragraphs.
- `section_aware`: groups paragraphs strictly inside original QASPER section boundaries.
- `semantic`: embedding-based cosine-similarity boundary detection (CPU-only, cached).

All chunkers accept strictly `PaperRecord` (no questions, reference answers, or gold evidence).
"""

from benchqa.chunking.base import BaseChunker, compute_config_hash, compute_paper_content_hash
from benchqa.chunking.cache import ChunkCache, compute_chunk_cache_key
from benchqa.chunking.fixed import FixedSizeChunker
from benchqa.chunking.schemas import (
    CHUNKING_VERSION,
    ChunkingConfig,
    ChunkRecord,
    ChunkValidationReport,
    SourceSpan,
)
from benchqa.chunking.section_aware import SectionAwareChunker
from benchqa.chunking.semantic import (
    LocalSentenceTransformerEmbedder,
    SemanticChunker,
    UnitEmbeddingCache,
)
from benchqa.chunking.validation import (
    compute_paragraph_evidence_coverage,
    validate_paper_chunks,
)

__all__ = [
    "CHUNKING_VERSION",
    "BaseChunker",
    "ChunkCache",
    "ChunkRecord",
    "ChunkValidationReport",
    "ChunkingConfig",
    "FixedSizeChunker",
    "LocalSentenceTransformerEmbedder",
    "SectionAwareChunker",
    "SemanticChunker",
    "SourceSpan",
    "UnitEmbeddingCache",
    "compute_chunk_cache_key",
    "compute_config_hash",
    "compute_paper_content_hash",
    "compute_paragraph_evidence_coverage",
    "validate_paper_chunks",
]
