"""Sparse (BM25), dense (FAISS CPU), and hybrid (RRF) retrieval engines."""

from benchqa.retrieval.base import BaseRetriever, compute_retrieval_config_hash
from benchqa.retrieval.bm25 import BM25PaperIndex, BM25Retriever, tokenize_scientific_text
from benchqa.retrieval.dense import DenseFaissRetriever, FaissPaperIndex
from benchqa.retrieval.hybrid import HybridRRFRetriever, reciprocal_rank_fusion
from benchqa.retrieval.schemas import (
    RETRIEVAL_VERSION,
    ComponentRank,
    RetrievalConfig,
    RetrievalMethod,
    RetrievalResultItem,
)

__all__ = [
    "RETRIEVAL_VERSION",
    "BaseRetriever",
    "BM25PaperIndex",
    "BM25Retriever",
    "ComponentRank",
    "DenseFaissRetriever",
    "FaissPaperIndex",
    "HybridRRFRetriever",
    "RetrievalConfig",
    "RetrievalMethod",
    "RetrievalResultItem",
    "compute_retrieval_config_hash",
    "reciprocal_rank_fusion",
    "tokenize_scientific_text",
]
