"""
RAG 2.0 Components - Module Initialization

This module provides advanced RAG 2.0 capabilities including:
- Agentic retrieval with iterative refinement
- Query optimization (expansion, decomposition, HyDE)
- Advanced re-ranking (cross-encoder, MMR, RRF)
- Context optimization (compression, deduplication, citations)
- Enhanced search with embedding support
"""


from .agentic_rag import AgenticRAG, RetrievalStrategy
from .query_optimizer import QueryOptimizer
from .reranker import ResultReranker
from .context_optimizer import ContextOptimizer
from .search_module_v2 import EnhancedSearchEngine

__all__ = [
    "AgenticRAG",
    "RetrievalStrategy",
    "QueryOptimizer",
    "ResultReranker",
    "ContextOptimizer",
    "EnhancedSearchEngine",
]