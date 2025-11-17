
"""
agentic_rag.py

Agentic RAG 2.0 Orchestrator:
- Iterative retrieval with self-reflection
- Multi-stage query optimization
- Intelligent re-ranking and context optimization
- Adaptive retrieval strategies
"""

from __future__ import annotations

import logging
import time
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path
from enum import Enum

# Import our RAG components
from .query_optimizer import QueryOptimizer        # ✅ CORRECT - Has dot
from .reranker import ResultReranker                # ✅ CORRECT - Has dot
from .context_optimizer import ContextOptimizer     # ✅ CORRECT - Has dot


class RetrievalStrategy(Enum):
    """Retrieval strategies for different query types."""
    SIMPLE = "simple"  # Single retrieval
    ITERATIVE = "iterative"  # Multiple iterations with refinement
    DECOMPOSE = "decompose"  # Break into sub-questions
    HYDE = "hyde"  # Use HyDE for better retrieval


class AgenticRAG:
    """
    Agentic RAG 2.0 system with self-reflection and adaptive retrieval.
    """

    def __init__(
            self,
            search_engine: Any,  # Your StandaloneSearchEngine
            embedding_generator: Any,  # Your EmbeddingGenerator
            query_optimizer: Optional[QueryOptimizer] = None,
            reranker: Optional[ResultReranker] = None,
            context_optimizer: Optional[ContextOptimizer] = None,
            max_iterations: int = 3,
            min_confidence_threshold: float = 0.7,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize Agentic RAG system.

        Parameters
        ----------
        search_engine : Any
            Search engine instance (StandaloneSearchEngine)
        embedding_generator : Any
            Embedding generator for query encoding
        query_optimizer : Optional[QueryOptimizer]
            Query optimization module
        reranker : Optional[ResultReranker]
            Result re-ranking module
        context_optimizer : Optional[ContextOptimizer]
            Context optimization module
        max_iterations : int
            Maximum retrieval iterations
        min_confidence_threshold : float
            Minimum confidence to stop iterating
        logger : Optional[logging.Logger]
            Logger instance
        """
        self.search_engine = search_engine
        self.embedding_generator = embedding_generator
        self.max_iterations = max_iterations
        self.min_confidence_threshold = min_confidence_threshold
        self.logger = logger or logging.getLogger(__name__)

        # Initialize RAG 2.0 components
        self.query_optimizer = query_optimizer or QueryOptimizer(logger=self.logger)
        self.reranker = reranker or ResultReranker(logger=self.logger)
        self.context_optimizer = context_optimizer or ContextOptimizer(logger=self.logger)

        self.logger.info("Initialized Agentic RAG 2.0 System")

    def select_strategy(self, query: str) -> RetrievalStrategy:
        """
        Automatically select retrieval strategy based on query.

        Parameters
        ----------
        query : str
            User query

        Returns
        -------
        RetrievalStrategy
            Selected strategy
        """
        query_lower = query.lower()

        # Decompose for comparative/complex questions
        if any(word in query_lower for word in ["compare", "difference", "versus", "vs"]):
            return RetrievalStrategy.DECOMPOSE

        # HyDE for conceptual questions
        if any(word in query_lower for word in ["what is", "explain", "describe", "define"]):
            return RetrievalStrategy.HYDE

        # Iterative for multi-faceted questions
        if any(word in query_lower for word in ["and", "also", "additionally", "furthermore"]):
            return RetrievalStrategy.ITERATIVE

        # Default to simple
        return RetrievalStrategy.SIMPLE

    def assess_retrieval_quality(
            self,
            query: str,
            results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Assess quality of retrieved results.

        Parameters
        ----------
        query : str
            Original query
        results : List[Dict[str, Any]]
            Retrieved results

        Returns
        -------
        Dict[str, Any]
            Quality assessment with confidence score
        """
        if not results:
            return {
                "confidence": 0.0,
                "is_sufficient": False,
                "reason": "No results found",
            }

        # Calculate metrics
        avg_score = sum(r.get('score', 0) for r in results) / len(results)
        top_score = results[0].get('score', 0) if results else 0
        result_count = len(results)

        # Diversity: unique sources
        sources = set(r.get('metadata', {}).get('file_name') for r in results)
        diversity = len(sources) / max(result_count, 1)

        # Simple confidence calculation
        confidence = (avg_score * 0.4 + top_score * 0.4 + diversity * 0.2)

        is_sufficient = (
                confidence >= self.min_confidence_threshold
                and result_count >= 3
        )

        assessment = {
            "confidence": confidence,
            "is_sufficient": is_sufficient,
            "avg_score": avg_score,
            "top_score": top_score,
            "result_count": result_count,
            "diversity": diversity,
            "reason": self._get_assessment_reason(confidence, is_sufficient),
        }

        return assessment

    def _get_assessment_reason(self, confidence: float, is_sufficient: bool) -> str:
        """Generate human-readable assessment reason."""
        if is_sufficient:
            return "High-quality results with good coverage"
        elif confidence < 0.5:
            return "Low relevance scores - need better query"
        else:
            return "Need more diverse results"

    def retrieve_simple(
            self,
            query: str,
            top_k: int = 10,
            search_method: str = "hybrid",
    ) -> List[Dict[str, Any]]:
        """
        Simple single-stage retrieval.

        Parameters
        ----------
        query : str
            Search query
        top_k : int
            Number of results
        search_method : str
            Search method

        Returns
        -------
        List[Dict[str, Any]]
            Retrieved results
        """
        self.logger.info(f"[SIMPLE] Retrieving with method: {search_method}")

        results = self.search_engine.search(
            query=query,
            method=search_method,
            top_k=top_k * 2,  # Get more for re-ranking
        )

        # Re-rank
        # Fix: SentenceTransformer uses encode() not encode_batch()
        query_embedding = self.embedding_generator.encode(
            query,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        reranked = self.reranker.hybrid_rerank(
            query=query,
            results=results,
            query_embedding=query_embedding,
            top_k=top_k,
        )

        return reranked

    def retrieve_iterative(
            self,
            query: str,
            top_k: int = 10,
            max_iterations: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Iterative retrieval with self-reflection.

        Parameters
        ----------
        query : str
            Original query
        top_k : int
            Number of final results
        max_iterations : Optional[int]
            Max iterations (overrides default)

        Returns
        -------
        Dict[str, Any]
            Results with iteration history
        """
        max_iter = max_iterations or self.max_iterations
        self.logger.info(f"[ITERATIVE] Starting iterative retrieval (max {max_iter} iterations)")

        all_results = []
        iteration_history = []
        current_query = query

        for iteration in range(1, max_iter + 1):
            self.logger.info(f"--- Iteration {iteration}/{max_iter} ---")

            # Retrieve
            results = self.retrieve_simple(
                query=current_query,
                top_k=top_k,
            )

            # Assess quality
            assessment = self.assess_retrieval_quality(current_query, results)

            iteration_info = {
                "iteration": iteration,
                "query": current_query,
                "results_count": len(results),
                "assessment": assessment,
            }
            iteration_history.append(iteration_info)

            self.logger.info(
                f"Iteration {iteration}: {len(results)} results, "
                f"confidence: {assessment['confidence']:.2f}"
            )

            # Add to pool
            all_results.extend(results)

            # Check if sufficient
            if assessment['is_sufficient']:
                self.logger.info(f"âœ… Sufficient results after {iteration} iteration(s)")
                break

            # Refine query for next iteration
            if iteration < max_iter:
                context_summary = self._summarize_results(results)
                current_query = self.query_optimizer.rewrite_query(
                    query=query,
                    context=context_summary,
                )
                self.logger.info(f"Refined query: {current_query}")

        # Deduplicate and re-rank final pool
        final_results = self.context_optimizer.remove_duplicates(all_results)

        return {
            "results": final_results[:top_k],
            "iterations": len(iteration_history),
            "iteration_history": iteration_history,
            "final_assessment": assessment,
        }

    def retrieve_decomposed(
            self,
            query: str,
            top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Retrieve by decomposing query into sub-questions.

        Parameters
        ----------
        query : str
            Complex query
        top_k : int
            Number of final results

        Returns
        -------
        Dict[str, Any]
            Results from all sub-questions
        """
        self.logger.info("[DECOMPOSE] Decomposing query into sub-questions")

        # Decompose query
        sub_queries = self.query_optimizer.decompose_query(query, use_llm=False)
        self.logger.info(f"Generated {len(sub_queries)} sub-questions")

        # Retrieve for each sub-question
        all_result_lists = []
        sub_query_results = []

        for i, sub_query in enumerate(sub_queries, 1):
            self.logger.info(f"Sub-query {i}/{len(sub_queries)}: {sub_query}")

            results = self.retrieve_simple(
                query=sub_query,
                top_k=top_k // len(sub_queries) + 2,
            )

            all_result_lists.append(results)
            sub_query_results.append({
                "sub_query": sub_query,
                "results": results,
                "count": len(results),
            })

        # Fuse results using RRF
        fused = self.reranker.reciprocal_rank_fusion(
            result_lists=all_result_lists,
            top_k=top_k * 2,
        )

        # Final re-ranking
        # Fix: SentenceTransformer uses encode() not encode_batch()
        query_embedding = self.embedding_generator.encode(
            query,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        final_results = self.reranker.rerank_mmr(
            query_embedding=query_embedding,
            results=fused,
            top_k=top_k,
        )

        return {
            "results": final_results,
            "sub_queries": sub_query_results,
            "fusion_method": "RRF",
        }

    def retrieve_hyde(
            self,
            query: str,
            top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Retrieve using HyDE (Hypothetical Document Embeddings).

        Parameters
        ----------
        query : str
            Search query
        top_k : int
            Number of results

        Returns
        -------
        Dict[str, Any]
            Results using HyDE
        """
        self.logger.info("[HYDE] Generating hypothetical document")

        # Generate hypothetical document
        hyde_doc = self.query_optimizer.generate_hyde_document(query)
        self.logger.info(f"HyDE document: {hyde_doc[:100]}...")

        # Search with both original query and HyDE
        original_results = self.retrieve_simple(query, top_k=top_k)
        hyde_results = self.retrieve_simple(hyde_doc, top_k=top_k)

        # Fuse results
        fused = self.reranker.reciprocal_rank_fusion(
            result_lists=[original_results, hyde_results],
            top_k=top_k,
        )

        return {
            "results": fused,
            "hyde_document": hyde_doc,
            "original_count": len(original_results),
            "hyde_count": len(hyde_results),
        }

    def _summarize_results(self, results: List[Dict[str, Any]]) -> str:
        """Create brief summary of results for query refinement."""
        if not results:
            return "No results found"

        top_3 = results[:3]
        summary_parts = []

        for i, r in enumerate(top_3, 1):
            text = r.get('text', '')[:100]
            summary_parts.append(f"{i}. {text}...")

        return " | ".join(summary_parts)

    def query(
            self,
            query: str,
            strategy: Optional[RetrievalStrategy] = None,
            top_k: int = 10,
            optimize_context: bool = True,
            max_context_length: int = 4000,
    ) -> Dict[str, Any]:
        """
        Main query interface with automatic strategy selection.

        Parameters
        ----------
        query : str
            User query
        strategy : Optional[RetrievalStrategy]
            Retrieval strategy (auto-selected if None)
        top_k : int
            Number of final results
        optimize_context : bool
            Apply context optimization
        max_context_length : int
            Maximum context length

        Returns
        -------
        Dict[str, Any]
            Complete retrieval results with metadata
        """
        start_time = time.time()

        self.logger.info("=" * 70)
        self.logger.info("AGENTIC RAG 2.0 QUERY")
        self.logger.info("=" * 70)
        self.logger.info(f"Query: {query}")

        # Select strategy
        if strategy is None:
            strategy = self.select_strategy(query)
        self.logger.info(f"Strategy: {strategy.value}")

        # Execute retrieval based on strategy
        if strategy == RetrievalStrategy.SIMPLE:
            results = self.retrieve_simple(query, top_k)
            retrieval_info = {"strategy": "simple"}

        elif strategy == RetrievalStrategy.ITERATIVE:
            retrieval_result = self.retrieve_iterative(query, top_k)
            results = retrieval_result["results"]
            retrieval_info = {
                "strategy": "iterative",
                "iterations": retrieval_result["iterations"],
                "iteration_history": retrieval_result["iteration_history"],
            }

        elif strategy == RetrievalStrategy.DECOMPOSE:
            retrieval_result = self.retrieve_decomposed(query, top_k)
            results = retrieval_result["results"]
            retrieval_info = {
                "strategy": "decompose",
                "sub_queries": retrieval_result["sub_queries"],
            }

        elif strategy == RetrievalStrategy.HYDE:
            retrieval_result = self.retrieve_hyde(query, top_k)
            results = retrieval_result["results"]
            retrieval_info = {
                "strategy": "hyde",
                "hyde_document": retrieval_result["hyde_document"],
            }

        else:
            results = self.retrieve_simple(query, top_k)
            retrieval_info = {"strategy": "simple"}

        # Optimize context
        if optimize_context:
            optimization_result = self.context_optimizer.optimize_context(
                results=results,
                max_length=max_context_length,
            )
            final_results = optimization_result["optimized_results"]
            context_summary = optimization_result["summary"]
        else:
            final_results = results
            context_summary = self.context_optimizer.create_context_summary(results)

        elapsed = time.time() - start_time

        # Build final response
        response = {
            "query": query,
            "results": final_results,
            "retrieval_info": retrieval_info,
            "context_summary": context_summary,
            "time_elapsed": elapsed,
            "total_results": len(final_results),
        }

        self.logger.info("=" * 70)
        self.logger.info(f"Retrieved {len(final_results)} results in {elapsed:.2f}s")
        self.logger.info(f"Strategy: {strategy.value}")
        self.logger.info(f"Context: {context_summary['total_characters']} chars, "
                         f"{context_summary['source_count']} sources")
        self.logger.info("=" * 70)

        return response


__all__ = ["AgenticRAG", "RetrievalStrategy"]

# """
# agentic_rag.py
#
# Agentic RAG 2.0 Orchestrator:
# - Iterative retrieval with self-reflection
# - Multi-stage query optimization
# - Intelligent re-ranking and context optimization
# - Adaptive retrieval strategies
# """
#
# from __future__ import annotations
#
# import logging
# import time
# from typing import List, Dict, Any, Optional, Callable
# from pathlib import Path
# from enum import Enum
#
# # Import our RAG components
# from .query_optimizer import QueryOptimizer        # ✅ CORRECT - Has dot
# from .reranker import ResultReranker                # ✅ CORRECT - Has dot
# from .context_optimizer import ContextOptimizer     # ✅ CORRECT - Has dot
#
#
# class RetrievalStrategy(Enum):
#     """Retrieval strategies for different query types."""
#     SIMPLE = "simple"  # Single retrieval
#     ITERATIVE = "iterative"  # Multiple iterations with refinement
#     DECOMPOSE = "decompose"  # Break into sub-questions
#     HYDE = "hyde"  # Use HyDE for better retrieval
#
#
# class AgenticRAG:
#     """
#     Agentic RAG 2.0 system with self-reflection and adaptive retrieval.
#     """
#
#     def __init__(
#             self,
#             search_engine: Any,  # Your StandaloneSearchEngine
#             embedding_generator: Any,  # Your EmbeddingGenerator
#             query_optimizer: Optional[QueryOptimizer] = None,
#             reranker: Optional[ResultReranker] = None,
#             context_optimizer: Optional[ContextOptimizer] = None,
#             max_iterations: int = 3,
#             min_confidence_threshold: float = 0.7,
#             logger: Optional[logging.Logger] = None,
#     ):
#         """
#         Initialize Agentic RAG system.
#
#         Parameters
#         ----------
#         search_engine : Any
#             Search engine instance (StandaloneSearchEngine)
#         embedding_generator : Any
#             Embedding generator for query encoding
#         query_optimizer : Optional[QueryOptimizer]
#             Query optimization module
#         reranker : Optional[ResultReranker]
#             Result re-ranking module
#         context_optimizer : Optional[ContextOptimizer]
#             Context optimization module
#         max_iterations : int
#             Maximum retrieval iterations
#         min_confidence_threshold : float
#             Minimum confidence to stop iterating
#         logger : Optional[logging.Logger]
#             Logger instance
#         """
#         self.search_engine = search_engine
#         self.embedding_generator = embedding_generator
#         self.max_iterations = max_iterations
#         self.min_confidence_threshold = min_confidence_threshold
#         self.logger = logger or logging.getLogger(__name__)
#
#         # Initialize RAG 2.0 components
#         self.query_optimizer = query_optimizer or QueryOptimizer(logger=self.logger)
#         self.reranker = reranker or ResultReranker(logger=self.logger)
#         self.context_optimizer = context_optimizer or ContextOptimizer(logger=self.logger)
#
#         self.logger.info("Initialized Agentic RAG 2.0 System")
#
#     def select_strategy(self, query: str) -> RetrievalStrategy:
#         """
#         Automatically select retrieval strategy based on query.
#
#         Parameters
#         ----------
#         query : str
#             User query
#
#         Returns
#         -------
#         RetrievalStrategy
#             Selected strategy
#         """
#         query_lower = query.lower()
#
#         # Decompose for comparative/complex questions
#         if any(word in query_lower for word in ["compare", "difference", "versus", "vs"]):
#             return RetrievalStrategy.DECOMPOSE
#
#         # HyDE for conceptual questions
#         if any(word in query_lower for word in ["what is", "explain", "describe", "define"]):
#             return RetrievalStrategy.HYDE
#
#         # Iterative for multi-faceted questions
#         if any(word in query_lower for word in ["and", "also", "additionally", "furthermore"]):
#             return RetrievalStrategy.ITERATIVE
#
#         # Default to simple
#         return RetrievalStrategy.SIMPLE
#
#     def assess_retrieval_quality(
#             self,
#             query: str,
#             results: List[Dict[str, Any]],
#     ) -> Dict[str, Any]:
#         """
#         Assess quality of retrieved results.
#
#         Parameters
#         ----------
#         query : str
#             Original query
#         results : List[Dict[str, Any]]
#             Retrieved results
#
#         Returns
#         -------
#         Dict[str, Any]
#             Quality assessment with confidence score
#         """
#         if not results:
#             return {
#                 "confidence": 0.0,
#                 "is_sufficient": False,
#                 "reason": "No results found",
#             }
#
#         # Calculate metrics
#         avg_score = sum(r.get('score', 0) for r in results) / len(results)
#         top_score = results[0].get('score', 0) if results else 0
#         result_count = len(results)
#
#         # Diversity: unique sources
#         sources = set(r.get('metadata', {}).get('file_name') for r in results)
#         diversity = len(sources) / max(result_count, 1)
#
#         # Simple confidence calculation
#         confidence = (avg_score * 0.4 + top_score * 0.4 + diversity * 0.2)
#
#         is_sufficient = (
#                 confidence >= self.min_confidence_threshold
#                 and result_count >= 3
#         )
#
#         assessment = {
#             "confidence": confidence,
#             "is_sufficient": is_sufficient,
#             "avg_score": avg_score,
#             "top_score": top_score,
#             "result_count": result_count,
#             "diversity": diversity,
#             "reason": self._get_assessment_reason(confidence, is_sufficient),
#         }
#
#         return assessment
#
#     def _get_assessment_reason(self, confidence: float, is_sufficient: bool) -> str:
#         """Generate human-readable assessment reason."""
#         if is_sufficient:
#             return "High-quality results with good coverage"
#         elif confidence < 0.5:
#             return "Low relevance scores - need better query"
#         else:
#             return "Need more diverse results"
#
#     def retrieve_simple(
#             self,
#             query: str,
#             top_k: int = 10,
#             search_method: str = "hybrid",
#     ) -> List[Dict[str, Any]]:
#         """
#         Simple single-stage retrieval.
#
#         Parameters
#         ----------
#         query : str
#             Search query
#         top_k : int
#             Number of results
#         search_method : str
#             Search method
#
#         Returns
#         -------
#         List[Dict[str, Any]]
#             Retrieved results
#         """
#         self.logger.info(f"[SIMPLE] Retrieving with method: {search_method}")
#
#         results = self.search_engine.search(
#             query=query,
#             method=search_method,
#             top_k=top_k * 2,  # Get more for re-ranking
#         )
#
#         # Re-rank
#         query_embedding = self.embedding_generator.encode_batch(
#             [query],
#             show_progress_bar=False,
#         )[0]
#
#         reranked = self.reranker.hybrid_rerank(
#             query=query,
#             results=results,
#             query_embedding=query_embedding,
#             top_k=top_k,
#         )
#
#         return reranked
#
#     def retrieve_iterative(
#             self,
#             query: str,
#             top_k: int = 10,
#             max_iterations: Optional[int] = None,
#     ) -> Dict[str, Any]:
#         """
#         Iterative retrieval with self-reflection.
#
#         Parameters
#         ----------
#         query : str
#             Original query
#         top_k : int
#             Number of final results
#         max_iterations : Optional[int]
#             Max iterations (overrides default)
#
#         Returns
#         -------
#         Dict[str, Any]
#             Results with iteration history
#         """
#         max_iter = max_iterations or self.max_iterations
#         self.logger.info(f"[ITERATIVE] Starting iterative retrieval (max {max_iter} iterations)")
#
#         all_results = []
#         iteration_history = []
#         current_query = query
#
#         for iteration in range(1, max_iter + 1):
#             self.logger.info(f"--- Iteration {iteration}/{max_iter} ---")
#
#             # Retrieve
#             results = self.retrieve_simple(
#                 query=current_query,
#                 top_k=top_k,
#             )
#
#             # Assess quality
#             assessment = self.assess_retrieval_quality(current_query, results)
#
#             iteration_info = {
#                 "iteration": iteration,
#                 "query": current_query,
#                 "results_count": len(results),
#                 "assessment": assessment,
#             }
#             iteration_history.append(iteration_info)
#
#             self.logger.info(
#                 f"Iteration {iteration}: {len(results)} results, "
#                 f"confidence: {assessment['confidence']:.2f}"
#             )
#
#             # Add to pool
#             all_results.extend(results)
#
#             # Check if sufficient
#             if assessment['is_sufficient']:
#                 self.logger.info(f"âœ… Sufficient results after {iteration} iteration(s)")
#                 break
#
#             # Refine query for next iteration
#             if iteration < max_iter:
#                 context_summary = self._summarize_results(results)
#                 current_query = self.query_optimizer.rewrite_query(
#                     query=query,
#                     context=context_summary,
#                 )
#                 self.logger.info(f"Refined query: {current_query}")
#
#         # Deduplicate and re-rank final pool
#         final_results = self.context_optimizer.remove_duplicates(all_results)
#
#         return {
#             "results": final_results[:top_k],
#             "iterations": len(iteration_history),
#             "iteration_history": iteration_history,
#             "final_assessment": assessment,
#         }
#
#     def retrieve_decomposed(
#             self,
#             query: str,
#             top_k: int = 10,
#     ) -> Dict[str, Any]:
#         """
#         Retrieve by decomposing query into sub-questions.
#
#         Parameters
#         ----------
#         query : str
#             Complex query
#         top_k : int
#             Number of final results
#
#         Returns
#         -------
#         Dict[str, Any]
#             Results from all sub-questions
#         """
#         self.logger.info("[DECOMPOSE] Decomposing query into sub-questions")
#
#         # Decompose query
#         sub_queries = self.query_optimizer.decompose_query(query, use_llm=False)
#         self.logger.info(f"Generated {len(sub_queries)} sub-questions")
#
#         # Retrieve for each sub-question
#         all_result_lists = []
#         sub_query_results = []
#
#         for i, sub_query in enumerate(sub_queries, 1):
#             self.logger.info(f"Sub-query {i}/{len(sub_queries)}: {sub_query}")
#
#             results = self.retrieve_simple(
#                 query=sub_query,
#                 top_k=top_k // len(sub_queries) + 2,
#             )
#
#             all_result_lists.append(results)
#             sub_query_results.append({
#                 "sub_query": sub_query,
#                 "results": results,
#                 "count": len(results),
#             })
#
#         # Fuse results using RRF
#         fused = self.reranker.reciprocal_rank_fusion(
#             result_lists=all_result_lists,
#             top_k=top_k * 2,
#         )
#
#         # Final re-ranking
#         query_embedding = self.embedding_generator.encode_batch(
#             [query],
#             show_progress_bar=False,
#         )[0]
#
#         final_results = self.reranker.rerank_mmr(
#             query_embedding=query_embedding,
#             results=fused,
#             top_k=top_k,
#         )
#
#         return {
#             "results": final_results,
#             "sub_queries": sub_query_results,
#             "fusion_method": "RRF",
#         }
#
#     def retrieve_hyde(
#             self,
#             query: str,
#             top_k: int = 10,
#     ) -> Dict[str, Any]:
#         """
#         Retrieve using HyDE (Hypothetical Document Embeddings).
#
#         Parameters
#         ----------
#         query : str
#             Search query
#         top_k : int
#             Number of results
#
#         Returns
#         -------
#         Dict[str, Any]
#             Results using HyDE
#         """
#         self.logger.info("[HYDE] Generating hypothetical document")
#
#         # Generate hypothetical document
#         hyde_doc = self.query_optimizer.generate_hyde_document(query)
#         self.logger.info(f"HyDE document: {hyde_doc[:100]}...")
#
#         # Search with both original query and HyDE
#         original_results = self.retrieve_simple(query, top_k=top_k)
#         hyde_results = self.retrieve_simple(hyde_doc, top_k=top_k)
#
#         # Fuse results
#         fused = self.reranker.reciprocal_rank_fusion(
#             result_lists=[original_results, hyde_results],
#             top_k=top_k,
#         )
#
#         return {
#             "results": fused,
#             "hyde_document": hyde_doc,
#             "original_count": len(original_results),
#             "hyde_count": len(hyde_results),
#         }
#
#     def _summarize_results(self, results: List[Dict[str, Any]]) -> str:
#         """Create brief summary of results for query refinement."""
#         if not results:
#             return "No results found"
#
#         top_3 = results[:3]
#         summary_parts = []
#
#         for i, r in enumerate(top_3, 1):
#             text = r.get('text', '')[:100]
#             summary_parts.append(f"{i}. {text}...")
#
#         return " | ".join(summary_parts)
#
#     def query(
#             self,
#             query: str,
#             strategy: Optional[RetrievalStrategy] = None,
#             top_k: int = 10,
#             optimize_context: bool = True,
#             max_context_length: int = 4000,
#     ) -> Dict[str, Any]:
#         """
#         Main query interface with automatic strategy selection.
#
#         Parameters
#         ----------
#         query : str
#             User query
#         strategy : Optional[RetrievalStrategy]
#             Retrieval strategy (auto-selected if None)
#         top_k : int
#             Number of final results
#         optimize_context : bool
#             Apply context optimization
#         max_context_length : int
#             Maximum context length
#
#         Returns
#         -------
#         Dict[str, Any]
#             Complete retrieval results with metadata
#         """
#         start_time = time.time()
#
#         self.logger.info("=" * 70)
#         self.logger.info("AGENTIC RAG 2.0 QUERY")
#         self.logger.info("=" * 70)
#         self.logger.info(f"Query: {query}")
#
#         # Select strategy
#         if strategy is None:
#             strategy = self.select_strategy(query)
#         self.logger.info(f"Strategy: {strategy.value}")
#
#         # Execute retrieval based on strategy
#         if strategy == RetrievalStrategy.SIMPLE:
#             results = self.retrieve_simple(query, top_k)
#             retrieval_info = {"strategy": "simple"}
#
#         elif strategy == RetrievalStrategy.ITERATIVE:
#             retrieval_result = self.retrieve_iterative(query, top_k)
#             results = retrieval_result["results"]
#             retrieval_info = {
#                 "strategy": "iterative",
#                 "iterations": retrieval_result["iterations"],
#                 "iteration_history": retrieval_result["iteration_history"],
#             }
#
#         elif strategy == RetrievalStrategy.DECOMPOSE:
#             retrieval_result = self.retrieve_decomposed(query, top_k)
#             results = retrieval_result["results"]
#             retrieval_info = {
#                 "strategy": "decompose",
#                 "sub_queries": retrieval_result["sub_queries"],
#             }
#
#         elif strategy == RetrievalStrategy.HYDE:
#             retrieval_result = self.retrieve_hyde(query, top_k)
#             results = retrieval_result["results"]
#             retrieval_info = {
#                 "strategy": "hyde",
#                 "hyde_document": retrieval_result["hyde_document"],
#             }
#
#         else:
#             results = self.retrieve_simple(query, top_k)
#             retrieval_info = {"strategy": "simple"}
#
#         # Optimize context
#         if optimize_context:
#             optimization_result = self.context_optimizer.optimize_context(
#                 results=results,
#                 max_length=max_context_length,
#             )
#             final_results = optimization_result["optimized_results"]
#             context_summary = optimization_result["summary"]
#         else:
#             final_results = results
#             context_summary = self.context_optimizer.create_context_summary(results)
#
#         elapsed = time.time() - start_time
#
#         # Build final response
#         response = {
#             "query": query,
#             "results": final_results,
#             "retrieval_info": retrieval_info,
#             "context_summary": context_summary,
#             "time_elapsed": elapsed,
#             "total_results": len(final_results),
#         }
#
#         self.logger.info("=" * 70)
#         self.logger.info(f"Retrieved {len(final_results)} results in {elapsed:.2f}s")
#         self.logger.info(f"Strategy: {strategy.value}")
#         self.logger.info(f"Context: {context_summary['total_characters']} chars, "
#                          f"{context_summary['source_count']} sources")
#         self.logger.info("=" * 70)
#
#         return response
#
#
# __all__ = ["AgenticRAG", "RetrievalStrategy"]
