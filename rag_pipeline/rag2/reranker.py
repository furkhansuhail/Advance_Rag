"""
reranker.py

Multi-stage re-ranking for RAG 2.0:
- Cross-encoder re-ranking
- MMR (Maximal Marginal Relevance) for diversity
- Score fusion strategies
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional
import numpy as np


class ResultReranker:
    """
    Re-ranks search results for better relevance and diversity.
    """

    def __init__(
            self,
            cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device: Optional[str] = None,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize reranker.

        Parameters
        ----------
        cross_encoder_model : str
            Cross-encoder model for re-ranking
        device : Optional[str]
            Device ('cuda', 'cpu', or None)
        logger : Optional[logging.Logger]
            Logger instance
        """
        self.cross_encoder_model_name = cross_encoder_model
        self.device = device
        self.logger = logger or logging.getLogger(__name__)
        self._model = None

    def _load_model(self):
        """Lazy load cross-encoder model."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(
                    self.cross_encoder_model_name,
                    device=self.device,
                )
                self.logger.info(f"Loaded cross-encoder: {self.cross_encoder_model_name}")
            except Exception as e:
                self.logger.error(f"Failed to load cross-encoder: {e}")
                raise

    def rerank_cross_encoder(
            self,
            query: str,
            results: List[Dict[str, Any]],
            top_k: Optional[int] = None,
            text_field: str = "text",
    ) -> List[Dict[str, Any]]:
        """
        Re-rank results using cross-encoder.

        Parameters
        ----------
        query : str
            Search query
        results : List[Dict[str, Any]]
            Initial search results
        top_k : Optional[int]
            Number of results to return after re-ranking
        text_field : str
            Field containing text to rank

        Returns
        -------
        List[Dict[str, Any]]
            Re-ranked results with new scores
        """
        if not results:
            return []

        self._load_model()

        # Prepare query-document pairs
        pairs = [(query, result.get(text_field, "")) for result in results]

        # Get cross-encoder scores
        try:
            scores = self._model.predict(pairs)

            # Add re-ranking scores to results
            reranked = []
            for result, score in zip(results, scores):
                result_copy = result.copy()
                result_copy['rerank_score'] = float(score)
                result_copy['original_score'] = result.get('score', 0.0)
                reranked.append(result_copy)

            # Sort by re-ranking score
            reranked.sort(key=lambda x: x['rerank_score'], reverse=True)

            # Take top_k if specified
            if top_k:
                reranked = reranked[:top_k]

            self.logger.info(f"Re-ranked {len(results)} results using cross-encoder")
            return reranked

        except Exception as e:
            self.logger.error(f"Cross-encoder re-ranking failed: {e}")
            return results

    def rerank_mmr(
            self,
            query_embedding: np.ndarray,
            results: List[Dict[str, Any]],
            top_k: int = 10,
            lambda_param: float = 0.5,
            embedding_field: str = "embedding",
    ) -> List[Dict[str, Any]]:
        """
        Re-rank using MMR (Maximal Marginal Relevance) for diversity.

        Parameters
        ----------
        query_embedding : np.ndarray
            Query embedding vector
        results : List[Dict[str, Any]]
            Search results with embeddings
        top_k : int
            Number of results to return
        lambda_param : float
            Trade-off between relevance and diversity (0-1)
            1.0 = pure relevance, 0.0 = pure diversity
        embedding_field : str
            Field containing embeddings

        Returns
        -------
        List[Dict[str, Any]]
            Diversified results
        """
        if not results or len(results) <= top_k:
            return results

        try:
            # Extract embeddings
            doc_embeddings = []
            for r in results:
                emb = r.get(embedding_field)
                if emb is not None:
                    doc_embeddings.append(np.array(emb))
                else:
                    # If embedding not in result, skip MMR
                    self.logger.warning("Embeddings not found in results, skipping MMR")
                    return results[:top_k]

            doc_embeddings = np.array(doc_embeddings)

            # Normalize embeddings
            query_norm = query_embedding / np.linalg.norm(query_embedding)
            doc_norms = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)

            # Calculate relevance scores
            relevance_scores = np.dot(doc_norms, query_norm)

            # MMR algorithm
            selected_indices = []
            remaining_indices = list(range(len(results)))

            while len(selected_indices) < top_k and remaining_indices:
                mmr_scores = []

                for idx in remaining_indices:
                    # Relevance term
                    relevance = relevance_scores[idx]

                    # Diversity term (max similarity to already selected)
                    if selected_indices:
                        selected_embeddings = doc_norms[selected_indices]
                        similarities = np.dot(selected_embeddings, doc_norms[idx])
                        max_similarity = np.max(similarities)
                    else:
                        max_similarity = 0

                    # MMR score
                    mmr_score = lambda_param * relevance - (1 - lambda_param) * max_similarity
                    mmr_scores.append((idx, mmr_score))

                # Select best MMR score
                best_idx, best_score = max(mmr_scores, key=lambda x: x[1])
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)

            # Return selected results
            mmr_results = [results[i] for i in selected_indices]
            for i, result in enumerate(mmr_results):
                result['mmr_rank'] = i + 1

            self.logger.info(f"Applied MMR re-ranking with λ={lambda_param}")
            return mmr_results

        except Exception as e:
            self.logger.error(f"MMR re-ranking failed: {e}")
            return results[:top_k]

    def reciprocal_rank_fusion(
            self,
            result_lists: List[List[Dict[str, Any]]],
            top_k: int = 10,
            k: int = 60,
            id_field: str = "id",
    ) -> List[Dict[str, Any]]:
        """
        Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF).

        Parameters
        ----------
        result_lists : List[List[Dict[str, Any]]]
            Multiple ranked lists to fuse
        top_k : int
            Number of final results
        k : int
            RRF constant (typically 60)
        id_field : str
            Field to use as document ID

        Returns
        -------
        List[Dict[str, Any]]
            Fused and re-ranked results
        """
        if not result_lists:
            return []

        # Calculate RRF scores
        rrf_scores = {}
        doc_map = {}

        for result_list in result_lists:
            for rank, result in enumerate(result_list, start=1):
                doc_id = result.get(id_field, str(rank))
                doc_map[doc_id] = result

                # RRF formula: 1 / (k + rank)
                rrf_score = 1.0 / (k + rank)

                if doc_id in rrf_scores:
                    rrf_scores[doc_id] += rrf_score
                else:
                    rrf_scores[doc_id] = rrf_score

        # Sort by RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # Build final results
        fused_results = []
        for doc_id, score in sorted_docs[:top_k]:
            result = doc_map[doc_id].copy()
            result['rrf_score'] = score
            fused_results.append(result)

        self.logger.info(f"Fused {len(result_lists)} result lists using RRF")
        return fused_results

    def hybrid_rerank(
            self,
            query: str,
            results: List[Dict[str, Any]],
            query_embedding: Optional[np.ndarray] = None,
            top_k: int = 10,
            use_cross_encoder: bool = True,
            use_mmr: bool = True,
            mmr_lambda: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Apply hybrid re-ranking: cross-encoder + MMR.

        Parameters
        ----------
        query : str
            Search query
        results : List[Dict[str, Any]]
            Initial results
        query_embedding : Optional[np.ndarray]
            Query embedding for MMR
        top_k : int
            Final number of results
        use_cross_encoder : bool
            Apply cross-encoder re-ranking
        use_mmr : bool
            Apply MMR for diversity
        mmr_lambda : float
            MMR lambda parameter

        Returns
        -------
        List[Dict[str, Any]]
            Re-ranked results
        """
        if not results:
            return []

        reranked = results

        # Stage 1: Cross-encoder re-ranking for relevance
        if use_cross_encoder:
            # Re-rank top 50 candidates with cross-encoder
            candidates = results[:min(50, len(results))]
            reranked = self.rerank_cross_encoder(
                query=query,
                results=candidates,
                top_k=top_k * 2,  # Get more for MMR
            )

        # Stage 2: MMR for diversity
        if use_mmr and query_embedding is not None:
            reranked = self.rerank_mmr(
                query_embedding=query_embedding,
                results=reranked,
                top_k=top_k,
                lambda_param=mmr_lambda,
            )
        else:
            reranked = reranked[:top_k]

        self.logger.info(f"Hybrid re-ranking complete: {len(reranked)} final results")
        return reranked

    def score_fusion(
            self,
            results: List[Dict[str, Any]],
            score_fields: List[str],
            weights: Optional[List[float]] = None,
            normalize: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Fuse multiple scores into a single ranking.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Results with multiple score fields
        score_fields : List[str]
            Fields containing scores to fuse
        weights : Optional[List[float]]
            Weights for each score (must sum to 1.0)
        normalize : bool
            Normalize scores before fusion

        Returns
        -------
        List[Dict[str, Any]]
            Results with fused scores
        """
        if not results:
            return []

        if weights is None:
            weights = [1.0 / len(score_fields)] * len(score_fields)

        if len(weights) != len(score_fields):
            raise ValueError("Number of weights must match number of score fields")

        # Extract scores
        score_matrix = []
        for field in score_fields:
            scores = [r.get(field, 0.0) for r in results]
            score_matrix.append(scores)

        score_matrix = np.array(score_matrix)

        # Normalize if requested
        if normalize:
            for i in range(len(score_fields)):
                scores = score_matrix[i]
                min_score = scores.min()
                max_score = scores.max()
                if max_score > min_score:
                    score_matrix[i] = (scores - min_score) / (max_score - min_score)

        # Fuse scores
        fused_scores = np.dot(weights, score_matrix)

        # Add to results and sort
        fused_results = []
        for i, result in enumerate(results):
            result_copy = result.copy()
            result_copy['fused_score'] = float(fused_scores[i])
            fused_results.append(result_copy)

        fused_results.sort(key=lambda x: x['fused_score'], reverse=True)

        self.logger.info(f"Fused {len(score_fields)} score types")
        return fused_results


__all__ = ["ResultReranker"]
