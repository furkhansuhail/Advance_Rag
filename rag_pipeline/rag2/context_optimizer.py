"""
context_optimizer.py

Context optimization for RAG 2.0:
- Context compression and filtering
- Relevance-based chunk selection
- Citation tracking
- Deduplication and redundancy removal
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional, Set
import re
from collections import defaultdict


class ContextOptimizer:
    """
    Optimizes retrieved context for LLM consumption.
    """

    def __init__(
            self,
            max_context_length: int = 4000,
            min_relevance_score: float = 0.5,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize context optimizer.

        Parameters
        ----------
        max_context_length : int
            Maximum context length in characters
        min_relevance_score : float
            Minimum score to include a chunk
        logger : Optional[logging.Logger]
            Logger instance
        """
        self.max_context_length = max_context_length
        self.min_relevance_score = min_relevance_score
        self.logger = logger or logging.getLogger(__name__)

    def filter_by_relevance(
            self,
            results: List[Dict[str, Any]],
            min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Filter results by relevance score.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results with scores
        min_score : Optional[float]
            Minimum score threshold

        Returns
        -------
        List[Dict[str, Any]]
            Filtered results
        """
        min_score = min_score or self.min_relevance_score

        filtered = [
            r for r in results
            if r.get('score', 0) >= min_score or r.get('rerank_score', 0) >= min_score
        ]

        removed = len(results) - len(filtered)
        if removed > 0:
            self.logger.info(f"Filtered out {removed} low-relevance results (threshold: {min_score})")

        return filtered

    def remove_duplicates(
            self,
            results: List[Dict[str, Any]],
            similarity_threshold: float = 0.95,
            text_field: str = "text",
    ) -> List[Dict[str, Any]]:
        """
        Remove near-duplicate chunks.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results
        similarity_threshold : float
            Jaccard similarity threshold for duplicates
        text_field : str
            Field containing text

        Returns
        -------
        List[Dict[str, Any]]
            Deduplicated results
        """
        if not results:
            return []

        unique_results = []
        seen_texts = []

        for result in results:
            text = result.get(text_field, "")
            if not text:
                continue

            # Check similarity with previously seen texts
            is_duplicate = False
            for seen_text in seen_texts:
                similarity = self._text_similarity(text, seen_text)
                if similarity >= similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                unique_results.append(result)
                seen_texts.append(text)

        removed = len(results) - len(unique_results)
        if removed > 0:
            self.logger.info(f"Removed {removed} duplicate chunks")

        return unique_results

    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity between two texts."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())

        if not words1 or not words2:
            return 0.0

        intersection = words1 & words2
        union = words1 | words2

        return len(intersection) / len(union)

    def compress_context(
            self,
            results: List[Dict[str, Any]],
            max_length: Optional[int] = None,
            text_field: str = "text",
    ) -> List[Dict[str, Any]]:
        """
        Compress context to fit within max length.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results
        max_length : Optional[int]
            Maximum total length in characters
        text_field : str
            Field containing text

        Returns
        -------
        List[Dict[str, Any]]
            Compressed results
        """
        max_length = max_length or self.max_context_length

        compressed = []
        total_length = 0

        for result in results:
            text = result.get(text_field, "")
            text_length = len(text)

            if total_length + text_length <= max_length:
                compressed.append(result)
                total_length += text_length
            else:
                # Truncate last chunk if needed
                remaining = max_length - total_length
                if remaining > 100:  # Only include if we can fit meaningful content
                    result_copy = result.copy()
                    result_copy[text_field] = text[:remaining] + "..."
                    result_copy['truncated'] = True
                    compressed.append(result_copy)
                break

        self.logger.info(f"Compressed context: {total_length} chars from {len(compressed)} chunks")
        return compressed

    def add_citations(
            self,
            results: List[Dict[str, Any]],
            citation_style: str = "numbered",
    ) -> List[Dict[str, Any]]:
        """
        Add citation markers to chunks.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results
        citation_style : str
            Citation style: 'numbered', 'source', 'inline'

        Returns
        -------
        List[Dict[str, Any]]
            Results with citations
        """
        cited_results = []

        for i, result in enumerate(results, start=1):
            result_copy = result.copy()

            if citation_style == "numbered":
                result_copy['citation'] = f"[{i}]"
                result_copy['citation_number'] = i

            elif citation_style == "source":
                source = result.get('metadata', {}).get('file_name', 'Unknown')
                page = result.get('metadata', {}).get('page_number', '')
                if page:
                    result_copy['citation'] = f"[{source}, p.{page}]"
                else:
                    result_copy['citation'] = f"[{source}]"

            elif citation_style == "inline":
                source = result.get('metadata', {}).get('file_name', 'Unknown')
                result_copy['citation'] = f"(Source: {source})"

            cited_results.append(result_copy)

        return cited_results

    def extract_key_sentences(
            self,
            results: List[Dict[str, Any]],
            max_sentences_per_chunk: int = 3,
            text_field: str = "text",
    ) -> List[Dict[str, Any]]:
        """
        Extract key sentences from each chunk.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results
        max_sentences_per_chunk : int
            Maximum sentences to extract per chunk
        text_field : str
            Field containing text

        Returns
        -------
        List[Dict[str, Any]]
            Results with extracted key sentences
        """
        extracted_results = []

        for result in results:
            text = result.get(text_field, "")
            sentences = self._split_sentences(text)

            if len(sentences) <= max_sentences_per_chunk:
                extracted_results.append(result)
            else:
                # Take first N sentences (simple heuristic)
                # Could be enhanced with sentence scoring
                key_sentences = sentences[:max_sentences_per_chunk]
                result_copy = result.copy()
                result_copy[text_field] = " ".join(key_sentences)
                result_copy['extracted'] = True
                result_copy['original_sentence_count'] = len(sentences)
                extracted_results.append(result_copy)

        return extracted_results

    def _split_sentences(self, text: str) -> List[str]:
        """Simple sentence splitting."""
        # Basic sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def reorder_by_source(
            self,
            results: List[Dict[str, Any]],
            group_by: str = "file_name",
    ) -> List[Dict[str, Any]]:
        """
        Reorder results by source document.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results
        group_by : str
            Metadata field to group by

        Returns
        -------
        List[Dict[str, Any]]
            Reordered results grouped by source
        """
        # Group by source
        grouped = defaultdict(list)

        for result in results:
            source = result.get('metadata', {}).get(group_by, 'Unknown')
            grouped[source].append(result)

        # Flatten back to list, maintaining source grouping
        reordered = []
        for source, chunks in grouped.items():
            reordered.extend(chunks)

        self.logger.info(f"Reordered {len(results)} chunks by {group_by} ({len(grouped)} sources)")
        return reordered

    def create_context_summary(
            self,
            results: List[Dict[str, Any]],
            text_field: str = "text",
    ) -> Dict[str, Any]:
        """
        Create summary statistics of the context.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Search results
        text_field : str
            Field containing text

        Returns
        -------
        Dict[str, Any]
            Context summary statistics
        """
        if not results:
            return {
                "total_chunks": 0,
                "total_characters": 0,
                "total_words": 0,
                "sources": [],
                "avg_score": 0.0,
            }

        total_chars = sum(len(r.get(text_field, "")) for r in results)
        total_words = sum(len(r.get(text_field, "").split()) for r in results)

        sources = set()
        for r in results:
            source = r.get('metadata', {}).get('file_name')
            if source:
                sources.add(source)

        scores = [r.get('score', 0) or r.get('rerank_score', 0) for r in results]
        avg_score = sum(scores) / len(scores) if scores else 0.0

        return {
            "total_chunks": len(results),
            "total_characters": total_chars,
            "total_words": total_words,
            "sources": list(sources),
            "source_count": len(sources),
            "avg_score": avg_score,
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0,
        }

    def optimize_context(
            self,
            results: List[Dict[str, Any]],
            max_length: Optional[int] = None,
            remove_duplicates: bool = True,
            filter_low_relevance: bool = True,
            add_citations: bool = True,
            extract_key_sentences: bool = False,
    ) -> Dict[str, Any]:
        """
        Apply full context optimization pipeline.

        Parameters
        ----------
        results : List[Dict[str, Any]]
            Raw search results
        max_length : Optional[int]
            Maximum context length
        remove_duplicates : bool
            Remove duplicate chunks
        filter_low_relevance : bool
            Filter low-scoring chunks
        add_citations : bool
            Add citation markers
        extract_key_sentences : bool
            Extract key sentences only

        Returns
        -------
        Dict[str, Any]
            Optimized results and statistics
        """
        self.logger.info("=" * 70)
        self.logger.info("CONTEXT OPTIMIZATION")
        self.logger.info("=" * 70)

        original_count = len(results)
        optimized = results

        # Step 1: Filter by relevance
        if filter_low_relevance:
            optimized = self.filter_by_relevance(optimized)

        # Step 2: Remove duplicates
        if remove_duplicates:
            optimized = self.remove_duplicates(optimized)

        # Step 3: Extract key sentences (optional)
        if extract_key_sentences:
            optimized = self.extract_key_sentences(optimized)

        # Step 4: Compress to max length
        if max_length:
            optimized = self.compress_context(optimized, max_length)

        # Step 5: Add citations
        if add_citations:
            optimized = self.add_citations(optimized, citation_style="numbered")

        # Generate summary
        summary = self.create_context_summary(optimized)

        self.logger.info(f"Original chunks: {original_count}")
        self.logger.info(f"Optimized chunks: {summary['total_chunks']}")
        self.logger.info(f"Total characters: {summary['total_characters']}")
        self.logger.info(f"Sources: {summary['source_count']}")
        self.logger.info("=" * 70)

        return {
            "optimized_results": optimized,
            "summary": summary,
            "original_count": original_count,
            "optimization_ratio": summary['total_chunks'] / original_count if original_count > 0 else 0,
        }


__all__ = ["ContextOptimizer"]
