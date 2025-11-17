"""
query_optimizer.py

Advanced query optimization for RAG 2.0:
- Query rewriting and expansion
- HyDE (Hypothetical Document Embeddings)
- Query decomposition for complex questions
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional, Tuple
import re


class QueryOptimizer:
    """
    Optimizes queries for better retrieval in RAG 2.0.
    """

    def __init__(
            self,
            llm_client: Optional[Any] = None,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize query optimizer.

        Parameters
        ----------
        llm_client : Optional[Any]
            LLM client for query rewriting (e.g., OpenAI, Anthropic)
            If None, will use rule-based approaches
        logger : Optional[logging.Logger]
            Logger instance
        """
        self.llm_client = llm_client
        self.logger = logger or logging.getLogger(__name__)

    def expand_query(self, query: str) -> List[str]:
        """
        Expand query with synonyms and related terms.

        Parameters
        ----------
        query : str
            Original query

        Returns
        -------
        List[str]
            List of expanded queries including the original
        """
        # Simple rule-based expansion (can be enhanced with WordNet/embeddings)
        expansions = [query]

        # Add variations with common synonyms
        synonym_map = {
            "how": ["what is the method", "what is the process"],
            "why": ["what is the reason", "what causes"],
            "when": ["at what time", "what is the timeline"],
            "who": ["which person", "which entity"],
        }

        query_lower = query.lower()
        for key, synonyms in synonym_map.items():
            if query_lower.startswith(key):
                for synonym in synonyms:
                    expansions.append(query.replace(key, synonym, 1))

        return expansions

    def decompose_query(self, query: str, use_llm: bool = True) -> List[str]:
        """
        Decompose complex query into simpler sub-questions.

        Parameters
        ----------
        query : str
            Complex query
        use_llm : bool
            Whether to use LLM for decomposition

        Returns
        -------
        List[str]
            List of sub-questions
        """
        if use_llm and self.llm_client:
            return self._llm_decompose(query)
        else:
            return self._rule_based_decompose(query)

    def _rule_based_decompose(self, query: str) -> List[str]:
        """Rule-based query decomposition."""
        sub_queries = [query]

        # Split on conjunctions
        if " and " in query.lower():
            parts = re.split(r'\s+and\s+', query, flags=re.IGNORECASE)
            sub_queries.extend([p.strip() for p in parts if p.strip()])

        # Handle comparative questions
        if "compare" in query.lower() or "difference" in query.lower():
            # Extract entities to compare
            entities = self._extract_entities(query)
            if len(entities) >= 2:
                for entity in entities:
                    sub_queries.append(f"What is {entity}?")
                    sub_queries.append(f"Characteristics of {entity}")

        return list(set(sub_queries))  # Remove duplicates

    def _llm_decompose(self, query: str) -> List[str]:
        """LLM-based query decomposition."""
        prompt = f"""Break down this complex question into 2-4 simpler sub-questions that would help answer it.
Return only the sub-questions, one per line.

Question: {query}

Sub-questions:"""

        try:
            # This is a placeholder - implement based on your LLM client
            response = self._call_llm(prompt)
            sub_queries = [q.strip() for q in response.split('\n') if q.strip()]
            return [query] + sub_queries
        except Exception as e:
            self.logger.warning(f"LLM decomposition failed: {e}. Using rule-based.")
            return self._rule_based_decompose(query)

    def generate_hyde_document(self, query: str) -> str:
        """
        Generate hypothetical document using HyDE technique.

        Parameters
        ----------
        query : str
            Search query

        Returns
        -------
        str
            Hypothetical document that might answer the query
        """
        if self.llm_client:
            return self._llm_generate_hyde(query)
        else:
            # Simple rule-based HyDE
            return self._rule_based_hyde(query)

    def _rule_based_hyde(self, query: str) -> str:
        """
        Simple rule-based HyDE document generation.
        """
        # Convert question to statement form
        hyde_doc = query

        if query.lower().startswith("what is"):
            topic = query[8:].strip("?").strip()
            hyde_doc = f"{topic} is a concept that involves multiple aspects including definition, characteristics, and applications."

        elif query.lower().startswith("how to"):
            action = query[7:].strip("?").strip()
            hyde_doc = f"To {action}, you need to follow these steps: first, understand the requirements; second, prepare the necessary resources; third, execute the process carefully."

        elif query.lower().startswith("why"):
            topic = query[4:].strip("?").strip()
            hyde_doc = f"The reason for {topic} can be explained through several factors including historical context, scientific principles, and practical implications."

        return hyde_doc

    def _llm_generate_hyde(self, query: str) -> str:
        """LLM-based HyDE document generation."""
        prompt = f"""Write a brief, factual paragraph that would likely answer this question. 
Write as if you're an expert document on this topic.

Question: {query}

Expert answer:"""

        try:
            return self._call_llm(prompt)
        except Exception as e:
            self.logger.warning(f"LLM HyDE generation failed: {e}. Using rule-based.")
            return self._rule_based_hyde(query)

    def rewrite_query(self, query: str, context: Optional[str] = None) -> str:
        """
        Rewrite query for better retrieval.

        Parameters
        ----------
        query : str
            Original query
        context : Optional[str]
            Previous retrieval context

        Returns
        -------
        str
            Rewritten query
        """
        if self.llm_client and context:
            return self._llm_rewrite(query, context)
        else:
            return self._rule_based_rewrite(query)

    def _rule_based_rewrite(self, query: str) -> str:
        """Rule-based query rewriting."""
        # Remove filler words
        filler_words = ['please', 'could you', 'can you', 'i want to know', 'tell me']
        rewritten = query.lower()

        for filler in filler_words:
            rewritten = rewritten.replace(filler, '')

        rewritten = ' '.join(rewritten.split())  # Normalize whitespace
        return rewritten.strip()

    def _llm_rewrite(self, query: str, context: str) -> str:
        """LLM-based query rewriting with context."""
        prompt = f"""Given the search query and previous search results, rewrite the query to find missing information.

Original query: {query}

Previous results showed: {context[:500]}...

Rewritten query (focus on what's missing):"""

        try:
            return self._call_llm(prompt)
        except Exception as e:
            self.logger.warning(f"LLM rewrite failed: {e}. Using original.")
            return query

    def _call_llm(self, prompt: str) -> str:
        """
        Call LLM with prompt. Override this method based on your LLM client.

        Parameters
        ----------
        prompt : str
            Prompt for LLM

        Returns
        -------
        str
            LLM response
        """
        if not self.llm_client:
            raise ValueError("LLM client not configured")

        # Placeholder - implement based on your LLM
        # Example for OpenAI:
        # response = self.llm_client.chat.completions.create(
        #     model="gpt-4",
        #     messages=[{"role": "user", "content": prompt}]
        # )
        # return response.choices[0].message.content

        raise NotImplementedError("LLM client integration required")

    def _extract_entities(self, text: str) -> List[str]:
        """Simple entity extraction (can be enhanced with NER)."""
        # Extract capitalized phrases
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        return entities

    def optimize_query(
            self,
            query: str,
            strategy: str = "expand",
            context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Apply query optimization strategy.

        Parameters
        ----------
        query : str
            Original query
        strategy : str
            Strategy: 'expand', 'decompose', 'hyde', 'rewrite'
        context : Optional[str]
            Context for rewriting

        Returns
        -------
        Dict[str, Any]
            Optimization results with queries and metadata
        """
        self.logger.info(f"Optimizing query with strategy: {strategy}")

        result = {
            "original_query": query,
            "strategy": strategy,
            "optimized_queries": [],
            "hyde_document": None,
        }

        if strategy == "expand":
            result["optimized_queries"] = self.expand_query(query)

        elif strategy == "decompose":
            result["optimized_queries"] = self.decompose_query(query)

        elif strategy == "hyde":
            result["hyde_document"] = self.generate_hyde_document(query)
            result["optimized_queries"] = [result["hyde_document"]]

        elif strategy == "rewrite":
            rewritten = self.rewrite_query(query, context)
            result["optimized_queries"] = [rewritten]

        elif strategy == "multi":
            # Combine multiple strategies
            expanded = self.expand_query(query)
            decomposed = self.decompose_query(query)
            result["optimized_queries"] = list(set(expanded + decomposed))

        else:
            self.logger.warning(f"Unknown strategy: {strategy}")
            result["optimized_queries"] = [query]

        self.logger.info(f"Generated {len(result['optimized_queries'])} optimized queries")
        return result


__all__ = ["QueryOptimizer"]
