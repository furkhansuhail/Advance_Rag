"""
search_module_v2.py

Enhanced Search Module for RAG 2.0 - with embedding support for MMR and advanced features
FIXED: Now uses centralized ChromaDB client to prevent singleton conflicts
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
from sentence_transformers import SentenceTransformer
import numpy as np

# Import centralized client manager
from Chroma.chroma_client import get_chroma_collection


class EnhancedSearchEngine:
    """
    Enhanced search engine with embedding support for RAG 2.0.
    Extends the original StandaloneSearchEngine with additional capabilities.
    """

    def __init__(
            self,
            chroma_path: str = "data/vectorstores/chroma",
            collection_name: str = "rag_documents",
            embed_model_name: str = "BAAI/bge-large-en-v1.5",
            device: Optional[str] = None,
            logger: Optional[logging.Logger] = None
    ):
        """
        Initialize enhanced search engine.

        Args:
            chroma_path: Path to ChromaDB storage
            collection_name: Name of the collection
            embed_model_name: Embedding model to use for queries
            device: Device for embeddings ('cuda', 'cpu', or None for auto)
            logger: Optional logger
        """
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.logger = logger or self._get_default_logger()

        # Use centralized client manager - this prevents singleton conflicts
        self.collection = get_chroma_collection(
            chroma_path=self.chroma_path,
            collection_name=self.collection_name,
            create_if_missing=True,
            logger=self.logger
        )

        # Initialize embedding model for query encoding
        self.embed_model = SentenceTransformer(embed_model_name, device=device)
        self.logger.info(f"✅ Loaded embedding model: {embed_model_name}")

    def _get_default_logger(self):
        """Create a default logger."""
        logger = logging.getLogger(self.__class__.__name__)
        if not logger.handlers:
            logger.setLevel(logging.INFO)
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    def get_document_count(self) -> int:
        """Get the total number of documents in ChromaDB."""
        try:
            return self.collection.count()
        except Exception as e:
            self.logger.error(f"Error getting document count: {e}")
            return 0

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode query to embedding vector.

        Args:
            query: Query text

        Returns:
            Query embedding vector
        """
        return self.embed_model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def search_semantic(
            self,
            query: str,
            top_k: int = 5,
            filter_metadata: Optional[Dict[str, Any]] = None,
            return_embeddings: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic search using embedding similarity.

        Args:
            query: Search query text
            top_k: Number of results to return
            filter_metadata: Optional metadata filters
            return_embeddings: Include embeddings in results (for MMR)

        Returns:
            List of search results with metadata
        """
        try:
            # Encode the query
            query_embedding = self.encode_query(query)

            # Search ChromaDB
            include_fields = ["documents", "metadatas", "distances"]
            if return_embeddings:
                include_fields.append("embeddings")

            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=filter_metadata,
                include=include_fields
            )

            # Format results
            formatted_results = []
            for i in range(len(results['ids'][0])):
                result = {
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'score': 1 - results['distances'][0][i]  # Convert distance to similarity
                }

                if return_embeddings and 'embeddings' in results:
                    result['embedding'] = results['embeddings'][0][i]

                formatted_results.append(result)

            return formatted_results

        except Exception as e:
            self.logger.error(f"Semantic search failed: {e}", exc_info=True)
            return []

    def search_bm25(
            self,
            query: str,
            top_k: int = 5,
            filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Perform BM25 keyword-based search.

        Note: This is a simplified implementation using Jaccard similarity.
        For production BM25, consider using rank-bm25 library.
        """
        try:
            # Get all documents
            all_docs = self.collection.get(
                where=filter_metadata,
                include=["documents", "metadatas"]
            )

            if not all_docs['documents']:
                return []

            # Simple keyword matching (can be replaced with proper BM25)
            query_terms = set(query.lower().split())
            scores = []

            for i, doc in enumerate(all_docs['documents']):
                doc_terms = set(doc.lower().split())
                # Simple Jaccard similarity as proxy for BM25
                intersection = query_terms & doc_terms
                union = query_terms | doc_terms
                score = len(intersection) / len(union) if union else 0
                scores.append((score, i))

            # Sort by score and take top_k
            scores.sort(reverse=True, key=lambda x: x[0])
            top_indices = [idx for _, idx in scores[:top_k]]

            # Format results
            formatted_results = []
            for rank, idx in enumerate(top_indices):
                score = scores[rank][0]
                if score > 0:  # Only include results with some match
                    formatted_results.append({
                        'id': all_docs['ids'][idx],
                        'text': all_docs['documents'][idx],
                        'metadata': all_docs['metadatas'][idx],
                        'score': score
                    })

            return formatted_results

        except Exception as e:
            self.logger.error(f"BM25 search failed: {e}", exc_info=True)
            return []

    def search_hybrid(
            self,
            query: str,
            top_k: int = 5,
            semantic_weight: float = 0.7,
            filter_metadata: Optional[Dict[str, Any]] = None,
            return_embeddings: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining semantic and keyword-based approaches.

        Args:
            query: Search query
            top_k: Number of results
            semantic_weight: Weight for semantic vs keyword (0-1)
            filter_metadata: Optional filters
            return_embeddings: Include embeddings for downstream processing
        """
        try:
            # Get both types of results
            semantic_results = self.search_semantic(
                query,
                top_k * 2,
                filter_metadata,
                return_embeddings=return_embeddings
            )
            bm25_results = self.search_bm25(query, top_k * 2, filter_metadata)

            # Combine scores
            combined_scores = {}

            for result in semantic_results:
                doc_id = result['id']
                combined_scores[doc_id] = {
                    'semantic_score': result['score'],
                    'bm25_score': 0,
                    'text': result['text'],
                    'metadata': result['metadata']
                }
                if 'embedding' in result:
                    combined_scores[doc_id]['embedding'] = result['embedding']

            for result in bm25_results:
                doc_id = result['id']
                if doc_id in combined_scores:
                    combined_scores[doc_id]['bm25_score'] = result['score']
                else:
                    combined_scores[doc_id] = {
                        'semantic_score': 0,
                        'bm25_score': result['score'],
                        'text': result['text'],
                        'metadata': result['metadata']
                    }

            # Calculate hybrid scores
            for doc_id in combined_scores:
                semantic = combined_scores[doc_id]['semantic_score']
                bm25 = combined_scores[doc_id]['bm25_score']
                combined_scores[doc_id]['hybrid_score'] = (
                        semantic_weight * semantic + (1 - semantic_weight) * bm25
                )
                combined_scores[doc_id]['score'] = combined_scores[doc_id]['hybrid_score']

            # Sort and format
            sorted_results = sorted(
                combined_scores.items(),
                key=lambda x: x[1]['hybrid_score'],
                reverse=True
            )[:top_k]

            formatted_results = []
            for doc_id, scores in sorted_results:
                result = {
                    'id': doc_id,
                    'text': scores['text'],
                    'metadata': scores['metadata'],
                    'score': scores['hybrid_score'],
                    'semantic_score': scores['semantic_score'],
                    'bm25_score': scores['bm25_score']
                }
                if 'embedding' in scores:
                    result['embedding'] = scores['embedding']
                formatted_results.append(result)

            return formatted_results

        except Exception as e:
            self.logger.error(f"Hybrid search failed: {e}", exc_info=True)
            return []

    def search(
            self,
            query: str,
            method: str = "semantic",
            top_k: int = 5,
            filter_metadata: Optional[Dict[str, Any]] = None,
            return_embeddings: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Unified search interface.

        Args:
            query: Search query
            method: 'semantic', 'bm25', or 'hybrid'
            top_k: Number of results
            filter_metadata: Optional filters
            return_embeddings: Include embeddings (needed for MMR)
        """
        if method == "semantic" or method == "dot_product":
            return self.search_semantic(query, top_k, filter_metadata, return_embeddings)
        elif method == "bm25":
            return self.search_bm25(query, top_k, filter_metadata)
        elif method == "hybrid":
            return self.search_hybrid(
                query, top_k,
                filter_metadata=filter_metadata,
                return_embeddings=return_embeddings
            )
        else:
            self.logger.warning(f"Unknown method '{method}', defaulting to semantic")
            return self.search_semantic(query, top_k, filter_metadata, return_embeddings)


# Factory function
def create_enhanced_search_engine(
        chroma_path: str = "data/vectorstores/chroma",
        collection_name: str = "rag_documents",
        embed_model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        logger: Optional[logging.Logger] = None
) -> EnhancedSearchEngine:
    """Factory function to create an enhanced search engine."""
    return EnhancedSearchEngine(
        chroma_path=chroma_path,
        collection_name=collection_name,
        embed_model_name=embed_model_name,
        device=device,
        logger=logger
    )

# """
# search_module_v2.py
#
# Enhanced Search Module for RAG 2.0 - with embedding support for MMR and advanced features
# FIXED: Now uses centralized ChromaDB client to prevent singleton conflicts
# """
#
# from typing import List, Dict, Any, Optional
# from pathlib import Path
# import logging
# from sentence_transformers import SentenceTransformer
# import numpy as np
#
# # Import centralized client manager
# from Chroma.chroma_client import get_chroma_collection
#
#
# class EnhancedSearchEngine:
#     """
#     Enhanced search engine with embedding support for RAG 2.0.
#     Extends the original StandaloneSearchEngine with additional capabilities.
#     """
#
#     def __init__(
#             self,
#             chroma_path: str = "data/vectorstores/chroma",
#             collection_name: str = "rag_documents",
#             embed_model_name: str = "BAAI/bge-large-en-v1.5",
#             device: Optional[str] = None,
#             logger: Optional[logging.Logger] = None
#     ):
#         """
#         Initialize enhanced search engine.
#
#         Args:
#             chroma_path: Path to ChromaDB storage
#             collection_name: Name of the collection
#             embed_model_name: Embedding model to use for queries
#             device: Device for embeddings ('cuda', 'cpu', or None for auto)
#             logger: Optional logger
#         """
#         self.chroma_path = Path(chroma_path)
#         self.collection_name = collection_name
#         self.logger = logger or self._get_default_logger()
#
#         # Use centralized client manager - this prevents singleton conflicts
#         self.collection = get_chroma_collection(
#             chroma_path=self.chroma_path,
#             collection_name=self.collection_name,
#             create_if_missing=True,
#             logger=self.logger
#         )
#
#         # Initialize embedding model for query encoding
#         self.embed_model = SentenceTransformer(embed_model_name, device=device)
#         self.logger.info(f"✅ Loaded embedding model: {embed_model_name}")
#
#     def _get_default_logger(self):
#         """Create a default logger."""
#         logger = logging.getLogger(self.__class__.__name__)
#         if not logger.handlers:
#             logger.setLevel(logging.INFO)
#             handler = logging.StreamHandler()
#             formatter = logging.Formatter("%(levelname)s - %(message)s")
#             handler.setFormatter(formatter)
#             logger.addHandler(handler)
#         return logger
#
#     def get_document_count(self) -> int:
#         """Get the total number of documents in ChromaDB."""
#         try:
#             return self.collection.count()
#         except Exception as e:
#             self.logger.error(f"Error getting document count: {e}")
#             return 0
#
#     def encode_query(self, query: str) -> np.ndarray:
#         """
#         Encode query to embedding vector.
#
#         Args:
#             query: Query text
#
#         Returns:
#             Query embedding vector
#         """
#         return self.embed_model.encode(
#             query,
#             normalize_embeddings=True,
#             convert_to_numpy=True
#         )
#
#     def search_semantic(
#             self,
#             query: str,
#             top_k: int = 5,
#             filter_metadata: Optional[Dict[str, Any]] = None,
#             return_embeddings: bool = False,
#     ) -> List[Dict[str, Any]]:
#         """
#         Perform semantic search using embedding similarity.
#
#         Args:
#             query: Search query text
#             top_k: Number of results to return
#             filter_metadata: Optional metadata filters
#             return_embeddings: Include embeddings in results (for MMR)
#
#         Returns:
#             List of search results with metadata
#         """
#         try:
#             # Encode the query
#             query_embedding = self.encode_query(query)
#
#             # Search ChromaDB
#             include_fields = ["documents", "metadatas", "distances"]
#             if return_embeddings:
#                 include_fields.append("embeddings")
#
#             results = self.collection.query(
#                 query_embeddings=[query_embedding.tolist()],
#                 n_results=top_k,
#                 where=filter_metadata,
#                 include=include_fields
#             )
#
#             # Format results
#             formatted_results = []
#             for i in range(len(results['ids'][0])):
#                 result = {
#                     'id': results['ids'][0][i],
#                     'text': results['documents'][0][i],
#                     'metadata': results['metadatas'][0][i],
#                     'distance': results['distances'][0][i],
#                     'score': 1 - results['distances'][0][i]  # Convert distance to similarity
#                 }
#
#                 if return_embeddings and 'embeddings' in results:
#                     result['embedding'] = results['embeddings'][0][i]
#
#                 formatted_results.append(result)
#
#             return formatted_results
#
#         except Exception as e:
#             self.logger.error(f"Semantic search failed: {e}", exc_info=True)
#             return []
#
#     def search_bm25(
#             self,
#             query: str,
#             top_k: int = 5,
#             filter_metadata: Optional[Dict[str, Any]] = None
#     ) -> List[Dict[str, Any]]:
#         """
#         Perform BM25 keyword-based search.
#
#         Note: This is a simplified implementation using Jaccard similarity.
#         For production BM25, consider using rank-bm25 library.
#         """
#         try:
#             # Get all documents
#             all_docs = self.collection.get(
#                 where=filter_metadata,
#                 include=["documents", "metadatas"]
#             )
#
#             if not all_docs['documents']:
#                 return []
#
#             # Simple keyword matching (can be replaced with proper BM25)
#             query_terms = set(query.lower().split())
#             scores = []
#
#             for i, doc in enumerate(all_docs['documents']):
#                 doc_terms = set(doc.lower().split())
#                 # Simple Jaccard similarity as proxy for BM25
#                 intersection = query_terms & doc_terms
#                 union = query_terms | doc_terms
#                 score = len(intersection) / len(union) if union else 0
#                 scores.append((score, i))
#
#             # Sort by score and take top_k
#             scores.sort(reverse=True, key=lambda x: x[0])
#             top_indices = [idx for _, idx in scores[:top_k]]
#
#             # Format results
#             formatted_results = []
#             for rank, idx in enumerate(top_indices):
#                 score = scores[rank][0]
#                 if score > 0:  # Only include results with some match
#                     formatted_results.append({
#                         'id': all_docs['ids'][idx],
#                         'text': all_docs['documents'][idx],
#                         'metadata': all_docs['metadatas'][idx],
#                         'score': score
#                     })
#
#             return formatted_results
#
#         except Exception as e:
#             self.logger.error(f"BM25 search failed: {e}", exc_info=True)
#             return []
#
#     def search_hybrid(
#             self,
#             query: str,
#             top_k: int = 5,
#             semantic_weight: float = 0.7,
#             filter_metadata: Optional[Dict[str, Any]] = None,
#             return_embeddings: bool = False,
#     ) -> List[Dict[str, Any]]:
#         """
#         Hybrid search combining semantic and keyword-based approaches.
#
#         Args:
#             query: Search query
#             top_k: Number of results
#             semantic_weight: Weight for semantic vs keyword (0-1)
#             filter_metadata: Optional filters
#             return_embeddings: Include embeddings for downstream processing
#         """
#         try:
#             # Get both types of results
#             semantic_results = self.search_semantic(
#                 query,
#                 top_k * 2,
#                 filter_metadata,
#                 return_embeddings=return_embeddings
#             )
#             bm25_results = self.search_bm25(query, top_k * 2, filter_metadata)
#
#             # Combine scores
#             combined_scores = {}
#
#             for result in semantic_results:
#                 doc_id = result['id']
#                 combined_scores[doc_id] = {
#                     'semantic_score': result['score'],
#                     'bm25_score': 0,
#                     'text': result['text'],
#                     'metadata': result['metadata']
#                 }
#                 if 'embedding' in result:
#                     combined_scores[doc_id]['embedding'] = result['embedding']
#
#             for result in bm25_results:
#                 doc_id = result['id']
#                 if doc_id in combined_scores:
#                     combined_scores[doc_id]['bm25_score'] = result['score']
#                 else:
#                     combined_scores[doc_id] = {
#                         'semantic_score': 0,
#                         'bm25_score': result['score'],
#                         'text': result['text'],
#                         'metadata': result['metadata']
#                     }
#
#             # Calculate hybrid scores
#             for doc_id in combined_scores:
#                 semantic = combined_scores[doc_id]['semantic_score']
#                 bm25 = combined_scores[doc_id]['bm25_score']
#                 combined_scores[doc_id]['hybrid_score'] = (
#                         semantic_weight * semantic + (1 - semantic_weight) * bm25
#                 )
#                 combined_scores[doc_id]['score'] = combined_scores[doc_id]['hybrid_score']
#
#             # Sort and format
#             sorted_results = sorted(
#                 combined_scores.items(),
#                 key=lambda x: x[1]['hybrid_score'],
#                 reverse=True
#             )[:top_k]
#
#             formatted_results = []
#             for doc_id, scores in sorted_results:
#                 result = {
#                     'id': doc_id,
#                     'text': scores['text'],
#                     'metadata': scores['metadata'],
#                     'score': scores['hybrid_score'],
#                     'semantic_score': scores['semantic_score'],
#                     'bm25_score': scores['bm25_score']
#                 }
#                 if 'embedding' in scores:
#                     result['embedding'] = scores['embedding']
#                 formatted_results.append(result)
#
#             return formatted_results
#
#         except Exception as e:
#             self.logger.error(f"Hybrid search failed: {e}", exc_info=True)
#             return []
#
#     def search(
#             self,
#             query: str,
#             method: str = "semantic",
#             top_k: int = 5,
#             filter_metadata: Optional[Dict[str, Any]] = None,
#             return_embeddings: bool = False,
#     ) -> List[Dict[str, Any]]:
#         """
#         Unified search interface.
#
#         Args:
#             query: Search query
#             method: 'semantic', 'bm25', or 'hybrid'
#             top_k: Number of results
#             filter_metadata: Optional filters
#             return_embeddings: Include embeddings (needed for MMR)
#         """
#         if method == "semantic" or method == "dot_product":
#             return self.search_semantic(query, top_k, filter_metadata, return_embeddings)
#         elif method == "bm25":
#             return self.search_bm25(query, top_k, filter_metadata)
#         elif method == "hybrid":
#             return self.search_hybrid(
#                 query, top_k,
#                 filter_metadata=filter_metadata,
#                 return_embeddings=return_embeddings
#             )
#         else:
#             self.logger.warning(f"Unknown method '{method}', defaulting to semantic")
#             return self.search_semantic(query, top_k, filter_metadata, return_embeddings)
#
#
# # Factory function
# def create_enhanced_search_engine(
#         chroma_path: str = "data/vectorstores/chroma",
#         collection_name: str = "rag_documents",
#         embed_model_name: str = "BAAI/bge-large-en-v1.5",
#         device: Optional[str] = None,
#         logger: Optional[logging.Logger] = None
# ) -> EnhancedSearchEngine:
#     """Factory function to create an enhanced search engine."""
#     return EnhancedSearchEngine(
#         chroma_path=chroma_path,
#         collection_name=collection_name,
#         embed_model_name=embed_model_name,
#         device=device,
#         logger=logger
#     )
#
#
# # """
# # search_module_v2.py
# #
# # Enhanced Search Module for RAG 2.0 - with embedding support for MMR and advanced features
# # """
# #
# # from typing import List, Dict, Any, Optional
# # from pathlib import Path
# # import logging
# # import chromadb
# # from sentence_transformers import SentenceTransformer
# # import numpy as np
# #
# #
# # class EnhancedSearchEngine:
# #     """
# #     Enhanced search engine with embedding support for RAG 2.0.
# #     Extends the original StandaloneSearchEngine with additional capabilities.
# #     """
# #
# #     def __init__(
# #             self,
# #             chroma_path: str = "data/vectorstores/chroma",
# #             collection_name: str = "rag_documents",
# #             embed_model_name: str = "BAAI/bge-large-en-v1.5",
# #             device: Optional[str] = None,
# #             logger: Optional[logging.Logger] = None
# #     ):
# #         """
# #         Initialize enhanced search engine.
# #
# #         Args:
# #             chroma_path: Path to ChromaDB storage
# #             collection_name: Name of the collection
# #             embed_model_name: Embedding model to use for queries
# #             device: Device for embeddings ('cuda', 'cpu', or None for auto)
# #             logger: Optional logger
# #         """
# #         self.chroma_path = Path(chroma_path)
# #         self.collection_name = collection_name
# #         self.logger = logger or self._get_default_logger()
# #
# #         # Initialize ChromaDB client
# #         self.client = chromadb.PersistentClient(path=str(self.chroma_path))
# #
# #         try:
# #             self.collection = self.client.get_collection(name=self.collection_name)
# #             self.logger.info(f"✅ Connected to collection '{self.collection_name}'")
# #         except Exception as e:
# #             self.logger.warning(f"Collection '{self.collection_name}' not found. Creating new collection.")
# #             self.collection = self.client.create_collection(
# #                 name=self.collection_name,
# #                 metadata={"hnsw:space": "cosine"}
# #             )
# #
# #         # Initialize embedding model for query encoding
# #         self.embed_model = SentenceTransformer(embed_model_name, device=device)
# #         self.logger.info(f"✅ Loaded embedding model: {embed_model_name}")
# #
# #     def _get_default_logger(self):
# #         """Create a default logger."""
# #         logger = logging.getLogger(self.__class__.__name__)
# #         if not logger.handlers:
# #             logger.setLevel(logging.INFO)
# #             handler = logging.StreamHandler()
# #             formatter = logging.Formatter("%(levelname)s - %(message)s")
# #             handler.setFormatter(formatter)
# #             logger.addHandler(handler)
# #         return logger
# #
# #     def get_document_count(self) -> int:
# #         """Get the total number of documents in ChromaDB."""
# #         try:
# #             return self.collection.count()
# #         except Exception as e:
# #             self.logger.error(f"Error getting document count: {e}")
# #             return 0
# #
# #     def encode_query(self, query: str) -> np.ndarray:
# #         """
# #         Encode query to embedding vector.
# #
# #         Args:
# #             query: Query text
# #
# #         Returns:
# #             Query embedding vector
# #         """
# #         return self.embed_model.encode(
# #             query,
# #             normalize_embeddings=True,
# #             convert_to_numpy=True
# #         )
# #
# #     def search_semantic(
# #             self,
# #             query: str,
# #             top_k: int = 5,
# #             filter_metadata: Optional[Dict[str, Any]] = None,
# #             return_embeddings: bool = False,
# #     ) -> List[Dict[str, Any]]:
# #         """
# #         Perform semantic search using embedding similarity.
# #
# #         Args:
# #             query: Search query text
# #             top_k: Number of results to return
# #             filter_metadata: Optional metadata filters
# #             return_embeddings: Include embeddings in results (for MMR)
# #
# #         Returns:
# #             List of search results with metadata
# #         """
# #         try:
# #             # Encode the query
# #             query_embedding = self.encode_query(query)
# #
# #             # Search ChromaDB
# #             include_fields = ["documents", "metadatas", "distances"]
# #             if return_embeddings:
# #                 include_fields.append("embeddings")
# #
# #             results = self.collection.query(
# #                 query_embeddings=[query_embedding.tolist()],
# #                 n_results=top_k,
# #                 where=filter_metadata,
# #                 include=include_fields
# #             )
# #
# #             # Format results
# #             formatted_results = []
# #             for i in range(len(results['ids'][0])):
# #                 result = {
# #                     'id': results['ids'][0][i],
# #                     'text': results['documents'][0][i],
# #                     'metadata': results['metadatas'][0][i],
# #                     'distance': results['distances'][0][i],
# #                     'score': 1 - results['distances'][0][i]  # Convert distance to similarity
# #                 }
# #
# #                 if return_embeddings and 'embeddings' in results:
# #                     result['embedding'] = results['embeddings'][0][i]
# #
# #                 formatted_results.append(result)
# #
# #             return formatted_results
# #
# #         except Exception as e:
# #             self.logger.error(f"Semantic search failed: {e}", exc_info=True)
# #             return []
# #
# #     def search_bm25(
# #             self,
# #             query: str,
# #             top_k: int = 5,
# #             filter_metadata: Optional[Dict[str, Any]] = None
# #     ) -> List[Dict[str, Any]]:
# #         """
# #         Perform BM25 keyword-based search.
# #
# #         Note: This is a simplified implementation using Jaccard similarity.
# #         For production BM25, consider using rank-bm25 library.
# #         """
# #         try:
# #             # Get all documents
# #             all_docs = self.collection.get(
# #                 where=filter_metadata,
# #                 include=["documents", "metadatas"]
# #             )
# #
# #             if not all_docs['documents']:
# #                 return []
# #
# #             # Simple keyword matching (can be replaced with proper BM25)
# #             query_terms = set(query.lower().split())
# #             scores = []
# #
# #             for i, doc in enumerate(all_docs['documents']):
# #                 doc_terms = set(doc.lower().split())
# #                 # Simple Jaccard similarity as proxy for BM25
# #                 intersection = query_terms & doc_terms
# #                 union = query_terms | doc_terms
# #                 score = len(intersection) / len(union) if union else 0
# #                 scores.append((score, i))
# #
# #             # Sort by score and take top_k
# #             scores.sort(reverse=True, key=lambda x: x[0])
# #             top_indices = [idx for _, idx in scores[:top_k]]
# #
# #             # Format results
# #             formatted_results = []
# #             for rank, idx in enumerate(top_indices):
# #                 score = scores[rank][0]
# #                 if score > 0:  # Only include results with some match
# #                     formatted_results.append({
# #                         'id': all_docs['ids'][idx],
# #                         'text': all_docs['documents'][idx],
# #                         'metadata': all_docs['metadatas'][idx],
# #                         'score': score
# #                     })
# #
# #             return formatted_results
# #
# #         except Exception as e:
# #             self.logger.error(f"BM25 search failed: {e}", exc_info=True)
# #             return []
# #
# #     def search_hybrid(
# #             self,
# #             query: str,
# #             top_k: int = 5,
# #             semantic_weight: float = 0.7,
# #             filter_metadata: Optional[Dict[str, Any]] = None,
# #             return_embeddings: bool = False,
# #     ) -> List[Dict[str, Any]]:
# #         """
# #         Hybrid search combining semantic and keyword-based approaches.
# #
# #         Args:
# #             query: Search query
# #             top_k: Number of results
# #             semantic_weight: Weight for semantic vs keyword (0-1)
# #             filter_metadata: Optional filters
# #             return_embeddings: Include embeddings for downstream processing
# #         """
# #         try:
# #             # Get both types of results
# #             semantic_results = self.search_semantic(
# #                 query,
# #                 top_k * 2,
# #                 filter_metadata,
# #                 return_embeddings=return_embeddings
# #             )
# #             bm25_results = self.search_bm25(query, top_k * 2, filter_metadata)
# #
# #             # Combine scores
# #             combined_scores = {}
# #
# #             for result in semantic_results:
# #                 doc_id = result['id']
# #                 combined_scores[doc_id] = {
# #                     'semantic_score': result['score'],
# #                     'bm25_score': 0,
# #                     'text': result['text'],
# #                     'metadata': result['metadata']
# #                 }
# #                 if 'embedding' in result:
# #                     combined_scores[doc_id]['embedding'] = result['embedding']
# #
# #             for result in bm25_results:
# #                 doc_id = result['id']
# #                 if doc_id in combined_scores:
# #                     combined_scores[doc_id]['bm25_score'] = result['score']
# #                 else:
# #                     combined_scores[doc_id] = {
# #                         'semantic_score': 0,
# #                         'bm25_score': result['score'],
# #                         'text': result['text'],
# #                         'metadata': result['metadata']
# #                     }
# #
# #             # Calculate hybrid scores
# #             for doc_id in combined_scores:
# #                 semantic = combined_scores[doc_id]['semantic_score']
# #                 bm25 = combined_scores[doc_id]['bm25_score']
# #                 combined_scores[doc_id]['hybrid_score'] = (
# #                         semantic_weight * semantic + (1 - semantic_weight) * bm25
# #                 )
# #                 combined_scores[doc_id]['score'] = combined_scores[doc_id]['hybrid_score']
# #
# #             # Sort and format
# #             sorted_results = sorted(
# #                 combined_scores.items(),
# #                 key=lambda x: x[1]['hybrid_score'],
# #                 reverse=True
# #             )[:top_k]
# #
# #             formatted_results = []
# #             for doc_id, scores in sorted_results:
# #                 result = {
# #                     'id': doc_id,
# #                     'text': scores['text'],
# #                     'metadata': scores['metadata'],
# #                     'score': scores['hybrid_score'],
# #                     'semantic_score': scores['semantic_score'],
# #                     'bm25_score': scores['bm25_score']
# #                 }
# #                 if 'embedding' in scores:
# #                     result['embedding'] = scores['embedding']
# #                 formatted_results.append(result)
# #
# #             return formatted_results
# #
# #         except Exception as e:
# #             self.logger.error(f"Hybrid search failed: {e}", exc_info=True)
# #             return []
# #
# #     def search(
# #             self,
# #             query: str,
# #             method: str = "semantic",
# #             top_k: int = 5,
# #             filter_metadata: Optional[Dict[str, Any]] = None,
# #             return_embeddings: bool = False,
# #     ) -> List[Dict[str, Any]]:
# #         """
# #         Unified search interface.
# #
# #         Args:
# #             query: Search query
# #             method: 'semantic', 'bm25', or 'hybrid'
# #             top_k: Number of results
# #             filter_metadata: Optional filters
# #             return_embeddings: Include embeddings (needed for MMR)
# #         """
# #         if method == "semantic" or method == "dot_product":
# #             return self.search_semantic(query, top_k, filter_metadata, return_embeddings)
# #         elif method == "bm25":
# #             return self.search_bm25(query, top_k, filter_metadata)
# #         elif method == "hybrid":
# #             return self.search_hybrid(
# #                 query, top_k,
# #                 filter_metadata=filter_metadata,
# #                 return_embeddings=return_embeddings
# #             )
# #         else:
# #             self.logger.warning(f"Unknown method '{method}', defaulting to semantic")
# #             return self.search_semantic(query, top_k, filter_metadata, return_embeddings)
# #
# #
# # # Factory function
# # def create_enhanced_search_engine(
# #         chroma_path: str = "data/vectorstores/chroma",
# #         collection_name: str = "rag_documents",
# #         embed_model_name: str = "BAAI/bge-large-en-v1.5",
# #         device: Optional[str] = None,
# #         logger: Optional[logging.Logger] = None
# # ) -> EnhancedSearchEngine:
# #     """Factory function to create an enhanced search engine."""
# #     return EnhancedSearchEngine(
# #         chroma_path=chroma_path,
# #         collection_name=collection_name,
# #         embed_model_name=embed_model_name,
# #         device=device,
# #         logger=logger
# #     )
