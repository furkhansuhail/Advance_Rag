"""
chroma_store.py

ChromaDB vector store for RAG pipeline.
Handles storage, retrieval, and management of embeddings with metadata.

FIXED: Added singleton pattern to prevent "instance already exists" error
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional, Set
from pathlib import Path
import time

import numpy as np

try:
    import chromadb
    from chromadb.config import Settings

    _CHROMA_AVAILABLE = True
except ImportError:
    _CHROMA_AVAILABLE = False
    chromadb = None


# =================== SINGLETON CLIENT MANAGER ===================
class ChromaClientManager:
    """
    Singleton manager for ChromaDB clients to prevent multiple instances.

    This prevents the "An instance of Chroma already exists" error by ensuring
    only one client per path is created globally.
    """
    _instances: Dict[str, Any] = {}

    @classmethod
    def get_client(
            cls,
            persist_dir: Path,
            settings: Optional[Settings] = None
    ) -> Any:
        """
        Get or create a ChromaDB client for the given path.

        Parameters
        ----------
        persist_dir : Path
            Directory for persistent storage
        settings : Optional[Settings]
            ChromaDB settings

        Returns
        -------
        chromadb.PersistentClient
            The client instance
        """
        path_key = str(persist_dir.resolve())

        if path_key not in cls._instances:
            if settings is None:
                settings = Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )

            cls._instances[path_key] = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=settings
            )

        return cls._instances[path_key]

    @classmethod
    def clear_cache(cls):
        """Clear all cached clients (use with caution)."""
        cls._instances.clear()


class ChromaVectorStore:
    """
    ChromaDB vector store with deduplication and metadata support.

    Features:
    - Persistent storage
    - Automatic deduplication
    - Metadata filtering
    - Batch operations
    - Query support
    - Singleton client management (prevents multiple instance errors)
    """

    def __init__(
            self,
            persist_dir: str | Path,
            collection_name: str = "rag_documents",
            embedding_function: Optional[Any] = None,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize ChromaDB vector store.

        Parameters
        ----------
        persist_dir : str | Path
            Directory for persistent storage
        collection_name : str
            Name of the collection
        embedding_function : Optional[Any]
            ChromaDB embedding function (None for pre-computed embeddings)
        logger : Optional[logging.Logger]
            Logger instance
        """
        if not _CHROMA_AVAILABLE:
            raise ImportError(
                "chromadb is required. Install with: pip install chromadb"
            )

        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.logger = logger or logging.getLogger(__name__)

        # Create persist directory
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client using singleton manager
        self.logger.info(f"Initializing ChromaDB at: {self.persist_dir}")

        # =================== CRITICAL FIX ===================
        # Use singleton manager instead of creating client directly
        self.client = ChromaClientManager.get_client(
            persist_dir=self.persist_dir,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )
        # ====================================================

        # Get or create collection
        try:
            self.collection = self.client.get_collection(
                name=collection_name,
                embedding_function=embedding_function,
            )
            self.logger.info(f"✅ Loaded existing collection: {collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                embedding_function=embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            self.logger.info(f"✅ Created new collection: {collection_name}")

        self.logger.info(f"   Total documents: {self.collection.count()}")

    def add_chunks(
            self,
            chunks: List[Dict[str, Any]],
            embeddings: np.ndarray,
            id_field: str = "stable_chunk_id",
            skip_existing: bool = True,
    ) -> Dict[str, Any]:
        """
        Add chunks with embeddings to ChromaDB.

        Parameters
        ----------
        chunks : List[Dict[str, Any]]
            Chunk dictionaries with metadata
        embeddings : np.ndarray
            Embeddings array, shape (len(chunks), embedding_dim)
        id_field : str
            Field to use as document ID (must be unique)
        skip_existing : bool
            Skip chunks that already exist in database

        Returns
        -------
        Dict[str, Any]
            Statistics about the operation
        """
        if not chunks or embeddings.shape[0] == 0:
            self.logger.warning("No chunks to add")
            return {"added": 0, "skipped": 0}

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings"
            )

        start_time = time.time()

        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embeddings_list = []

        # Fields to exclude from metadata
        exclude_fields = {"embedding", "embedding_model", "embedding_dim"}

        for idx, chunk in enumerate(chunks):
            # Get ID
            chunk_id = chunk.get(id_field)
            if not chunk_id:
                chunk_id = f"chunk_{idx}_{hash(chunk.get('chunk_text', ''))}"
                self.logger.warning(f"Missing {id_field}, using generated ID: {chunk_id}")

            ids.append(str(chunk_id))

            # Get text
            text = chunk.get("chunk_text") or chunk.get("text", "")
            documents.append(text)

            # Prepare metadata (ChromaDB only supports string, int, float, bool)
            metadata = {}
            for key, value in chunk.items():
                if key not in exclude_fields and value is not None:
                    # Convert to ChromaDB-compatible types
                    if isinstance(value, (str, int, float, bool)):
                        metadata[key] = value
                    elif isinstance(value, (list, dict)):
                        # Convert complex types to string
                        metadata[key] = str(value)
                    else:
                        metadata[key] = str(value)

            metadatas.append(metadata)
            embeddings_list.append(embeddings[idx].tolist())

        # Check for existing IDs if requested
        existing_ids = set()
        if skip_existing:
            existing_ids = self.check_existing_ids(ids)

        # Filter out existing
        ids_to_add = []
        docs_to_add = []
        meta_to_add = []
        emb_to_add = []

        for i, chunk_id in enumerate(ids):
            if chunk_id not in existing_ids:
                ids_to_add.append(chunk_id)
                docs_to_add.append(documents[i])
                meta_to_add.append(metadatas[i])
                emb_to_add.append(embeddings_list[i])

        skipped = len(ids) - len(ids_to_add)

        # Add to ChromaDB
        added = 0
        if ids_to_add:
            try:
                self.collection.add(
                    ids=ids_to_add,
                    documents=docs_to_add,
                    metadatas=meta_to_add,
                    embeddings=emb_to_add,
                )
                added = len(ids_to_add)

                elapsed = time.time() - start_time
                self.logger.info(
                    f"✅ Added {added} chunks to ChromaDB in {elapsed:.2f}s"
                )
                if skipped > 0:
                    self.logger.info(f"   Skipped {skipped} existing chunks")

            except Exception as e:
                self.logger.error(f"Failed to add chunks to ChromaDB: {e}")
                raise

        return {
            "added": added,
            "skipped": skipped,
            "total_in_db": self.collection.count(),
        }

    def check_existing_ids(self, ids: List[str]) -> Set[str]:
        """
        Check which IDs already exist in the collection.

        Parameters
        ----------
        ids : List[str]
            List of IDs to check

        Returns
        -------
        Set[str]
            Set of IDs that exist in the database
        """
        if not ids:
            return set()

        try:
            # Query by IDs (ChromaDB returns None for non-existent IDs)
            result = self.collection.get(ids=ids, include=[])
            return set(result['ids']) if result and 'ids' in result else set()
        except Exception as e:
            self.logger.warning(f"Error checking existing IDs: {e}")
            return set()

    def query(
            self,
            query_embedding: np.ndarray | List[float],
            top_k: int = 5,
            where: Optional[Dict[str, Any]] = None,
            where_document: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Query the vector store with an embedding.

        Parameters
        ----------
        query_embedding : np.ndarray | List[float]
            Query embedding vector
        top_k : int
            Number of results to return
        where : Optional[Dict[str, Any]]
            Metadata filter (e.g., {"file_name": "doc.pdf"})
        where_document : Optional[Dict[str, str]]
            Document content filter (e.g., {"$contains": "keyword"})

        Returns
        -------
        Dict[str, Any]
            Query results with ids, documents, metadatas, distances
        """
        # Convert numpy array to list if needed
        if isinstance(query_embedding, np.ndarray):
            query_embedding = query_embedding.tolist()

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where,
                where_document=where_document,
                include=["documents", "metadatas", "distances"],
            )

            # Flatten results (ChromaDB returns lists of lists)
            return {
                "ids": results["ids"][0] if results["ids"] else [],
                "documents": results["documents"][0] if results["documents"] else [],
                "metadatas": results["metadatas"][0] if results["metadatas"] else [],
                "distances": results["distances"][0] if results["distances"] else [],
            }

        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            raise

    def delete_by_ids(self, ids: List[str]) -> int:
        """
        Delete documents by IDs.

        Parameters
        ----------
        ids : List[str]
            Document IDs to delete

        Returns
        -------
        int
            Number of documents deleted
        """
        if not ids:
            return 0

        try:
            self.collection.delete(ids=ids)
            self.logger.info(f"Deleted {len(ids)} documents")
            return len(ids)
        except Exception as e:
            self.logger.error(f"Failed to delete documents: {e}")
            raise

    def delete_by_metadata(self, where: Dict[str, Any]) -> int:
        """
        Delete documents matching metadata filter.

        Parameters
        ----------
        where : Dict[str, Any]
            Metadata filter (e.g., {"file_name": "old_doc.pdf"})

        Returns
        -------
        int
            Number of documents deleted
        """
        try:
            # Get IDs matching filter
            results = self.collection.get(where=where, include=[])
            ids = results.get("ids", [])

            if ids:
                self.collection.delete(ids=ids)
                self.logger.info(f"Deleted {len(ids)} documents matching filter")
                return len(ids)
            else:
                self.logger.info("No documents matched filter")
                return 0

        except Exception as e:
            self.logger.error(f"Failed to delete by metadata: {e}")
            raise

    def count(self) -> int:
        """
        Get total number of documents in collection.

        Returns
        -------
        int
            Document count
        """
        return self.collection.count()

    def get_by_ids(
            self,
            ids: List[str],
            include: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve documents by IDs.

        Parameters
        ----------
        ids : List[str]
            Document IDs to retrieve
        include : Optional[List[str]]
            Fields to include: ["documents", "metadatas", "embeddings"]

        Returns
        -------
        Dict[str, Any]
            Retrieved documents
        """
        if include is None:
            include = ["documents", "metadatas"]

        try:
            return self.collection.get(ids=ids, include=include)
        except Exception as e:
            self.logger.error(f"Failed to get documents: {e}")
            raise

    def reset(self):
        """Delete all documents from the collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.logger.info(f"✅ Reset collection: {self.collection_name}")
        except Exception as e:
            self.logger.error(f"Failed to reset collection: {e}")
            raise

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the collection.

        Returns
        -------
        Dict[str, Any]
            Collection statistics
        """
        return {
            "collection_name": self.collection_name,
            "total_documents": self.count(),
            "persist_dir": str(self.persist_dir),
        }


__all__ = ["ChromaVectorStore", "ChromaClientManager"]

# """
# chroma_store.py
#
# ChromaDB vector store for RAG pipeline.
# Handles storage, retrieval, and management of embeddings with metadata.
# """
#
# from __future__ import annotations
#
# import logging
# from typing import List, Dict, Any, Optional, Set
# from pathlib import Path
# import time
#
# import numpy as np
#
# try:
#     import chromadb
#     from chromadb.config import Settings
#
#     _CHROMA_AVAILABLE = True
# except ImportError:
#     _CHROMA_AVAILABLE = False
#     chromadb = None
#
#
# class ChromaVectorStore:
#     """
#     ChromaDB vector store with deduplication and metadata support.
#
#     Features:
#     - Persistent storage
#     - Automatic deduplication
#     - Metadata filtering
#     - Batch operations
#     - Query support
#     """
#
#     def __init__(
#             self,
#             persist_dir: str | Path,
#             collection_name: str = "rag_documents",
#             embedding_function: Optional[Any] = None,
#             logger: Optional[logging.Logger] = None,
#     ):
#         """
#         Initialize ChromaDB vector store.
#
#         Parameters
#         ----------
#         persist_dir : str | Path
#             Directory for persistent storage
#         collection_name : str
#             Name of the collection
#         embedding_function : Optional[Any]
#             ChromaDB embedding function (None for pre-computed embeddings)
#         logger : Optional[logging.Logger]
#             Logger instance
#         """
#         if not _CHROMA_AVAILABLE:
#             raise ImportError(
#                 "chromadb is required. Install with: pip install chromadb"
#             )
#
#         self.persist_dir = Path(persist_dir)
#         self.collection_name = collection_name
#         self.logger = logger or logging.getLogger(__name__)
#
#         # Create persist directory
#         self.persist_dir.mkdir(parents=True, exist_ok=True)
#
#         # Initialize ChromaDB client
#         self.logger.info(f"Initializing ChromaDB at: {self.persist_dir}")
#
#         self.client = chromadb.PersistentClient(
#             path=str(self.persist_dir),
#             settings=Settings(
#                 anonymized_telemetry=False,
#                 allow_reset=True,
#             )
#         )
#
#         # Get or create collection
#         try:
#             self.collection = self.client.get_collection(
#                 name=collection_name,
#                 embedding_function=embedding_function,
#             )
#             self.logger.info(f"✅ Loaded existing collection: {collection_name}")
#         except Exception:
#             self.collection = self.client.create_collection(
#                 name=collection_name,
#                 embedding_function=embedding_function,
#                 metadata={"hnsw:space": "cosine"},
#             )
#             self.logger.info(f"✅ Created new collection: {collection_name}")
#
#         self.logger.info(f"   Total documents: {self.collection.count()}")
#
#     def add_chunks(
#             self,
#             chunks: List[Dict[str, Any]],
#             embeddings: np.ndarray,
#             id_field: str = "stable_chunk_id",
#             skip_existing: bool = True,
#     ) -> Dict[str, Any]:
#         """
#         Add chunks with embeddings to ChromaDB.
#
#         Parameters
#         ----------
#         chunks : List[Dict[str, Any]]
#             Chunk dictionaries with metadata
#         embeddings : np.ndarray
#             Embeddings array, shape (len(chunks), embedding_dim)
#         id_field : str
#             Field to use as document ID (must be unique)
#         skip_existing : bool
#             Skip chunks that already exist in database
#
#         Returns
#         -------
#         Dict[str, Any]
#             Statistics about the operation
#         """
#         if not chunks or embeddings.shape[0] == 0:
#             self.logger.warning("No chunks to add")
#             return {"added": 0, "skipped": 0}
#
#         if len(chunks) != embeddings.shape[0]:
#             raise ValueError(
#                 f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings"
#             )
#
#         start_time = time.time()
#
#         # Prepare data for ChromaDB
#         ids = []
#         documents = []
#         metadatas = []
#         embeddings_list = []
#
#         # Fields to exclude from metadata
#         exclude_fields = {"embedding", "embedding_model", "embedding_dim"}
#
#         for idx, chunk in enumerate(chunks):
#             # Get ID
#             chunk_id = chunk.get(id_field)
#             if not chunk_id:
#                 chunk_id = f"chunk_{idx}_{hash(chunk.get('chunk_text', ''))}"
#                 self.logger.warning(f"Missing {id_field}, using generated ID: {chunk_id}")
#
#             ids.append(str(chunk_id))
#
#             # Get text
#             text = chunk.get("chunk_text") or chunk.get("text", "")
#             documents.append(text)
#
#             # Prepare metadata (ChromaDB only supports string, int, float, bool)
#             metadata = {}
#             for key, value in chunk.items():
#                 if key not in exclude_fields and value is not None:
#                     # Convert to ChromaDB-compatible types
#                     if isinstance(value, (str, int, float, bool)):
#                         metadata[key] = value
#                     elif isinstance(value, (list, dict)):
#                         # Convert complex types to string
#                         metadata[key] = str(value)
#                     else:
#                         metadata[key] = str(value)
#
#             metadatas.append(metadata)
#             embeddings_list.append(embeddings[idx].tolist())
#
#         # Check for existing IDs if requested
#         existing_ids = set()
#         if skip_existing:
#             existing_ids = self.check_existing_ids(ids)
#
#         # Filter out existing
#         ids_to_add = []
#         docs_to_add = []
#         meta_to_add = []
#         emb_to_add = []
#
#         for i, chunk_id in enumerate(ids):
#             if chunk_id not in existing_ids:
#                 ids_to_add.append(chunk_id)
#                 docs_to_add.append(documents[i])
#                 meta_to_add.append(metadatas[i])
#                 emb_to_add.append(embeddings_list[i])
#
#         skipped = len(ids) - len(ids_to_add)
#
#         # Add to ChromaDB
#         added = 0
#         if ids_to_add:
#             try:
#                 self.collection.add(
#                     ids=ids_to_add,
#                     documents=docs_to_add,
#                     metadatas=meta_to_add,
#                     embeddings=emb_to_add,
#                 )
#                 added = len(ids_to_add)
#
#                 elapsed = time.time() - start_time
#                 self.logger.info(
#                     f"✅ Added {added} chunks to ChromaDB in {elapsed:.2f}s"
#                 )
#                 if skipped > 0:
#                     self.logger.info(f"   Skipped {skipped} existing chunks")
#
#             except Exception as e:
#                 self.logger.error(f"Failed to add chunks to ChromaDB: {e}")
#                 raise
#
#         return {
#             "added": added,
#             "skipped": skipped,
#             "total_in_db": self.collection.count(),
#         }
#
#     def check_existing_ids(self, ids: List[str]) -> Set[str]:
#         """
#         Check which IDs already exist in the collection.
#
#         Parameters
#         ----------
#         ids : List[str]
#             List of IDs to check
#
#         Returns
#         -------
#         Set[str]
#             Set of IDs that exist in the database
#         """
#         if not ids:
#             return set()
#
#         try:
#             # Query by IDs (ChromaDB returns None for non-existent IDs)
#             result = self.collection.get(ids=ids, include=[])
#             return set(result['ids']) if result and 'ids' in result else set()
#         except Exception as e:
#             self.logger.warning(f"Error checking existing IDs: {e}")
#             return set()
#
#     def query(
#             self,
#             query_embedding: np.ndarray | List[float],
#             top_k: int = 5,
#             where: Optional[Dict[str, Any]] = None,
#             where_document: Optional[Dict[str, str]] = None,
#     ) -> Dict[str, Any]:
#         """
#         Query the vector store with an embedding.
#
#         Parameters
#         ----------
#         query_embedding : np.ndarray | List[float]
#             Query embedding vector
#         top_k : int
#             Number of results to return
#         where : Optional[Dict[str, Any]]
#             Metadata filter (e.g., {"file_name": "doc.pdf"})
#         where_document : Optional[Dict[str, str]]
#             Document content filter (e.g., {"$contains": "keyword"})
#
#         Returns
#         -------
#         Dict[str, Any]
#             Query results with ids, documents, metadatas, distances
#         """
#         # Convert numpy array to list if needed
#         if isinstance(query_embedding, np.ndarray):
#             query_embedding = query_embedding.tolist()
#
#         try:
#             results = self.collection.query(
#                 query_embeddings=[query_embedding],
#                 n_results=top_k,
#                 where=where,
#                 where_document=where_document,
#                 include=["documents", "metadatas", "distances"],
#             )
#
#             # Flatten results (ChromaDB returns lists of lists)
#             return {
#                 "ids": results["ids"][0] if results["ids"] else [],
#                 "documents": results["documents"][0] if results["documents"] else [],
#                 "metadatas": results["metadatas"][0] if results["metadatas"] else [],
#                 "distances": results["distances"][0] if results["distances"] else [],
#             }
#
#         except Exception as e:
#             self.logger.error(f"Query failed: {e}")
#             raise
#
#     def delete_by_ids(self, ids: List[str]) -> int:
#         """
#         Delete documents by IDs.
#
#         Parameters
#         ----------
#         ids : List[str]
#             Document IDs to delete
#
#         Returns
#         -------
#         int
#             Number of documents deleted
#         """
#         if not ids:
#             return 0
#
#         try:
#             self.collection.delete(ids=ids)
#             self.logger.info(f"Deleted {len(ids)} documents")
#             return len(ids)
#         except Exception as e:
#             self.logger.error(f"Failed to delete documents: {e}")
#             raise
#
#     def delete_by_metadata(self, where: Dict[str, Any]) -> int:
#         """
#         Delete documents matching metadata filter.
#
#         Parameters
#         ----------
#         where : Dict[str, Any]
#             Metadata filter (e.g., {"file_name": "old_doc.pdf"})
#
#         Returns
#         -------
#         int
#             Number of documents deleted
#         """
#         try:
#             # Get IDs matching filter
#             results = self.collection.get(where=where, include=[])
#             ids = results.get("ids", [])
#
#             if ids:
#                 self.collection.delete(ids=ids)
#                 self.logger.info(f"Deleted {len(ids)} documents matching filter")
#                 return len(ids)
#             else:
#                 self.logger.info("No documents matched filter")
#                 return 0
#
#         except Exception as e:
#             self.logger.error(f"Failed to delete by metadata: {e}")
#             raise
#
#     def count(self) -> int:
#         """
#         Get total number of documents in collection.
#
#         Returns
#         -------
#         int
#             Document count
#         """
#         return self.collection.count()
#
#     def get_by_ids(
#             self,
#             ids: List[str],
#             include: Optional[List[str]] = None,
#     ) -> Dict[str, Any]:
#         """
#         Retrieve documents by IDs.
#
#         Parameters
#         ----------
#         ids : List[str]
#             Document IDs to retrieve
#         include : Optional[List[str]]
#             Fields to include: ["documents", "metadatas", "embeddings"]
#
#         Returns
#         -------
#         Dict[str, Any]
#             Retrieved documents
#         """
#         if include is None:
#             include = ["documents", "metadatas"]
#
#         try:
#             return self.collection.get(ids=ids, include=include)
#         except Exception as e:
#             self.logger.error(f"Failed to get documents: {e}")
#             raise
#
#     def reset(self):
#         """Delete all documents from the collection."""
#         try:
#             self.client.delete_collection(name=self.collection_name)
#             self.collection = self.client.create_collection(
#                 name=self.collection_name,
#                 metadata={"hnsw:space": "cosine"},
#             )
#             self.logger.info(f"✅ Reset collection: {self.collection_name}")
#         except Exception as e:
#             self.logger.error(f"Failed to reset collection: {e}")
#             raise
#
#     def get_stats(self) -> Dict[str, Any]:
#         """
#         Get statistics about the collection.
#
#         Returns
#         -------
#         Dict[str, Any]
#             Collection statistics
#         """
#         return {
#             "collection_name": self.collection_name,
#             "total_documents": self.count(),
#             "persist_dir": str(self.persist_dir),
#         }
#
#
# __all__ = ["ChromaVectorStore"]