"""
chroma_store.py

ChromaDB vector store for RAG pipeline.
Handles storage, retrieval, and management of embeddings with metadata.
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


class ChromaVectorStore:
    """
    ChromaDB vector store with deduplication and metadata support.

    Features:
    - Persistent storage
    - Automatic deduplication
    - Metadata filtering
    - Batch operations
    - Query support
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

        # Initialize ChromaDB client
        self.logger.info(f"Initializing ChromaDB at: {self.persist_dir}")

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )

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


__all__ = ["ChromaVectorStore"]

# """
# chroma_store.py
#
# ChromaDB vector store for RAG pipeline.
# Handles storage, retrieval, and management of embeddings with metadata.
#
# FIXED: Added singleton pattern to prevent "instance already exists" error
# """
#
# from __future__ import annotations
# import importlib
# import sys, os, logging, threading
# from pathlib import Path
# from typing import List, Dict, Any, Optional
# from time import time
#
# # SingleTon
#
# # ---------- Optional torch (safe import) ----------
# try:
#     import torch
#
#     _TORCH_AVAILABLE = True
# except Exception:
#     torch = None  # type: ignore
#     _TORCH_AVAILABLE = False
#
# # ------------ Optional psutil --------------------
# try:
#     import psutil  # optional but helpful
# except Exception:
#     psutil = None
#
# # ========== Streamlit must come after stdlib imports ==========
# import streamlit as st
#
# # ──────────────────────────────────────────────────────────
# # 1) MUST be the first Streamlit call
# # ──────────────────────────────────────────────────────────
# st.set_page_config(page_title="AdvanceRAG + ChromaDB", layout="wide")
#
# # ========== Log area for streaming logs ==========
# # 2) Only now create Streamlit placeholders/containers
# _log_area = st.empty()
#
# # ---------- Robust import path setup (MOVED UP) ----------
# _THIS_FILE = Path(__file__).resolve()
# _CANDIDATE_ROOTS = [
#     _THIS_FILE.parent,  # current dir
#     _THIS_FILE.parent.parent,  # parent dir
#     _THIS_FILE.parent / "src",  # ./src
#     _THIS_FILE.parent.parent / "src",  # ../src
# ]
# for _root in _CANDIDATE_ROOTS:
#     if (_root / "rag_pipeline").exists() and str(_root) not in sys.path:
#         sys.path.append(str(_root))
#         break
#
# # ======================== Pipeline Imports ==============================
# # Ensure project root is in Python path
# project_root = Path(__file__).parent.parent
# if str(project_root) not in sys.path:
#     sys.path.insert(0, str(project_root))
#
#
# # ========================= Your cached loader ===========================
# @st.cache_resource(show_spinner=False)
# def load_pipeline_class():
#     """Loads the pipeline class (cached to avoid reimporting)"""
#     from rag_pipeline.core.pipeline import AdvanceRAGPipeline
#     return AdvanceRAGPipeline
#
#
# def try_load_pipeline_class():
#     """Wrapper that catches import errors"""
#     try:
#         return load_pipeline_class(), None
#     except Exception as e:
#         return None, e
#
#
# # ===================== CRITICAL FIX: Cache Pipeline Instance =====================
# @st.cache_resource(show_spinner=False)
# def get_or_create_pipeline(
#         target_tokens: int,
#         overlap_tokens: int,
#         approx_chars_per_token: int,
#         embed_model_name: str,
#         embed_device: str,
#         embed_batch_size: int,
#         chroma_path: str,
#         sentences_per_chunk: int,
#         chunk_overlap: int,
#         _logger: logging.Logger = None,  # Note: prefix with _ to exclude from hash
# ):
#     """
#     Create or retrieve cached pipeline instance.
#
#     CRITICAL: This function is cached with @st.cache_resource, which means:
#     - Pipeline is created ONCE per unique set of parameters
#     - ChromaDB client is initialized ONCE
#     - Subsequent calls return the same instance
#     - This prevents the "instance already exists" error
#
#     Parameters with _ prefix are excluded from caching hash but still passed to function.
#     """
#     try:
#         PipelineClass, error = try_load_pipeline_class()
#         if error:
#             raise error
#
#         pipeline = PipelineClass(
#             target_tokens=target_tokens,
#             overlap_tokens=overlap_tokens,
#             approx_chars_per_token=approx_chars_per_token,
#             embed_model_name=embed_model_name,
#             embed_device=embed_device,
#             embed_batch_size=embed_batch_size,
#             use_chroma=True,
#             chroma_path=str(chroma_path),
#             logger=_logger,
#             n_process=1,  # Force single-threaded for Streamlit
#             batch_size=embed_batch_size,
#             skip_empty_pages=True,
#             skip_front_matter=True,
#             sentences_per_chunks=sentences_per_chunk,
#             chunk_overlap=chunk_overlap
#         )
#         return pipeline, None
#     except Exception as e:
#         return None, e
#
#
# # ================== Constants ============================
# DEFAULT_CHROMA_DIR = "data/vectorstores/chroma"
# DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"
#
#
# # ----------------------- Helper Functions -----------------------------
# def _get_total_cores() -> int:
#     if psutil and psutil.cpu_count():
#         return int(psutil.cpu_count(logical=True))
#     return os.cpu_count() or 2
#
#
# def _get_physical_cores(total_cores: int) -> int:
#     if psutil and psutil.cpu_count():
#         return int(psutil.cpu_count(logical=False) or max(1, total_cores // 2))
#     return max(1, total_cores // 2)
#
#
# def _get_mem_gb() -> float:
#     if psutil and hasattr(psutil, "virtual_memory"):
#         return psutil.virtual_memory().total / (1024 ** 3)
#     return 8.0
#
#
# def choose_safe_n_process(
#         requested: int,
#         total_cores: int | None = None,
#         hard_cap_small: int = 8,
#         hard_cap_large: int = 12,
#         reserve_gb: float | None = None,
# ) -> tuple[int, str | None]:
#     total = total_cores or _get_total_cores()
#     phys = _get_physical_cores(total)
#     mem_gb = _get_mem_gb()
#     is_windows = sys.platform.startswith("win")
#
#     if reserve_gb is None:
#         reserve_gb = 2.0 if mem_gb >= 12 else 1.0
#
#     est_gb_per_proc = 0.8
#     max_by_mem = max(1, int((mem_gb - reserve_gb) // est_gb_per_proc))
#     max_by_cores = max(1, total - 1)
#     hard_cap = hard_cap_small if total <= 16 else hard_cap_large
#     max_safe = min(max_by_mem, max_by_cores, hard_cap)
#
#     if is_windows:
#         max_safe = min(max_safe, phys)
#
#     max_safe = int(max(1, min(max_safe, total)))
#     effective = int(max(1, min(requested, max_safe)))
#
#     reason = None
#     if effective != requested:
#         reason = (f"Requested {requested}, but the safe maximum is {max_safe} given "
#                   f"{total} cores (~{phys} physical) and ~{mem_gb:.1f} GB RAM.")
#     return effective, reason
#
#
# class StreamlitHandler(logging.Handler):
#     """
#     Custom logging handler for Streamlit.
#
#     FIXED: UI updates no longer inside lock
#     """
#     _lock = threading.Lock()
#
#     def __init__(self, area, max_lines: int = 250):
#         super().__init__()
#         self.area = area
#         self.max_lines = max_lines
#         self._buf: list[str] = []
#
#     def emit(self, record: logging.LogRecord) -> None:
#         try:
#             msg = self.format(record)
#         except Exception:
#             try:
#                 msg = str(record.msg)
#             except Exception:
#                 msg = "<logging-format-error>"
#
#         # Build buffer inside lock
#         with self._lock:
#             self._buf.append(msg)
#             if len(self._buf) > self.max_lines:
#                 self._buf = self._buf[-self.max_lines:]
#             display_text = "\n".join(self._buf)
#
#         # Update UI outside lock to prevent deadlocks
#         try:
#             self.area.code(display_text)
#         except Exception:
#             pass  # Streamlit may be in invalid state
#
#
# def _setup_logger(name: str = "AdvanceRAG", level: int = logging.INFO) -> logging.Logger:
#     logger = logging.getLogger(name)
#     logger.setLevel(level)
#
#     def _has_streamlit_handler() -> bool:
#         return any(isinstance(h, StreamlitHandler) for h in logger.handlers)
#
#     if not _has_streamlit_handler():
#         sh = StreamlitHandler(_log_area, max_lines=250)
#         sh.setLevel(level)
#         sh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
#         logger.addHandler(sh)
#
#     if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, StreamlitHandler)
#                for h in logger.handlers):
#         ch = logging.StreamHandler()
#         ch.setLevel(level)
#         ch.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
#         logger.addHandler(ch)
#
#     return logger
#
#
# def list_pdfs(folder: str) -> List[Path]:
#     """
#     List all PDF files in a folder.
#
#     FIXED: Better validation
#     """
#     if not folder or not folder.strip():
#         return []
#
#     try:
#         p = Path(folder).expanduser().resolve()
#         if not p.exists() or not p.is_dir():
#             return []
#         # Handle both .pdf and .PDF
#         return sorted({*p.glob("*.pdf"), *p.glob("*.PDF")}, key=lambda x: x.name.lower())
#     except Exception:
#         return []
#
#
# LOGGER = _setup_logger()
#
# # ======================================================================
# # ================================== UI =================================
# # ======================================================================
#
# # ---------- Page header ----------
# st.title("📚 AdvanceRAG + ChromaDB")
# st.caption("Pick PDFs → embed → semantic search (Chroma persistent collection)")
# st.divider()
#
# # ========================================= SIDEBAR ================================================
# with st.sidebar:
#     st.header("⚙️ Settings")
#
#     st.markdown("**Embedding model being used :**")
#     st.code(DEFAULT_MODEL, language="text")
#
#     st.divider()
#
#     # Folder input
#     folder_path = st.text_input(
#         "📁 PDF Folder",
#         value="data",
#         help="Path to folder containing PDF files",
#         key="folder_input"
#     )
#
#     # List PDFs
#     pdf_files = list_pdfs(folder_path)
#     if not pdf_files:
#         st.warning(f"⚠️ No PDFs found in: {folder_path}")
#         selected_files = []
#     else:
#         st.success(f"✅ Found {len(pdf_files)} PDF(s)")
#         selected_files = st.multiselect(
#             "Select PDFs to process",
#             options=pdf_files,
#             default=pdf_files[:min(3, len(pdf_files))],
#             format_func=lambda x: x.name,
#             key="pdf_selector"
#         )
#
#     st.divider()
#
#     # Processing parameters
#     st.subheader("Processing Parameters")
#
#     n_process = st.slider(
#         "Number of processes",
#         min_value=1,
#         max_value=_get_total_cores(),
#         value=1,
#         help="Note: Multiprocessing disabled for Streamlit compatibility",
#         key="n_process_slider"
#     )
#
#     batch_size = st.slider(
#         "Batch size",
#         min_value=8,
#         max_value=128,
#         value=32,
#         step=8,
#         key="batch_size_slider"
#     )
#
#     sentences_per_chunk = st.slider(
#         "Sentences per chunk",
#         min_value=1,
#         max_value=20,
#         value=5,
#         help="Number of sentences to include in each chunk",
#         key="sentences_per_chunk_slider"
#     )
#
#     chunk_overlap = st.slider(
#         "Chunk overlap",
#         min_value=0,
#         max_value=5,
#         value=1,
#         help="Number of sentences to overlap between chunks",
#         key="chunk_overlap_slider"
#     )
#
# st.markdown("---")
#
# # ======================== MAIN SECTION ========================
# st.subheader("1) Select & Process PDFs")
#
# if not selected_files:
#     st.info("ℹ️ Please select PDF files from the sidebar to begin processing")
# else:
#     st.write(f"**Selected files ({len(selected_files)}):**")
#     for i, f in enumerate(selected_files, 1):
#         st.text(f"  {i}. {f.name}")
#
# st.markdown("---")
#
# # ======================== EMBEDDING PIPELINE ========================
# st.subheader("2) Run Embedding Pipeline")
#
# run_button = st.button(
#     "🚀 Process & Embed Selected PDFs",
#     use_container_width=True,
#     type="primary",
#     disabled=(len(selected_files) == 0),
#     key="run_pipeline_button"
# )
#
# if run_button:
#     if not selected_files:
#         st.error("❌ No files selected!")
#     else:
#         # Multiprocessing warning
#         if n_process > 1:
#             st.info(
#                 f"ℹ️ Note: Multiprocessing disabled for Streamlit compatibility. Using single-threaded processing instead.")
#             LOGGER.info(f"Overriding n_process={n_process} → 1 for Streamlit compatibility")
#
#         # Progress indicators
#         progress_bar = st.progress(0.0)
#         status_text = st.empty()
#
#
#         def update_progress(current: int, total: int, message: str = ""):
#             progress = current / total if total > 0 else 0.0
#             progress_bar.progress(progress)
#             status_text.text(f"Progress: {current}/{total} - {message}")
#
#
#         try:
#             # ============= CRITICAL FIX: Use cached pipeline =============
#             pipeline, error = get_or_create_pipeline(
#                 target_tokens=250,
#                 overlap_tokens=50,
#                 approx_chars_per_token=4,
#                 embed_model_name=DEFAULT_MODEL,
#                 embed_device="cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu",
#                 embed_batch_size=batch_size,
#                 chroma_path=DEFAULT_CHROMA_DIR,
#                 sentences_per_chunk=sentences_per_chunk,
#                 chunk_overlap=chunk_overlap,
#                 _logger=LOGGER,  # Prefix with _ to exclude from cache hash
#             )
#
#             if error:
#                 st.error(f"❌ Failed to initialize pipeline: {error}")
#                 LOGGER.error(f"Pipeline initialization failed: {error}", exc_info=True)
#             else:
#                 st.info("✅ Pipeline loaded from cache (ChromaDB already initialized)")
#
#                 # Run the pipeline
#                 stats = pipeline.run_text_to_embedding_pipeline(
#                     selected_files_path=selected_files,
#                     progress_callback=update_progress,
#                     skip_existing_in_chroma=True,
#                 )
#
#                 # Store results in session state
#                 st.session_state.pipeline_instance = pipeline
#                 st.session_state.processed_files = selected_files
#                 st.session_state.processing_stats = stats
#
#                 # Clear progress indicators
#                 progress_bar.empty()
#                 status_text.empty()
#
#                 if stats.get('success'):
#                     st.success(f"✅ Pipeline completed successfully!")
#                     st.json(stats)
#                 else:
#                     st.error(f"❌ Pipeline failed: {stats.get('error', 'Unknown error')}")
#
#         except Exception as e:
#             st.error(f"❌ Unexpected error: {str(e)}")
#             LOGGER.error(f"Pipeline execution failed: {e}", exc_info=True)
#
# st.markdown("***")
#
# # ===============================   Search Integration (CORRECTED) =====================================
# st.subheader("3) Search ChromaDB")
#
#
# # Add search_module import at the top of your file (after other imports)
# # from search_module import create_search_engine
#
# @st.cache_resource(show_spinner=False)
# def get_search_engine():
#     """
#     Load search engine independently from pipeline.
#     Creates its own console-only logger to avoid Streamlit caching issues.
#     """
#     try:
#         from rag_pipeline.search.search_module import create_search_engine
#         import logging
#
#         # Create a simple console-only logger (no Streamlit handlers)
#         console_logger = logging.getLogger("SearchEngine")
#         console_logger.setLevel(logging.INFO)
#
#         # Only add console handler if not already present
#         if not console_logger.handlers:
#             console_handler = logging.StreamHandler()
#             console_handler.setFormatter(
#                 logging.Formatter("%(levelname)s - %(message)s")
#             )
#             console_logger.addHandler(console_handler)
#
#         device = "cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
#
#         search_engine = create_search_engine(
#             chroma_path=DEFAULT_CHROMA_DIR,
#             collection_name="rag_documents",
#             embed_model_name=DEFAULT_MODEL,
#             device=device,
#             logger=console_logger  # Use console logger, not Streamlit logger
#         )
#         return search_engine, None
#     except Exception as e:
#         return None, e
#
#
# # Initialize search engine (independent of pipeline)
# search_engine, search_error = get_search_engine()
#
# if search_error:
#     st.error(f"❌ Failed to initialize search engine: {search_error}")
#     LOGGER.error(f"Search engine initialization failed: {search_error}", exc_info=True)
#
# # Search UI
# query_col1, query_col2 = st.columns([4, 1])
# with query_col1:
#     user_query = st.text_input(
#         "Your question",
#         placeholder="e.g., What does the paper say about cross-entropy vs MSE?",
#         key="search_query_input"
#     )
#     search_method = st.selectbox(
#         "Search Method",
#         ["dot_product", "hybrid", "bm25"],
#         help="dot_product: semantic similarity (fastest), hybrid: combines semantic + keyword, bm25: keyword-based",
#         key="search_method_select"
#     )
#
#     top_k = st.slider(
#         "Number of results",
#         min_value=1,
#         max_value=20,
#         value=5,
#         key="top_k_slider"
#     )
#
# with query_col2:
#     query_go = st.button("🔍 Search", use_container_width=True, type="primary")
#
# # |||||||||||||||||||||||||||||||||||||||||   QUERY SEARCH (CORRECTED)   ||||||||||||||||||||||||||||||||||||||||||
#
# if query_go:
#     # Validation
#     if not user_query or not user_query.strip():
#         st.warning("⚠️ Please enter a search query")
#     elif not search_engine:
#         st.error("❌ Search engine not initialized. Please check the error above.")
#     else:
#         # Check if ChromaDB has documents
#         try:
#             doc_count = search_engine.get_document_count()
#
#             if doc_count == 0:
#                 st.warning("⚠️ No documents in ChromaDB. Please process and embed documents first.")
#             else:
#                 st.info(f"📊 Searching through {doc_count:,} chunks in ChromaDB...")
#
#                 # Perform the search
#                 with st.spinner(f"🔎 Searching using {search_method} method..."):
#                     import time
#
#                     search_start = time.time()
#
#                     results = search_engine.search(
#                         query=user_query,
#                         method=search_method,
#                         top_k=top_k
#                     )
#
#                     search_time = time.time() - search_start
#
#                 # Display results
#                 if results:
#                     st.success(f"✅ Found {len(results)} results in {search_time:.2f}s")
#
#                     # Display each result
#                     for i, result in enumerate(results, 1):
#                         with st.expander(f"📄 Result {i} - Score: {result.get('score', 0):.4f}", expanded=(i == 1)):
#                             # Show the text
#                             st.markdown("**Text:**")
#                             st.write(result['text'])
#
#                             # Show metadata in columns
#                             st.markdown("**Metadata:**")
#                             meta = result.get('metadata', {})
#
#                             col1, col2, col3 = st.columns(3)
#                             with col1:
#                                 st.markdown(f"**Source:** {meta.get('source', 'N/A')}")
#                             with col2:
#                                 st.markdown(f"**Page:** {meta.get('page_number', 'N/A')}")
#                             with col3:
#                                 chunk_id = meta.get('chunk_id', 'N/A')
#                                 display_id = chunk_id[:8] + "..." if len(chunk_id) > 8 else chunk_id
#                                 st.markdown(f"**Chunk ID:** {display_id}")
#
#                             # Show scores if hybrid
#                             if search_method == "hybrid":
#                                 score_col1, score_col2, score_col3 = st.columns(3)
#                                 with score_col1:
#                                     st.metric("Hybrid Score", f"{result.get('score', 0):.4f}")
#                                 with score_col2:
#                                     st.metric("Semantic", f"{result.get('semantic_score', 0):.4f}")
#                                 with score_col3:
#                                     st.metric("BM25", f"{result.get('bm25_score', 0):.4f}")
#
#                             # Show raw metadata as JSON
#                             with st.expander("🔍 View Full Metadata"):
#                                 st.json(meta)
#                 else:
#                     st.warning("No results found. Try a different query or search method.")
#
#         except Exception as e:
#             st.error(f"❌ Search error: {str(e)}")
#             LOGGER.error(f"Search failed: {e}", exc_info=True)
#
# st.markdown("---")
#
# # Optional: Add search history
# if 'search_history' not in st.session_state:
#     st.session_state.search_history = []
#
# if query_go and user_query and results:
#     st.session_state.search_history.append({
#         'query': user_query,
#         'method': search_method,
#         'results_count': len(results),
#         'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
#     })
#
# # Show search history
# if st.session_state.search_history:
#     with st.expander("📜 Search History"):
#         for i, search in enumerate(reversed(st.session_state.search_history[-10:]), 1):
#             st.text(
#                 f"{i}. [{search['timestamp']}] \"{search['query']}\" - {search['method']} - {search['results_count']} results")
#
# # """
# # chroma_store.py
# #
# # ChromaDB vector store for RAG pipeline.
# # Handles storage, retrieval, and management of embeddings with metadata.
# # """
# #
# # from __future__ import annotations
# #
# # import logging
# # from typing import List, Dict, Any, Optional, Set
# # from pathlib import Path
# # import time
# #
# # import numpy as np
# #
# # try:
# #     import chromadb
# #     from chromadb.config import Settings
# #
# #     _CHROMA_AVAILABLE = True
# # except ImportError:
# #     _CHROMA_AVAILABLE = False
# #     chromadb = None
# #
# #
# # class ChromaVectorStore:
# #     """
# #     ChromaDB vector store with deduplication and metadata support.
# #
# #     Features:
# #     - Persistent storage
# #     - Automatic deduplication
# #     - Metadata filtering
# #     - Batch operations
# #     - Query support
# #     """
# #
# #     def __init__(
# #             self,
# #             persist_dir: str | Path,
# #             collection_name: str = "rag_documents",
# #             embedding_function: Optional[Any] = None,
# #             logger: Optional[logging.Logger] = None,
# #     ):
# #         """
# #         Initialize ChromaDB vector store.
# #
# #         Parameters
# #         ----------
# #         persist_dir : str | Path
# #             Directory for persistent storage
# #         collection_name : str
# #             Name of the collection
# #         embedding_function : Optional[Any]
# #             ChromaDB embedding function (None for pre-computed embeddings)
# #         logger : Optional[logging.Logger]
# #             Logger instance
# #         """
# #         if not _CHROMA_AVAILABLE:
# #             raise ImportError(
# #                 "chromadb is required. Install with: pip install chromadb"
# #             )
# #
# #         self.persist_dir = Path(persist_dir)
# #         self.collection_name = collection_name
# #         self.logger = logger or logging.getLogger(__name__)
# #
# #         # Create persist directory
# #         self.persist_dir.mkdir(parents=True, exist_ok=True)
# #
# #         # Initialize ChromaDB client
# #         self.logger.info(f"Initializing ChromaDB at: {self.persist_dir}")
# #
# #         self.client = chromadb.PersistentClient(
# #             path=str(self.persist_dir),
# #             settings=Settings(
# #                 anonymized_telemetry=False,
# #                 allow_reset=True,
# #             )
# #         )
# #
# #         # Get or create collection
# #         try:
# #             self.collection = self.client.get_collection(
# #                 name=collection_name,
# #                 embedding_function=embedding_function,
# #             )
# #             self.logger.info(f"✅ Loaded existing collection: {collection_name}")
# #         except Exception:
# #             self.collection = self.client.create_collection(
# #                 name=collection_name,
# #                 embedding_function=embedding_function,
# #                 metadata={"hnsw:space": "cosine"},
# #             )
# #             self.logger.info(f"✅ Created new collection: {collection_name}")
# #
# #         self.logger.info(f"   Total documents: {self.collection.count()}")
# #
# #     def add_chunks(
# #             self,
# #             chunks: List[Dict[str, Any]],
# #             embeddings: np.ndarray,
# #             id_field: str = "stable_chunk_id",
# #             skip_existing: bool = True,
# #     ) -> Dict[str, Any]:
# #         """
# #         Add chunks with embeddings to ChromaDB.
# #
# #         Parameters
# #         ----------
# #         chunks : List[Dict[str, Any]]
# #             Chunk dictionaries with metadata
# #         embeddings : np.ndarray
# #             Embeddings array, shape (len(chunks), embedding_dim)
# #         id_field : str
# #             Field to use as document ID (must be unique)
# #         skip_existing : bool
# #             Skip chunks that already exist in database
# #
# #         Returns
# #         -------
# #         Dict[str, Any]
# #             Statistics about the operation
# #         """
# #         if not chunks or embeddings.shape[0] == 0:
# #             self.logger.warning("No chunks to add")
# #             return {"added": 0, "skipped": 0}
# #
# #         if len(chunks) != embeddings.shape[0]:
# #             raise ValueError(
# #                 f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings"
# #             )
# #
# #         start_time = time.time()
# #
# #         # Prepare data for ChromaDB
# #         ids = []
# #         documents = []
# #         metadatas = []
# #         embeddings_list = []
# #
# #         # Fields to exclude from metadata
# #         exclude_fields = {"embedding", "embedding_model", "embedding_dim"}
# #
# #         for idx, chunk in enumerate(chunks):
# #             # Get ID
# #             chunk_id = chunk.get(id_field)
# #             if not chunk_id:
# #                 chunk_id = f"chunk_{idx}_{hash(chunk.get('chunk_text', ''))}"
# #                 self.logger.warning(f"Missing {id_field}, using generated ID: {chunk_id}")
# #
# #             ids.append(str(chunk_id))
# #
# #             # Get text
# #             text = chunk.get("chunk_text") or chunk.get("text", "")
# #             documents.append(text)
# #
# #             # Prepare metadata (ChromaDB only supports string, int, float, bool)
# #             metadata = {}
# #             for key, value in chunk.items():
# #                 if key not in exclude_fields and value is not None:
# #                     # Convert to ChromaDB-compatible types
# #                     if isinstance(value, (str, int, float, bool)):
# #                         metadata[key] = value
# #                     elif isinstance(value, (list, dict)):
# #                         # Convert complex types to string
# #                         metadata[key] = str(value)
# #                     else:
# #                         metadata[key] = str(value)
# #
# #             metadatas.append(metadata)
# #             embeddings_list.append(embeddings[idx].tolist())
# #
# #         # Check for existing IDs if requested
# #         existing_ids = set()
# #         if skip_existing:
# #             existing_ids = self.check_existing_ids(ids)
# #
# #         # Filter out existing
# #         ids_to_add = []
# #         docs_to_add = []
# #         meta_to_add = []
# #         emb_to_add = []
# #
# #         for i, chunk_id in enumerate(ids):
# #             if chunk_id not in existing_ids:
# #                 ids_to_add.append(chunk_id)
# #                 docs_to_add.append(documents[i])
# #                 meta_to_add.append(metadatas[i])
# #                 emb_to_add.append(embeddings_list[i])
# #
# #         skipped = len(ids) - len(ids_to_add)
# #
# #         # Add to ChromaDB
# #         added = 0
# #         if ids_to_add:
# #             try:
# #                 self.collection.add(
# #                     ids=ids_to_add,
# #                     documents=docs_to_add,
# #                     metadatas=meta_to_add,
# #                     embeddings=emb_to_add,
# #                 )
# #                 added = len(ids_to_add)
# #
# #                 elapsed = time.time() - start_time
# #                 self.logger.info(
# #                     f"✅ Added {added} chunks to ChromaDB in {elapsed:.2f}s"
# #                 )
# #                 if skipped > 0:
# #                     self.logger.info(f"   Skipped {skipped} existing chunks")
# #
# #             except Exception as e:
# #                 self.logger.error(f"Failed to add chunks to ChromaDB: {e}")
# #                 raise
# #
# #         return {
# #             "added": added,
# #             "skipped": skipped,
# #             "total_in_db": self.collection.count(),
# #         }
# #
# #     def check_existing_ids(self, ids: List[str]) -> Set[str]:
# #         """
# #         Check which IDs already exist in the collection.
# #
# #         Parameters
# #         ----------
# #         ids : List[str]
# #             List of IDs to check
# #
# #         Returns
# #         -------
# #         Set[str]
# #             Set of IDs that exist in the database
# #         """
# #         if not ids:
# #             return set()
# #
# #         try:
# #             # Query by IDs (ChromaDB returns None for non-existent IDs)
# #             result = self.collection.get(ids=ids, include=[])
# #             return set(result['ids']) if result and 'ids' in result else set()
# #         except Exception as e:
# #             self.logger.warning(f"Error checking existing IDs: {e}")
# #             return set()
# #
# #     def query(
# #             self,
# #             query_embedding: np.ndarray | List[float],
# #             top_k: int = 5,
# #             where: Optional[Dict[str, Any]] = None,
# #             where_document: Optional[Dict[str, str]] = None,
# #     ) -> Dict[str, Any]:
# #         """
# #         Query the vector store with an embedding.
# #
# #         Parameters
# #         ----------
# #         query_embedding : np.ndarray | List[float]
# #             Query embedding vector
# #         top_k : int
# #             Number of results to return
# #         where : Optional[Dict[str, Any]]
# #             Metadata filter (e.g., {"file_name": "doc.pdf"})
# #         where_document : Optional[Dict[str, str]]
# #             Document content filter (e.g., {"$contains": "keyword"})
# #
# #         Returns
# #         -------
# #         Dict[str, Any]
# #             Query results with ids, documents, metadatas, distances
# #         """
# #         # Convert numpy array to list if needed
# #         if isinstance(query_embedding, np.ndarray):
# #             query_embedding = query_embedding.tolist()
# #
# #         try:
# #             results = self.collection.query(
# #                 query_embeddings=[query_embedding],
# #                 n_results=top_k,
# #                 where=where,
# #                 where_document=where_document,
# #                 include=["documents", "metadatas", "distances"],
# #             )
# #
# #             # Flatten results (ChromaDB returns lists of lists)
# #             return {
# #                 "ids": results["ids"][0] if results["ids"] else [],
# #                 "documents": results["documents"][0] if results["documents"] else [],
# #                 "metadatas": results["metadatas"][0] if results["metadatas"] else [],
# #                 "distances": results["distances"][0] if results["distances"] else [],
# #             }
# #
# #         except Exception as e:
# #             self.logger.error(f"Query failed: {e}")
# #             raise
# #
# #     def delete_by_ids(self, ids: List[str]) -> int:
# #         """
# #         Delete documents by IDs.
# #
# #         Parameters
# #         ----------
# #         ids : List[str]
# #             Document IDs to delete
# #
# #         Returns
# #         -------
# #         int
# #             Number of documents deleted
# #         """
# #         if not ids:
# #             return 0
# #
# #         try:
# #             self.collection.delete(ids=ids)
# #             self.logger.info(f"Deleted {len(ids)} documents")
# #             return len(ids)
# #         except Exception as e:
# #             self.logger.error(f"Failed to delete documents: {e}")
# #             raise
# #
# #     def delete_by_metadata(self, where: Dict[str, Any]) -> int:
# #         """
# #         Delete documents matching metadata filter.
# #
# #         Parameters
# #         ----------
# #         where : Dict[str, Any]
# #             Metadata filter (e.g., {"file_name": "old_doc.pdf"})
# #
# #         Returns
# #         -------
# #         int
# #             Number of documents deleted
# #         """
# #         try:
# #             # Get IDs matching filter
# #             results = self.collection.get(where=where, include=[])
# #             ids = results.get("ids", [])
# #
# #             if ids:
# #                 self.collection.delete(ids=ids)
# #                 self.logger.info(f"Deleted {len(ids)} documents matching filter")
# #                 return len(ids)
# #             else:
# #                 self.logger.info("No documents matched filter")
# #                 return 0
# #
# #         except Exception as e:
# #             self.logger.error(f"Failed to delete by metadata: {e}")
# #             raise
# #
# #     def count(self) -> int:
# #         """
# #         Get total number of documents in collection.
# #
# #         Returns
# #         -------
# #         int
# #             Document count
# #         """
# #         return self.collection.count()
# #
# #     def get_by_ids(
# #             self,
# #             ids: List[str],
# #             include: Optional[List[str]] = None,
# #     ) -> Dict[str, Any]:
# #         """
# #         Retrieve documents by IDs.
# #
# #         Parameters
# #         ----------
# #         ids : List[str]
# #             Document IDs to retrieve
# #         include : Optional[List[str]]
# #             Fields to include: ["documents", "metadatas", "embeddings"]
# #
# #         Returns
# #         -------
# #         Dict[str, Any]
# #             Retrieved documents
# #         """
# #         if include is None:
# #             include = ["documents", "metadatas"]
# #
# #         try:
# #             return self.collection.get(ids=ids, include=include)
# #         except Exception as e:
# #             self.logger.error(f"Failed to get documents: {e}")
# #             raise
# #
# #     def reset(self):
# #         """Delete all documents from the collection."""
# #         try:
# #             self.client.delete_collection(name=self.collection_name)
# #             self.collection = self.client.create_collection(
# #                 name=self.collection_name,
# #                 metadata={"hnsw:space": "cosine"},
# #             )
# #             self.logger.info(f"✅ Reset collection: {self.collection_name}")
# #         except Exception as e:
# #             self.logger.error(f"Failed to reset collection: {e}")
# #             raise
# #
# #     def get_stats(self) -> Dict[str, Any]:
# #         """
# #         Get statistics about the collection.
# #
# #         Returns
# #         -------
# #         Dict[str, Any]
# #             Collection statistics
# #         """
# #         return {
# #             "collection_name": self.collection_name,
# #             "total_documents": self.count(),
# #             "persist_dir": str(self.persist_dir),
# #         }
# #
# #
# # __all__ = ["ChromaVectorStore"]