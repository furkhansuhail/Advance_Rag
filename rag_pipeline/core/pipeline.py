# pipeline_with_embeddings.py
"""
Updated pipeline.py with embedding generation integrated.
"""

import dataclasses
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
import random
import numpy as np
import math
import re
import pprint
import time

from blingfire import blingfire
from tqdm import tqdm
from readPDF.unpacking_Directory import unpackDirectory
from readPDF.reading_documents import read_pdf_files
from IsolatingSentences.Sentencizing import sentencize_pages_fast
from Chunking.token_chunker import chunk_pages_in_batches, chunk_by_sentence_count

from embeddings.embedding_handler import IntegratedEmbeddingPipeline
from embeddings.deduplications import analyze_duplicates, deduplicate_chunks_simple


class AdvanceRAGPipeline:

    def __init__(
            self,
            # Chunking parameters
            target_tokens: int = 250,
            overlap_tokens: int = 50,
            approx_chars_per_token: int = 4,

            # Embedding parameters
            embed_model_name: Optional[str] = "BAAI/bge-large-en-v1.5",
            embed_device: Optional[str] = None,
            embed_batch_size: int = 32,
            normalize_embeddings: bool = True,

            # ChromaDB parameters
            use_chroma: bool = True,
            chroma_path: str = "data/vectorstores/chroma",
            collection_name: str = "rag_documents",

            # Processing parameters
            n_process: Optional[int] = None,
            batch_size: Optional[int] = None,
            skip_empty_pages: bool = True,

            # Deduplication
            enable_deduplication: bool = True,

            # Logging
            logger: Optional[logging.Logger] = None,

            skip_front_matter: bool = True,
            sentences_per_chunks: Optional[int] = None,
            chunk_overlap: Optional[int] = None,
    ):

        # Chunking config
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.approx_chars_per_token = approx_chars_per_token

        # Embedding config
        self.embed_model_name = embed_model_name
        self.embed_device = embed_device
        self.embed_batch_size = embed_batch_size
        self.normalize_embeddings = normalize_embeddings

        # ChromaDB config
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.use_chroma = use_chroma

        # Logger
        self.logger = logger if logger else self._get_logger()

        # Processing config
        self.n_process = n_process if n_process else 1
        self.batch_size = batch_size if batch_size else 32
        self.skip_empty_pages = skip_empty_pages
        self.enable_deduplication = enable_deduplication

        # Pipeline data storage
        self.pdf_selections = None
        self.pages_and_text_list = None
        self.chunks = None
        self.deduplicated_chunks = None
        self.embedding_stats = None

        self.skip_front_matter = skip_front_matter
        self.sentences_per_chunks = sentences_per_chunks
        self.chunk_overlap = chunk_overlap

        # Initialize embedding pipeline
        self.embedding_pipeline = IntegratedEmbeddingPipeline(
            chroma_path=self.chroma_path,
            collection_name=self.collection_name,
            model_name=self.embed_model_name,
            batch_size=self.embed_batch_size,
            device=self.embed_device,
            normalize=self.normalize_embeddings,
            logger=self.logger,
        )

        self.logger.info("=" * 70)
        self.logger.info("COMPLETE RAG PIPELINE INITIALIZED")
        self.logger.info("=" * 70)
        self.logger.info(f"Chunking: {self.target_tokens} tokens (overlap: {self.overlap_tokens})")
        self.logger.info(f"Embedding: {self.embed_model_name}")
        self.logger.info(f"ChromaDB: {self.chroma_path}")
        self.logger.info(f"Collection: {self.collection_name}")
        self.logger.info(f"Deduplication: {'Enabled' if self.enable_deduplication else 'Disabled'}")
        self.logger.info("=" * 70)

    def _get_logger(self):
        """Create default logger."""
        logger = logging.getLogger(self.__class__.__name__)
        if not logger.handlers:
            logger.setLevel(logging.INFO)
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    def run_text_to_embedding_pipeline(self,
                                       selected_files_path: List[Path],
                                       progress_callback: Optional[callable] = None,
                                       generate_embeddings: bool = True,
                                       store_in_chromadb: bool = True,
                                       logger: Optional[logging.Logger] = None,
                                       skip_existing_in_chroma: bool = True,
                                       ):
        pipeline_start = time.time()

        logger = logger or self.logger
        stats = {
            'success': False,
            'total_files': 0,
            'total_pages': 0,
            'total_sentences': 0,
            'total_chunks': 0,
            'unique_chunks': 0,
            'duplicate_chunks': 0,
            'chunks_added_to_chroma': 0,
            'chunks_already_in_chroma': 0,
            'total_in_chroma': 0,
            'time_breakdown': {},
        }

        try:
            # ============================================================
            # STAGE 1: UNPACK & SELECT PDFs
            # ============================================================
            stage_start = time.time()
            logger.info("=" * 70)
            logger.info("STEP 1: Unpacking directory and selecting PDFs")
            logger.info("=" * 70)
            self.pdf_selections = unpackDirectory(selected_files_path=selected_files_path,
                                                  logger=self.logger)

            stats['total_files'] = len(self.pdf_selections)
            stats['time_breakdown']['stage1_unpack'] = time.time() - stage_start
            logger.info(f"Selected PDFs: {[p.name for p in self.pdf_selections]}")

            # ============================================================
            # STAGE 2: READ PDFs
            # ============================================================
            stage_start = time.time()
            logger.info("=" * 70)
            logger.info("STEP 2: Reading PDF files")
            logger.info("=" * 70)

            self.pages_and_text_List = read_pdf_files(self.pdf_selections,
                                                      approx_chars_per_token=self.approx_chars_per_token,
                                                      logger=logger
                                                      )
            stats['total_pages'] = len(self.pages_and_text_List)
            stats['time_breakdown']['stage2_read'] = time.time() - stage_start
            logger.info(f"Extracted {stats['total_pages']} pages")

            # ============================================================
            # STAGE 3: SENTENCIZE
            # ============================================================
            stage_start = time.time()
            logger.info("=" * 70)
            logger.info("STEP 3: Splitting text into sentences")
            logger.info("=" * 70)

            self.pages_and_text_List = sentencize_pages_fast(
                self.pages_and_text_List,
                logger=logger,
                backend='blingfire',
                n_process=self.n_process,
                batch_size=self.batch_size,
                progress=tqdm
            )

            stats['total_sentences'] = sum(
                len(page.get('sentences', [])) for page in self.pages_and_text_List
            )
            stats['time_breakdown']['stage3_sentencize'] = time.time() - stage_start
            logger.info(f"Extracted {stats['total_sentences']} sentences")

            # ============================================================
            # STAGE 4: CHUNKING
            # ============================================================
            stage_start = time.time()
            logger.info("=" * 70)
            logger.info("STEP 4: Chunking sentences into token-based chunks")
            logger.info("=" * 70)

            # Choose chunking strategy
            if self.sentences_per_chunks is not None:
                # Sentence-count based chunking (simpler, faster)
                logger.info(f"Using sentence-count chunking: {self.sentences_per_chunks} sentences/chunk")
                self.chunks = chunk_by_sentence_count(
                    pages_and_text_list=self.pages_and_text_List,
                    sentences_per_chunk=self.sentences_per_chunks,
                    chunk_overlap=self.chunk_overlap or 2,
                    logger=logger,
                    drop_text=True,
                    drop_sentences=True,
                )
            else:
                # Token-based chunking (more precise)
                logger.info(f"Using token-based chunking: {self.target_tokens} tokens/chunk")
                self.chunks = chunk_pages_in_batches(
                    pages_and_text_list=self.pages_and_text_List,
                    batch_size=self.batch_size,
                    target_tokens=self.target_tokens,
                    overlap_tokens=self.overlap_tokens,
                    approx_chars_per_token=self.approx_chars_per_token,
                    n_process=self.n_process,
                    logger=logger,
                    drop_text=True,
                    drop_sentences=True,
                    log_every_percent=10,
                    progress_callback=progress_callback
                )

            # # ==================== STEP 5: SAMPLE CHUNKS ====================
            # for i, chunk in enumerate(self.chunks[:2], 1):
            #     logger.info(f"\n--- Chunk {i} ---")
            #     logger.info(f"ID: {chunk.get('chunk_id')}")
            #     logger.info(f"Tokens: {chunk.get('chunk_token_count')}")
            #     logger.info(f"Sentences: {chunk.get('sentence_count')}")
            #     logger.info("Text:")
            #     logger.info(chunk.get("chunk_text", ""))
            #
            #     print(f"\n--- Chunk {i} ---")
            #     print(f"ID: {chunk.get('chunk_id')}")
            #     print(f"Tokens: {chunk.get('chunk_token_count')}")
            #     print(f"Sentences: {chunk.get('sentence_count')}")
            #     print(f"Text:\n{chunk.get('chunk_text', '')}")

            # ============================================================
            # STAGE 5: DEDUPLICATION (Optional)
            # ============================================================
            if self.enable_deduplication:
                stage_start = time.time()
                self.logger.info("\n" + "=" * 70)
                self.logger.info("STAGE 5: DEDUPLICATION")
                self.logger.info("=" * 70)

                # Analyze duplicates
                dedup_stats = analyze_duplicates(
                    self.chunks,
                    id_strategy="content_with_tokens",
                    logger=self.logger,
                )

                # Deduplicate
                self.deduplicated_chunks = deduplicate_chunks_simple(
                    self.chunks,
                    strategy="merge_metadata",
                    id_strategy="content_with_tokens",
                    logger=self.logger,
                )

                stats['unique_chunks'] = len(self.deduplicated_chunks)
                stats['duplicate_chunks'] = stats['total_chunks'] - stats['unique_chunks']
                stats['time_breakdown']['stage5_deduplication'] = time.time() - stage_start

                self.logger.info(
                    f"… Deduplicated: {stats['total_chunks']} â†’ {stats['unique_chunks']} "
                    f"(removed {stats['duplicate_chunks']} duplicates)"
                )

                # Use deduplicated chunks for embedding
                chunks_to_embed = self.deduplicated_chunks
            else:
                self.logger.info("\n STAGE 5: DEDUPLICATION SKIPPED")
                chunks_to_embed = self.chunks
                stats['unique_chunks'] = stats['total_chunks']

            # # ==================== STEP 5: SAMPLE CHUNKS ====================
            # for i, chunk in enumerate(chunks_to_embed[:2], 1):
            #     logger.info(f"\n--- Chunk {i} ---")
            #     logger.info(f"ID: {chunk.get('chunk_id')}")
            #     logger.info(f"Tokens: {chunk.get('chunk_token_count')}")
            #     logger.info(f"Sentences: {chunk.get('sentence_count')}")
            #     logger.info("Text:")
            #     logger.info(chunk.get("chunk_text", ""))
            #
            #     print(f"\n--- Chunk {i} ---")
            #     print(f"ID: {chunk.get('chunk_id')}")
            #     print(f"Tokens: {chunk.get('chunk_token_count')}")
            #     print(f"Sentences: {chunk.get('sentence_count')}")
            #     print(f"Text:\n{chunk.get('chunk_text', '')}")

            # ============================================================
            # STAGE 6: EMBEDDING & STORAGE
            # ============================================================
            if chunks_to_embed:
                stage_start = time.time()
                self.logger.info("\n" + "=" * 70)
                self.logger.info("STAGE 6: EMBEDDING GENERATION & CHROMADB STORAGE")
                self.logger.info("=" * 70)

                self.embedding_stats = self.embedding_pipeline.process_chunks(
                    chunks=chunks_to_embed,
                    skip_existing=skip_existing_in_chroma,
                    progress_callback=progress_callback,
                )

                stats['chunks_added_to_chroma'] = self.embedding_stats['added']
                stats['chunks_already_in_chroma'] = self.embedding_stats.get('already_in_db', 0)
                stats['total_in_chroma'] = self.embedding_stats.get('total_in_chroma', 0)
                stats['time_breakdown']['stage6_embed_store'] = time.time() - stage_start

            else:
                self.logger.info("No Chunks to Embed")

            # ============================================================
            # FINAL STATISTICS
            # ============================================================
            stats['success'] = True
            stats['total_time'] = time.time() - pipeline_start

            self.logger.info("\n" + "=" * 70)
            self.logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            self.logger.info("=" * 70)
            self.logger.info(f" Files processed:        {stats['total_files']}")
            self.logger.info(f" Pages extracted:        {stats['total_pages']}")
            self.logger.info(f" Sentences found:        {stats['total_sentences']}")
            self.logger.info(f" Chunks created:         {stats['total_chunks']}")
            if self.enable_deduplication:
                self.logger.info(f" Unique chunks:          {stats['unique_chunks']}")
                self.logger.info(f" Duplicates removed:     {stats['duplicate_chunks']}")
            self.logger.info(f" Added to ChromaDB:      {stats['chunks_added_to_chroma']}")
            self.logger.info(f" Already in ChromaDB:    {stats['chunks_already_in_chroma']}")
            self.logger.info(f" Total in ChromaDB:      {stats['total_in_chroma']}")
            self.logger.info(f" Total time:            {stats['total_time']:.2f}s")
            self.logger.info("=" * 70)

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            stats['success'] = False
            stats['error'] = str(e)

        return stats

    # ========== RAG 2.0 INTEGRATION METHODS (NEW) ==========
    def initialize_rag2_search(
            self,
            use_rag2: bool = False,
            device: Optional[str] = None,
            max_iterations: int = 3,
            min_confidence_threshold: float = 0.7,
    ):
        """
        Initialize RAG 2.0 search system.

        Parameters
        ----------
        use_rag2 : bool
            Whether to use RAG 2.0 agentic search
        device : Optional[str]
            Device for embeddings and re-ranking ('cuda', 'cpu', or None)
        max_iterations : int
            Maximum retrieval iterations
        min_confidence_threshold : float
            Minimum confidence to stop iterating
        """
        if not use_rag2:
            self.logger.info("Using RAG 1.0 (traditional search)")
            self.rag2_enabled = False
            return

        try:
            from rag2 import (
                AgenticRAG,
                EnhancedSearchEngine,
                QueryOptimizer,
                ResultReranker,
                ContextOptimizer
            )

            self.logger.info("=" * 70)
            self.logger.info("INITIALIZING RAG 2.0 SYSTEM")
            self.logger.info("=" * 70)

            # Determine device
            if device is None:
                device = self.embed_device or "cpu"

            # Initialize enhanced search engine
            self.rag2_search_engine = EnhancedSearchEngine(
                chroma_path=str(self.chroma_path),
                collection_name=self.collection_name,
                embed_model_name=self.embed_model_name,
                device=device,
                logger=self.logger
            )

            # Initialize RAG 2.0 components
            query_optimizer = QueryOptimizer(logger=self.logger)
            reranker = ResultReranker(
                cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                device=device,
                logger=self.logger
            )
            context_optimizer = ContextOptimizer(
                max_context_length=4000,
                min_relevance_score=0.5,
                logger=self.logger
            )

            # Initialize Agentic RAG
            self.agentic_rag = AgenticRAG(
                search_engine=self.rag2_search_engine,
                embedding_generator=self.rag2_search_engine.embed_model,
                query_optimizer=query_optimizer,
                reranker=reranker,
                context_optimizer=context_optimizer,
                max_iterations=max_iterations,
                min_confidence_threshold=min_confidence_threshold,
                logger=self.logger
            )

            self.rag2_enabled = True

            self.logger.info("✅ RAG 2.0 system initialized successfully")
            self.logger.info(f"   Device: {device}")
            self.logger.info(f"   Max iterations: {max_iterations}")
            self.logger.info(f"   Confidence threshold: {min_confidence_threshold}")
            self.logger.info("=" * 70)

        except ImportError as e:
            self.logger.error(f"Failed to import RAG 2.0 modules: {e}")
            self.logger.error("Make sure rag2 package is installed and in the Python path")
            self.rag2_enabled = False
            raise
        except Exception as e:
            self.logger.error(f"Failed to initialize RAG 2.0: {e}", exc_info=True)
            self.rag2_enabled = False
            raise

    def search(
            self,
            query: str,
            top_k: int = 5,
            use_rag2: Optional[bool] = None,
            strategy: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search with optional RAG 2.0.

        Parameters
        ----------
        query : str
            Search query
        top_k : int
            Number of results to return
        use_rag2 : Optional[bool]
            Use RAG 2.0 if True, RAG 1.0 if False, current setting if None
        strategy : Optional[str]
            RAG 2.0 strategy: 'simple', 'iterative', 'decompose', 'hyde', or None for auto

        Returns
        -------
        Dict[str, Any]
            Search results (format depends on RAG version)
        """
        # Determine which RAG version to use
        should_use_rag2 = use_rag2 if use_rag2 is not None else getattr(self, 'rag2_enabled', False)

        if should_use_rag2:
            # Ensure RAG 2.0 is initialized
            if not hasattr(self, 'agentic_rag'):
                self.logger.warning("RAG 2.0 not initialized, falling back to RAG 1.0")
                should_use_rag2 = False

        if should_use_rag2:
            # RAG 2.0 search
            from rag2 import RetrievalStrategy

            # Map strategy string to enum
            strategy_map = {
                'simple': RetrievalStrategy.SIMPLE,
                'iterative': RetrievalStrategy.ITERATIVE,
                'decompose': RetrievalStrategy.DECOMPOSE,
                'hyde': RetrievalStrategy.HYDE,
            }

            strategy_enum = strategy_map.get(strategy) if strategy else None

            self.logger.info(f"Searching with RAG 2.0 (strategy: {strategy or 'auto'})")

            result = self.agentic_rag.query(
                query=query,
                strategy=strategy_enum,
                top_k=top_k,
                optimize_context=True,
            )

            return result
        else:
            # RAG 1.0 search (original method)
            self.logger.info("Searching with RAG 1.0")

            query_result = self.embedding_pipeline.query(
                query_text=query,
                top_k=top_k,
            )

            # Format results to match expected structure
            results = []
            for i in range(len(query_result.get('ids', []))):
                results.append({
                    'id': query_result['ids'][i],
                    'text': query_result['documents'][i],
                    'metadata': query_result['metadatas'][i],
                    'distance': query_result['distances'][i],
                    'score': 1 - query_result['distances'][i]
                })

            return {
                'results': results,
                'total_results': len(results),
                'method': 'rag1.0_semantic'
            }





# # pipeline_with_embeddings.py
# """
# Updated pipeline.py with embedding generation integrated.
# """
#
# import dataclasses
# from typing import List, Dict, Any, Optional
# from pathlib import Path
# import logging
# import random
# import numpy as np
# import math
# import re
# import pprint
# import time
#
# from blingfire import blingfire
# from tqdm import tqdm
# from readPDF.unpacking_Directory import unpackDirectory
# from readPDF.reading_documents import read_pdf_files
# from IsolatingSentences.Sentencizing import sentencize_pages_fast
# from Chunking.token_chunker import chunk_pages_in_batches, chunk_by_sentence_count
#
# from embeddings.embedding_handler import IntegratedEmbeddingPipeline
# from embeddings.deduplications import analyze_duplicates,deduplicate_chunks_simple
#
# class AdvanceRAGPipeline:
#
#     def __init__(
#             self,
#             # Chunking parameters
#             target_tokens: int = 250,
#             overlap_tokens: int = 50,
#             approx_chars_per_token: int = 4,
#
#             # Embedding parameters
#             embed_model_name: Optional[str] = "BAAI/bge-large-en-v1.5",
#             embed_device: Optional[str] = None,
#             embed_batch_size: int = 32,
#             normalize_embeddings: bool = True,
#
#             # ChromaDB parameters
#             use_chroma: bool = True,
#             chroma_path: str = "data/vectorstores/chroma",
#             collection_name: str = "rag_documents",
#
#             # Processing parameters
#             n_process: Optional[int] = None,
#             batch_size: Optional[int] = None,
#             skip_empty_pages: bool = True,
#
#             # Deduplication
#             enable_deduplication: bool = True,
#
#             # Logging
#             logger: Optional[logging.Logger] = None,
#
#             skip_front_matter: bool = True,
#             sentences_per_chunks: Optional[int] = None,
#             chunk_overlap: Optional[int] = None,
#     ):
#
#         # Chunking config
#         self.target_tokens = target_tokens
#         self.overlap_tokens = overlap_tokens
#         self.approx_chars_per_token = approx_chars_per_token
#
#         # Embedding config
#         self.embed_model_name = embed_model_name
#         self.embed_device = embed_device
#         self.embed_batch_size = embed_batch_size
#         self.normalize_embeddings = normalize_embeddings
#
#         # ChromaDB config
#         self.chroma_path = Path(chroma_path)
#         self.collection_name = collection_name
#         self.use_chroma = use_chroma
#
#         # Logger
#         self.logger = logger if logger else self._get_logger()
#
#         # Processing config
#         self.n_process = n_process if n_process else 1
#         self.batch_size = batch_size if batch_size else 32
#         self.skip_empty_pages = skip_empty_pages
#         self.enable_deduplication = enable_deduplication
#
#         # Pipeline data storage
#         self.pdf_selections = None
#         self.pages_and_text_list = None
#         self.chunks = None
#         self.deduplicated_chunks = None
#         self.embedding_stats = None
#
#         self.skip_front_matter = skip_front_matter
#         self.sentences_per_chunks = sentences_per_chunks
#         self.chunk_overlap = chunk_overlap
#
#         # Initialize embedding pipeline
#         self.embedding_pipeline = IntegratedEmbeddingPipeline(
#             chroma_path=self.chroma_path,
#             collection_name=self.collection_name,
#             model_name=self.embed_model_name,
#             batch_size=self.embed_batch_size,
#             device=self.embed_device,
#             normalize=self.normalize_embeddings,
#             logger=self.logger,
#         )
#
#         self.logger.info("=" * 70)
#         self.logger.info("COMPLETE RAG PIPELINE INITIALIZED")
#         self.logger.info("=" * 70)
#         self.logger.info(f"Chunking: {self.target_tokens} tokens (overlap: {self.overlap_tokens})")
#         self.logger.info(f"Embedding: {self.embed_model_name}")
#         self.logger.info(f"ChromaDB: {self.chroma_path}")
#         self.logger.info(f"Collection: {self.collection_name}")
#         self.logger.info(f"Deduplication: {'Enabled' if self.enable_deduplication else 'Disabled'}")
#         self.logger.info("=" * 70)
#
#     def _get_logger(self):
#         """Create default logger."""
#         logger = logging.getLogger(self.__class__.__name__)
#         if not logger.handlers:
#             logger.setLevel(logging.INFO)
#             handler = logging.StreamHandler()
#             formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
#             handler.setFormatter(formatter)
#             logger.addHandler(handler)
#         return logger
#
#     def run_text_to_embedding_pipeline(self,
#                                        selected_files_path: List[Path],
#                                        progress_callback: Optional[callable] = None,
#                                        generate_embeddings: bool = True,
#                                        store_in_chromadb: bool = True,
#                                        logger: Optional[logging.Logger] = None,
#                                        skip_existing_in_chroma: bool = True,
#                                        ):
#         pipeline_start = time.time()
#
#         logger = logger or self.logger
#         stats = {
#             'success': False,
#             'total_files': 0,
#             'total_pages': 0,
#             'total_sentences': 0,
#             'total_chunks': 0,
#             'unique_chunks': 0,
#             'duplicate_chunks': 0,
#             'chunks_added_to_chroma': 0,
#             'chunks_already_in_chroma': 0,
#             'total_in_chroma': 0,
#             'time_breakdown': {},
#         }
#
#         try:
#             # ============================================================
#             # STAGE 1: UNPACK & SELECT PDFs
#             # ============================================================
#             stage_start = time.time()
#             logger.info("=" * 70)
#             logger.info("STEP 1: Unpacking directory and selecting PDFs")
#             logger.info("=" * 70)
#             self.pdf_selections = unpackDirectory(selected_files_path=selected_files_path,
#                                                   logger=self.logger)
#
#             stats['total_files'] = len(self.pdf_selections)
#             stats['time_breakdown']['stage1_unpack'] = time.time() - stage_start
#             logger.info(f"Selected PDFs: {[p.name for p in self.pdf_selections]}")
#
#             # ============================================================
#             # STAGE 2: READ PDFs
#             # ============================================================
#             stage_start = time.time()
#             logger.info("=" * 70)
#             logger.info("STEP 2: Reading PDF files")
#             logger.info("=" * 70)
#
#             self.pages_and_text_List = read_pdf_files(self.pdf_selections,
#                                                       approx_chars_per_token=self.approx_chars_per_token,
#                                                       logger=logger
#                                                       )
#             stats['total_pages'] = len(self.pages_and_text_List)
#             stats['time_breakdown']['stage2_read'] = time.time() - stage_start
#             logger.info(f"Extracted {stats['total_pages']} pages")
#
#             # ============================================================
#             # STAGE 3: SENTENCIZE
#             # ============================================================
#             stage_start = time.time()
#             logger.info("=" * 70)
#             logger.info("STEP 3: Splitting text into sentences")
#             logger.info("=" * 70)
#
#             self.pages_and_text_List = sentencize_pages_fast(
#                 self.pages_and_text_List,
#                 logger=logger,
#                 backend='blingfire',
#                 n_process=self.n_process,
#                 batch_size=self.batch_size,
#                 progress=tqdm
#             )
#
#             stats['total_sentences'] = sum(
#                 len(page.get('sentences', [])) for page in self.pages_and_text_List
#             )
#             stats['time_breakdown']['stage3_sentencize'] = time.time() - stage_start
#             logger.info(f"Extracted {stats['total_sentences']} sentences")
#
#             # ============================================================
#             # STAGE 4: CHUNKING
#             # ============================================================
#             stage_start = time.time()
#             logger.info("=" * 70)
#             logger.info("STEP 4: Chunking sentences into token-based chunks")
#             logger.info("=" * 70)
#
#             # Choose chunking strategy
#             if self.sentences_per_chunks is not None:
#                 # Sentence-count based chunking (simpler, faster)
#                 logger.info(f"Using sentence-count chunking: {self.sentences_per_chunks} sentences/chunk")
#                 self.chunks = chunk_by_sentence_count(
#                     pages_and_text_list=self.pages_and_text_List,
#                     sentences_per_chunk=self.sentences_per_chunks,
#                     chunk_overlap=self.chunk_overlap or 2,
#                     logger=logger,
#                     drop_text=True,
#                     drop_sentences=True,
#                 )
#             else:
#                 # Token-based chunking (more precise)
#                 logger.info(f"Using token-based chunking: {self.target_tokens} tokens/chunk")
#                 self.chunks = chunk_pages_in_batches(
#                     pages_and_text_list=self.pages_and_text_List,
#                     batch_size=self.batch_size,
#                     target_tokens=self.target_tokens,
#                     overlap_tokens=self.overlap_tokens,
#                     approx_chars_per_token=self.approx_chars_per_token,
#                     n_process=self.n_process,
#                     logger=logger,
#                     drop_text=True,
#                     drop_sentences=True,
#                     log_every_percent=10,
#                     progress_callback=progress_callback
#                 )
#
#             # # ==================== STEP 5: SAMPLE CHUNKS ====================
#             # for i, chunk in enumerate(self.chunks[:2], 1):
#             #     logger.info(f"\n--- Chunk {i} ---")
#             #     logger.info(f"ID: {chunk.get('chunk_id')}")
#             #     logger.info(f"Tokens: {chunk.get('chunk_token_count')}")
#             #     logger.info(f"Sentences: {chunk.get('sentence_count')}")
#             #     logger.info("Text:")
#             #     logger.info(chunk.get("chunk_text", ""))
#             #
#             #     print(f"\n--- Chunk {i} ---")
#             #     print(f"ID: {chunk.get('chunk_id')}")
#             #     print(f"Tokens: {chunk.get('chunk_token_count')}")
#             #     print(f"Sentences: {chunk.get('sentence_count')}")
#             #     print(f"Text:\n{chunk.get('chunk_text', '')}")
#
#
#             # ============================================================
#             # STAGE 5: DEDUPLICATION (Optional)
#             # ============================================================
#             if self.enable_deduplication:
#                 stage_start = time.time()
#                 self.logger.info("\n" + "=" * 70)
#                 self.logger.info("STAGE 5: DEDUPLICATION")
#                 self.logger.info("=" * 70)
#
#                 # Analyze duplicates
#                 dedup_stats = analyze_duplicates(
#                     self.chunks,
#                     id_strategy="content_with_tokens",
#                     logger=self.logger,
#                 )
#
#                 # Deduplicate
#                 self.deduplicated_chunks = deduplicate_chunks_simple(
#                     self.chunks,
#                     strategy="merge_metadata",
#                     id_strategy="content_with_tokens",
#                     logger=self.logger,
#                 )
#
#                 stats['unique_chunks'] = len(self.deduplicated_chunks)
#                 stats['duplicate_chunks'] = stats['total_chunks'] - stats['unique_chunks']
#                 stats['time_breakdown']['stage5_deduplication'] = time.time() - stage_start
#
#                 self.logger.info(
#                     f"âœ… Deduplicated: {stats['total_chunks']} â†’ {stats['unique_chunks']} "
#                     f"(removed {stats['duplicate_chunks']} duplicates)"
#                 )
#
#                 # Use deduplicated chunks for embedding
#                 chunks_to_embed = self.deduplicated_chunks
#             else:
#                 self.logger.info("\n STAGE 5: DEDUPLICATION SKIPPED")
#                 chunks_to_embed = self.chunks
#                 stats['unique_chunks'] = stats['total_chunks']
#
#             # # ==================== STEP 5: SAMPLE CHUNKS ====================
#             # for i, chunk in enumerate(chunks_to_embed[:2], 1):
#             #     logger.info(f"\n--- Chunk {i} ---")
#             #     logger.info(f"ID: {chunk.get('chunk_id')}")
#             #     logger.info(f"Tokens: {chunk.get('chunk_token_count')}")
#             #     logger.info(f"Sentences: {chunk.get('sentence_count')}")
#             #     logger.info("Text:")
#             #     logger.info(chunk.get("chunk_text", ""))
#             #
#             #     print(f"\n--- Chunk {i} ---")
#             #     print(f"ID: {chunk.get('chunk_id')}")
#             #     print(f"Tokens: {chunk.get('chunk_token_count')}")
#             #     print(f"Sentences: {chunk.get('sentence_count')}")
#             #     print(f"Text:\n{chunk.get('chunk_text', '')}")
#
#             # ============================================================
#             # STAGE 6: EMBEDDING & STORAGE
#             # ============================================================
#             if chunks_to_embed:
#                 stage_start = time.time()
#                 self.logger.info("\n" + "=" * 70)
#                 self.logger.info("STAGE 6: EMBEDDING GENERATION & CHROMADB STORAGE")
#                 self.logger.info("=" * 70)
#
#                 self.embedding_stats = self.embedding_pipeline.process_chunks(
#                     chunks=chunks_to_embed,
#                     skip_existing=skip_existing_in_chroma,
#                     progress_callback=progress_callback,
#                 )
#
#                 stats['chunks_added_to_chroma'] = self.embedding_stats['added']
#                 stats['chunks_already_in_chroma'] = self.embedding_stats.get('already_in_db', 0)
#                 stats['total_in_chroma'] = self.embedding_stats.get('total_in_chroma', 0)
#                 stats['time_breakdown']['stage6_embed_store'] = time.time() - stage_start
#
#             else:
#                 self.logger.info("No Chunks to Embed")
#
#             # ============================================================
#             # FINAL STATISTICS
#             # ============================================================
#             stats['success'] = True
#             stats['total_time'] = time.time() - pipeline_start
#
#             self.logger.info("\n" + "=" * 70)
#             self.logger.info("PIPELINE COMPLETED SUCCESSFULLY")
#             self.logger.info("=" * 70)
#             self.logger.info(f" Files processed:        {stats['total_files']}")
#             self.logger.info(f" Pages extracted:        {stats['total_pages']}")
#             self.logger.info(f" Sentences found:        {stats['total_sentences']}")
#             self.logger.info(f" Chunks created:         {stats['total_chunks']}")
#             if self.enable_deduplication:
#                 self.logger.info(f" Unique chunks:          {stats['unique_chunks']}")
#                 self.logger.info(f" Duplicates removed:     {stats['duplicate_chunks']}")
#             self.logger.info(f" Added to ChromaDB:      {stats['chunks_added_to_chroma']}")
#             self.logger.info(f" Already in ChromaDB:    {stats['chunks_already_in_chroma']}")
#             self.logger.info(f" Total in ChromaDB:      {stats['total_in_chroma']}")
#             self.logger.info(f" Total time:            {stats['total_time']:.2f}s")
#             self.logger.info("=" * 70)
#
#         except Exception as e:
#             logger.error(f"Pipeline failed: {e}", exc_info=True)
#             stats['success'] = False
#             stats['error'] = str(e)
#
#         return stats
