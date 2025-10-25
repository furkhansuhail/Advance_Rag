"""
embedding_handler.py

Integrated embedding handler that combines:
- Embedding generation (from embeddings.py)
- Deduplication (from deduplications.py)
- ChromaDB integration (from chroma_store.py)
"""

from __future__ import annotations

import logging
import time
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path

import numpy as np

# Import our modules
from rag_pipeline.embeddings.embeddings import EmbeddingGenerator
from rag_pipeline.embeddings.deduplications import add_stable_ids_to_chunks, generate_content_hash
from rag_pipeline.Chroma.chroma_store import ChromaVectorStore

def add_hashes_to_chunks(
        chunks: List[Dict[str, Any]],
        hash_field: str = "text_hash",
        text_field: str = "chunk_text",
) -> List[Dict[str, Any]]:
    """
    Add content hashes to chunks for deduplication.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        Chunks to process
    hash_field : str
        Field name for the hash
    text_field : str
        Field containing text to hash

    Returns
    -------
    List[Dict[str, Any]]
        Chunks with hashes added
    """
    for chunk in chunks:
        text = chunk.get(text_field) or chunk.get("text", "")
        token_count = chunk.get("chunk_token_count") or chunk.get("token_count", 0)

        # Generate hash
        chunk[hash_field] = generate_content_hash(
            text=text,
            include_token_count=True,
            token_count=token_count,
        )

    return chunks


def embed_chunks_batch(
        chunks: List[Dict[str, Any]],
        model_name: str = "BAAI/bge-large-en-v1.5",
        batch_size: int = 32,
        device: Optional[str] = None,
        normalize: bool = True,
        text_field: str = "chunk_text",
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
        logger: Optional[logging.Logger] = None,
) -> np.ndarray:
    """
    Generate embeddings for chunks using batch processing.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        Chunks to embed
    model_name : str
        SentenceTransformer model name
    batch_size : int
        Batch size for encoding
    device : Optional[str]
        Device ('cuda', 'cpu', or None)
    normalize : bool
        L2-normalize embeddings
    text_field : str
        Field containing text to embed
    progress_callback : Optional[Callable]
        Progress callback function(percent, current, total)
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    np.ndarray
        Embeddings array, shape (len(chunks), embedding_dim)
    """
    logger = logger or logging.getLogger(__name__)

    if not chunks:
        logger.warning("No chunks to embed")
        return np.array([])

    logger.info(f"Generating embeddings for {len(chunks)} chunks...")

    # Initialize embedding generator
    generator = EmbeddingGenerator(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress=True,
        logger=logger,
    )

    # Extract texts
    texts = []
    valid_indices = []

    for idx, chunk in enumerate(chunks):
        text = chunk.get(text_field) or chunk.get("text", "")
        if text and text.strip():
            texts.append(text.strip())
            valid_indices.append(idx)

    if not texts:
        raise ValueError("No valid text found in chunks")

    logger.info(f"Found {len(texts)} chunks with valid text")

    # Generate embeddings
    start_time = time.time()

    # Load model
    generator.load_model()

    # Encode in batches
    all_embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(texts))
        batch_texts = texts[start_idx:end_idx]

        # Encode batch
        batch_embeddings = generator.encode_batch(
            batch_texts,
            show_progress_bar=False,
        )
        all_embeddings.append(batch_embeddings)

        # Progress update
        if progress_callback:
            percent = int(((batch_idx + 1) / total_batches) * 100)
            try:
                progress_callback(percent, end_idx, len(texts))
            except Exception as e:
                logger.warning(f"Progress callback failed: {e}")

        # Log progress
        if (batch_idx + 1) % max(1, total_batches // 10) == 0:
            percent = int(((batch_idx + 1) / total_batches) * 100)
            logger.info(f"[EMBED] Progress: {percent}% ({end_idx}/{len(texts)})")

    # Stack all embeddings
    embeddings = np.vstack(all_embeddings)

    elapsed = time.time() - start_time
    chunks_per_sec = len(texts) / elapsed if elapsed > 0 else 0

    logger.info(
        f"✅ Generated {len(texts)} embeddings in {elapsed:.2f}s "
        f"({chunks_per_sec:.1f} chunks/sec)"
    )
    logger.info(f"   Shape: {embeddings.shape}")
    logger.info(f"   Model: {model_name}")
    logger.info(f"   Device: {generator.device}")

    return embeddings


class IntegratedEmbeddingPipeline:
    """
    Complete pipeline for embedding generation and ChromaDB storage.

    Workflow:
    1. Add stable IDs/hashes to chunks
    2. Check for existing chunks in ChromaDB
    3. Generate embeddings for new chunks
    4. Store in ChromaDB with metadata
    5. Return statistics
    """

    def __init__(
            self,
            chroma_path: str | Path,
            collection_name: str = "rag_documents",
            model_name: str = "BAAI/bge-large-en-v1.5",
            batch_size: int = 32,
            device: Optional[str] = None,
            normalize: bool = True,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize the integrated pipeline.

        Parameters
        ----------
        chroma_path : str | Path
            Path to ChromaDB directory
        collection_name : str
            ChromaDB collection name
        model_name : str
            SentenceTransformer model name
        batch_size : int
            Batch size for embedding generation
        device : Optional[str]
            Device for embeddings
        normalize : bool
            L2-normalize embeddings
        logger : Optional[logging.Logger]
            Logger instance
        """
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.normalize = normalize
        self.logger = logger or logging.getLogger(__name__)

        # Initialize ChromaDB
        self.vector_store = ChromaVectorStore(
            persist_dir=self.chroma_path,
            collection_name=self.collection_name,
            logger=self.logger,
        )

        # Initialize embedding generator
        self.embedding_generator = EmbeddingGenerator(
            model_name=self.model_name,
            device=self.device,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            logger=self.logger,
        )

        self.logger.info(f"Initialized IntegratedEmbeddingPipeline")
        self.logger.info(f"  ChromaDB: {self.chroma_path}")
        self.logger.info(f"  Collection: {self.collection_name}")
        self.logger.info(f"  Model: {self.model_name}")
        self.logger.info(f"  Existing chunks: {self.vector_store.count()}")

    def process_chunks(
            self,
            chunks: List[Dict[str, Any]],
            skip_existing: bool = True,
            progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Process chunks: hash → check existing → embed → store.

        Parameters
        ----------
        chunks : List[Dict[str, Any]]
            Chunks to process
        skip_existing : bool
            Skip chunks already in ChromaDB
        progress_callback : Optional[Callable]
            Progress callback function

        Returns
        -------
        Dict[str, Any]
            Processing statistics
        """
        if not chunks:
            self.logger.warning("No chunks to process")
            return {
                "success": False,
                "total_input": 0,
                "added": 0,
                "skipped": 0,
                "time_elapsed": 0,
            }

        start_time = time.time()

        self.logger.info("=" * 70)
        self.logger.info("INTEGRATED EMBEDDING PIPELINE")
        self.logger.info("=" * 70)
        self.logger.info(f"Input chunks: {len(chunks)}")

        # Step 1: Add hashes
        self.logger.info("Step 1: Adding content hashes for deduplication...")
        chunks_with_hash = add_hashes_to_chunks(chunks)
        self.logger.info(f"✅ Added hashes to {len(chunks_with_hash)} chunks")

        # Step 2: Check existing
        chunks_to_embed = chunks_with_hash
        already_in_db = 0

        if skip_existing:
            self.logger.info("Step 2: Checking for existing chunks in ChromaDB...")
            chunk_ids = [c.get("text_hash") for c in chunks_with_hash]
            existing_ids = self.vector_store.check_existing_ids(chunk_ids)

            chunks_to_embed = [
                c for c in chunks_with_hash
                if c.get("text_hash") not in existing_ids
            ]

            already_in_db = len(chunks_with_hash) - len(chunks_to_embed)
            self.logger.info(f"✅ Found {already_in_db} existing chunks")
            self.logger.info(f"✅ {len(chunks_to_embed)} new chunks to embed")

        # Step 3: Embed
        if not chunks_to_embed:
            self.logger.info("✅ All chunks already exist. Nothing to embed.")
            elapsed = time.time() - start_time
            return {
                "success": True,
                "total_input": len(chunks),
                "added": 0,
                "skipped": 0,
                "already_in_db": already_in_db,
                "time_elapsed": elapsed,
            }

        self.logger.info(f"Step 3: Generating embeddings for {len(chunks_to_embed)} chunks...")
        embeddings = embed_chunks_batch(
            chunks=chunks_to_embed,
            model_name=self.model_name,
            batch_size=self.batch_size,
            device=self.device,
            normalize=self.normalize,
            progress_callback=progress_callback,
            logger=self.logger,
        )
        self.logger.info(f"✅ Generated embeddings: shape {embeddings.shape}")

        # Step 4: Store
        self.logger.info("Step 4: Storing in ChromaDB...")
        store_stats = self.vector_store.add_chunks(
            chunks=chunks_to_embed,
            embeddings=embeddings,
            id_field="text_hash",
            skip_existing=False,  # Already filtered
        )

        # Final stats
        elapsed = time.time() - start_time
        total_in_db = self.vector_store.count()

        self.logger.info("=" * 70)
        self.logger.info("PIPELINE COMPLETE")
        self.logger.info("=" * 70)
        self.logger.info(f"Input chunks:        {len(chunks)}")
        self.logger.info(f"Already in DB:       {already_in_db}")
        self.logger.info(f"Newly added:         {store_stats['added']}")
        self.logger.info(f"Total in ChromaDB:   {total_in_db}")
        self.logger.info(f"Time elapsed:        {elapsed:.2f}s")
        self.logger.info("=" * 70)

        return {
            "success": True,
            "total_input": len(chunks),
            "added": store_stats["added"],
            "skipped": store_stats["skipped"],
            "already_in_db": already_in_db,
            "total_in_chroma": total_in_db,
            "time_elapsed": elapsed,
        }

    def query(
            self,
            query_text: str,
            top_k: int = 5,
            metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Query the vector store.

        Parameters
        ----------
        query_text : str
            Search query
        top_k : int
            Number of results
        metadata_filter : Optional[Dict[str, Any]]
            Metadata filter

        Returns
        -------
        Dict[str, Any]
            Search results
        """
        # Embed query
        query_embedding = self.embedding_generator.encode_batch(
            [query_text],
            show_progress_bar=False,
        )[0]

        # Query ChromaDB
        return self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k,
            where=metadata_filter,
        )


__all__ = [
    "add_hashes_to_chunks",
    "embed_chunks_batch",
    "IntegratedEmbeddingPipeline",
    "EmbeddingGenerator",
]
