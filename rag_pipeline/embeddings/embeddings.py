# embeddings.py
"""
Embedding generation module for RAG pipeline.

Converts text chunks into vector embeddings using sentence-transformers.
Supports batch processing, GPU acceleration, and progress tracking.
"""

from __future__ import annotations

import gc
import logging
import time
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path

import numpy as np

# --- Safe imports ---
try:
    from sentence_transformers import SentenceTransformer

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None

try:
    import torch

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    torch = None

try:
    from tqdm.auto import tqdm as _tqdm
except Exception:
    import tqdm as _tqdm_mod

    _tqdm = getattr(_tqdm_mod, "tqdm", None) or _tqdm_mod


# ========================================================================
# Device Detection
# ========================================================================

def get_embedding_device(preferred_device: Optional[str] = None) -> str:
    """
    Determine the best device for embedding generation.

    Parameters
    ----------
    preferred_device : Optional[str]
        User's preferred device ('cuda', 'cpu', 'mps', or None for auto)

    Returns
    -------
    str
        Device string ('cuda', 'cpu', or 'mps')
    """
    if not _TORCH_AVAILABLE:
        return "cpu"

    if preferred_device:
        if preferred_device == "cuda" and torch.cuda.is_available():
            return "cuda"
        elif preferred_device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    # Auto-detect
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def get_device_info(device: str) -> Dict[str, Any]:
    """Get information about the device being used."""
    info = {"device": device}

    if device == "cuda" and _TORCH_AVAILABLE and torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_count"] = torch.cuda.device_count()
        info["memory_allocated_gb"] = torch.cuda.memory_allocated(0) / (1024 ** 3)
        info["memory_reserved_gb"] = torch.cuda.memory_reserved(0) / (1024 ** 3)
    elif device == "mps":
        info["device_name"] = "Apple Silicon GPU"
    else:
        info["device_name"] = "CPU"

    return info


# ========================================================================
# Embedding Generator
# ========================================================================

class EmbeddingGenerator:
    """
    Generate embeddings for text chunks using sentence-transformers.

    Features:
    - Batch processing for efficiency
    - GPU acceleration support
    - Progress tracking with callbacks
    - Memory management
    - Error recovery
    """

    def __init__(
            self,
            model_name: str = "BAAI/bge-large-en-v1.5",
            device: Optional[str] = None,
            batch_size: int = 32,
            normalize_embeddings: bool = True,
            show_progress: bool = True,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize the embedding generator.

        Parameters
        ----------
        model_name : str
            HuggingFace model identifier
        device : Optional[str]
            Device to use ('cuda', 'cpu', 'mps', or None for auto)
        batch_size : int
            Number of texts to encode at once
        normalize_embeddings : bool
            Whether to normalize embeddings to unit length
        show_progress : bool
            Whether to show progress bars
        logger : Optional[logging.Logger]
            Logger instance
        """
        if not _SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required for embedding generation. "
                "Install with: pip install sentence-transformers"
            )

        self.model_name = model_name
        self.device = get_embedding_device(device)
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.show_progress = show_progress
        self.logger = logger or logging.getLogger(__name__)

        # Model will be loaded lazily
        self.model: Optional[SentenceTransformer] = None
        self.embedding_dim: Optional[int] = None

        # Statistics
        self.total_chunks_processed = 0
        self.total_time_seconds = 0.0

    def load_model(self):
        """Load the embedding model (lazy loading)."""
        if self.model is not None:
            return

        self.logger.info(f"Loading embedding model: {self.model_name}")
        self.logger.info(f"Device: {self.device}")

        try:
            start_time = time.time()

            self.model = SentenceTransformer(self.model_name, device=self.device)

            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()

            load_time = time.time() - start_time

            device_info = get_device_info(self.device)

            self.logger.info(f"✅ Model loaded in {load_time:.2f}s")
            self.logger.info(f"   Embedding dimension: {self.embedding_dim}")
            self.logger.info(f"   Device: {device_info['device_name']}")

            if self.device == "cuda":
                self.logger.info(f"   GPU Memory: {device_info.get('memory_allocated_gb', 0):.2f} GB allocated")

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Could not load embedding model: {e}") from e

    def encode_batch(
            self,
            texts: List[str],
            show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Encode a batch of texts into embeddings.

        Parameters
        ----------
        texts : List[str]
            List of text strings to encode
        show_progress_bar : bool
            Whether to show progress for this specific batch

        Returns
        -------
        np.ndarray
            Array of embeddings, shape (len(texts), embedding_dim)
        """
        if not texts:
            return np.array([])

        # Ensure model is loaded
        self.load_model()

        try:
            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
            )

            return embeddings

        except Exception as e:
            self.logger.error(f"Error encoding batch of {len(texts)} texts: {e}")
            raise

    def embed_chunks(
            self,
            chunks: List[Dict[str, Any]],
            text_field: str = "text",
            progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for a list of chunk dictionaries.

        Parameters
        ----------
        chunks : List[Dict[str, Any]]
            List of chunk dictionaries containing text
        text_field : str
            Name of the field containing text to embed
        progress_callback : Optional[Callable]
            Callback function(percent, current, total) for progress updates

        Returns
        -------
        List[Dict[str, Any]]
            Chunks with added 'embedding' field
        """
        if not chunks:
            self.logger.warning("No chunks provided for embedding")
            return []

        self.logger.info(f"Generating embeddings for {len(chunks)} chunks...")

        # Ensure model is loaded
        self.load_model()

        # Extract texts
        texts = []
        valid_indices = []

        for idx, chunk in enumerate(chunks):
            text = chunk.get(text_field, "")
            if text and text.strip():
                texts.append(text)
                valid_indices.append(idx)
            else:
                self.logger.warning(f"Chunk {idx} has no text in field '{text_field}'")

        if not texts:
            self.logger.error("No valid texts found in chunks")
            return chunks

        self.logger.info(f"Embedding {len(texts)} valid chunks...")

        start_time = time.time()

        # Generate embeddings in batches
        all_embeddings = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        iterator = range(0, len(texts), self.batch_size)
        if self.show_progress:
            iterator = _tqdm(
                iterator,
                desc="[EMBED] Generating embeddings",
                total=total_batches,
                unit="batch",
            )

        for batch_idx, start_idx in enumerate(iterator):
            end_idx = min(start_idx + self.batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]

            try:
                batch_embeddings = self.encode_batch(batch_texts, show_progress_bar=False)
                all_embeddings.append(batch_embeddings)

                # Log every 10% or every few batches
                if (batch_idx + 1) % max(1, total_batches // 10) == 0:
                    percent = int(((batch_idx + 1) / total_batches) * 100)
                    self.logger.info(f"[EMBED] Progress: {percent}% ({end_idx}/{len(texts)})")

                # Update progress callback
                if progress_callback:
                    current = end_idx
                    percent = int((current / len(texts)) * 100)
                    try:
                        progress_callback(percent, current, len(texts))
                    except Exception as e:
                        self.logger.warning(f"Progress callback failed: {e}")

            except Exception as e:
                self.logger.error(f"Failed to embed batch {batch_idx}: {e}")
                # Create zero embeddings as fallback
                fallback = np.zeros((len(batch_texts), self.embedding_dim))
                all_embeddings.append(fallback)

        # Concatenate all embeddings
        all_embeddings = np.vstack(all_embeddings)

        # Attach embeddings to chunks
        for idx, chunk_idx in enumerate(valid_indices):
            chunks[chunk_idx]["embedding"] = all_embeddings[idx]
            chunks[chunk_idx]["embedding_model"] = self.model_name
            chunks[chunk_idx]["embedding_dim"] = self.embedding_dim

        # Update statistics
        elapsed = time.time() - start_time
        self.total_chunks_processed += len(valid_indices)
        self.total_time_seconds += elapsed

        chunks_per_sec = len(valid_indices) / elapsed if elapsed > 0 else 0

        self.logger.info(
            f"✅ Embedding complete: {len(valid_indices)} chunks in {elapsed:.2f}s "
            f"({chunks_per_sec:.1f} chunks/sec)"
        )

        # Memory cleanup
        if self.device == "cuda" and _TORCH_AVAILABLE:
            torch.cuda.empty_cache()
        gc.collect()

        return chunks

    def embed_pages(
            self,
            pages: List[Dict[str, Any]],
            progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate embeddings for chunks within page dictionaries.

        This processes pages_and_text_list format where each page has a
        'sentence_chunks' field containing chunk dictionaries.

        Parameters
        ----------
        pages : List[Dict[str, Any]]
            List of page dictionaries with 'sentence_chunks' field
        progress_callback : Optional[Callable]
            Callback function(percent, current, total) for progress updates

        Returns
        -------
        List[Dict[str, Any]]
            Pages with embeddings added to each chunk
        """
        self.logger.info(f"Processing {len(pages)} pages for embedding...")

        # Flatten all chunks from all pages
        all_chunks = []
        chunk_page_mapping = []  # Track which page each chunk belongs to

        for page_idx, page in enumerate(pages):
            page_chunks = page.get("sentence_chunks", [])
            for chunk in page_chunks:
                all_chunks.append(chunk)
                chunk_page_mapping.append(page_idx)

        if not all_chunks:
            self.logger.warning("No chunks found in pages")
            return pages

        self.logger.info(f"Found {len(all_chunks)} total chunks across all pages")

        # Generate embeddings for all chunks
        embedded_chunks = self.embed_chunks(
            all_chunks,
            text_field="text_chunk",
            progress_callback=progress_callback,
        )

        # Redistribute chunks back to pages
        chunk_idx = 0
        for page_idx, page in enumerate(pages):
            page_chunks = page.get("sentence_chunks", [])
            for local_chunk_idx in range(len(page_chunks)):
                page["sentence_chunks"][local_chunk_idx] = embedded_chunks[chunk_idx]
                chunk_idx += 1

        self.logger.info(f"✅ All pages processed with embeddings")

        return pages

    def get_statistics(self) -> Dict[str, Any]:
        """Get embedding generation statistics."""
        avg_time = (
            self.total_time_seconds / self.total_chunks_processed
            if self.total_chunks_processed > 0
            else 0
        )

        return {
            "model_name": self.model_name,
            "embedding_dim": self.embedding_dim,
            "device": self.device,
            "total_chunks_processed": self.total_chunks_processed,
            "total_time_seconds": self.total_time_seconds,
            "avg_time_per_chunk": avg_time,
            "chunks_per_second": 1 / avg_time if avg_time > 0 else 0,
        }

    def clear_cache(self):
        """Clear GPU/CPU cache and reset statistics."""
        if self.model is not None:
            del self.model
            self.model = None

        if self.device == "cuda" and _TORCH_AVAILABLE:
            torch.cuda.empty_cache()

        gc.collect()

        self.logger.info("Embedding cache cleared")


# ========================================================================
# Convenience Functions
# ========================================================================

def embed_chunks_simple(
        chunks: List[Dict[str, Any]],
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        batch_size: int = 32,
        logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Simple convenience function to embed chunks.

    Parameters
    ----------
    chunks : List[Dict[str, Any]]
        Chunks to embed (must have 'text' field)
    model_name : str
        Embedding model name
    device : Optional[str]
        Device to use
    batch_size : int
        Batch size for encoding
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    List[Dict[str, Any]]
        Chunks with embeddings added
    """
    generator = EmbeddingGenerator(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        logger=logger,
    )

    return generator.embed_chunks(chunks)


def embed_pages_simple(
        pages: List[Dict[str, Any]],
        model_name: str = "BAAI/bge-large-en-v1.5",
        device: Optional[str] = None,
        batch_size: int = 32,
        logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Simple convenience function to embed pages.

    Parameters
    ----------
    pages : List[Dict[str, Any]]
        Pages with 'sentence_chunks' field
    model_name : str
        Embedding model name
    device : Optional[str]
        Device to use
    batch_size : int
        Batch size for encoding
    logger : Optional[logging.Logger]
        Logger instance

    Returns
    -------
    List[Dict[str, Any]]
        Pages with embeddings added to chunks
    """
    generator = EmbeddingGenerator(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        logger=logger,
    )

    return generator.embed_pages(pages)


__all__ = [
    "EmbeddingGenerator",
    "embed_chunks_simple",
    "embed_pages_simple",
    "get_embedding_device",
    "get_device_info",
]



# from pathlib import Path
# from typing import List, Dict, Any, Optional
# import json
#
# import numpy as np
# import torch
# from sentence_transformers import SentenceTransformer
#
#
# def embed_chunks(chunks: List[Dict[str, Any]], model_name: str = "BAAI/bge-large-en-v1.5", batch_size: int = 128,
#                  normalize: bool = True, device: Optional[str] = None, show_progress: bool = True,
#                  max_seq_length: int = 512 ) -> np.ndarray:
#     """
#     Encode chunks to embeddings.
#
#     Parameters
#     ----------
#     chunks : List[Dict[str, Any]]
#         List of dicts with "text" field
#     model_name : str
#         HuggingFace model ID
#     batch_size : int
#         Encoding batch size
#     normalize : bool
#         L2-normalize embeddings
#     device : Optional[str]
#         Device for model ('cuda', 'cpu', or None for auto)
#     show_progress : bool
#         Show progress bar
#     max_seq_length : int
#         Maximum sequence length for the model
#
#     Returns
#     -------
#     np.ndarray
#         Embeddings array of shape (N, D)
#     """
#     if not chunks:
#         raise ValueError("Empty chunk list")
#
#     texts = [str(c.get("text", "")) for c in chunks]
#     if not any(t.strip() for t in texts):
#         raise ValueError("No valid text in chunks")
#
#     # Setup device
#     if device is None:
#         device = "cuda" if torch.cuda.is_available() else "cpu"
#
#     print(f"\nEncoding {len(texts)} chunks with {model_name} on {device}...")
#
#     # Load and encode
#     try:
#         model = SentenceTransformer(model_name, device=device)
#         model.max_seq_length = max_seq_length
#
#         vectors = model.encode(
#             texts,
#             batch_size=batch_size,
#             convert_to_numpy=True,
#             normalize_embeddings=normalize,
#             device=device if device == "cuda" else None,
#             show_progress_bar=show_progress,
#         )
#
#         print(f"✓ Encoding complete: shape {vectors.shape}\n")
#
#         return vectors
#
#     except Exception as e:
#         raise RuntimeError(f"Embedding failed: {e}")
#
#
# def save_embeddings(
#     embeddings: np.ndarray,
#     chunks: List[Dict[str, Any]],
#     out_dir: Path,
#     model_name: str = "BAAI/bge-large-en-v1.5",
#     normalized: bool = True
# ) -> Dict[str, Any]:
#     """
#     Save embeddings and metadata to disk.
#
#     Parameters
#     ----------
#     embeddings : np.ndarray
#         Embeddings array
#     chunks : List[Dict[str, Any]]
#         Chunk records
#     out_dir : Path
#         Output directory
#     model_name : str
#         Model name for registry
#     normalized : bool
#         Whether embeddings are normalized
#
#     Returns
#     -------
#     Dict[str, Any]
#         Paths and stats
#     """
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#
#     # Save embeddings
#     vec_path = out_dir / "embeddings.npy"
#     np.save(vec_path, embeddings)
#     print(f"✓ Saved embeddings: {vec_path}")
#
#     # Save metadata
#     meta_fields = [
#         "global_chunk_id", "file_name", "page_number", "local_chunk_id",
#         "token_count", "start_sentence_index", "end_sentence_index",
#         "char_count", "word_count",
#     ]
#
#     meta_path = out_dir / "metadata.jsonl"
#     with meta_path.open("w", encoding="utf-8") as f:
#         for c in chunks:
#             m = {k: c.get(k) for k in meta_fields if k in c}
#             f.write(json.dumps(m, ensure_ascii=False) + "\n")
#     print(f"✓ Saved metadata: {meta_path}")
#
#     # Save registry
#     reg = {
#         "model_name": model_name,
#         "count": int(embeddings.shape[0]),
#         "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else None,
#         "normalized": bool(normalized),
#         "paths": {"embeddings": vec_path.name, "metadata": meta_path.name},
#     }
#     reg_path = out_dir / "registry.json"
#     reg_path.write_text(json.dumps(reg, indent=2))
#     print(f"✓ Saved registry: {reg_path}\n")
#
#     return {
#         "embeddings": str(vec_path),
#         "metadata": str(meta_path),
#         "registry": str(reg_path),
#         "count": int(embeddings.shape[0]),
#         "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else None,
#     }
#
#
# def embed_and_save(
#     chunks: List[Dict[str, Any]],
#     out_dir: Path,
#     model_name: str = "BAAI/bge-large-en-v1.5",
#     batch_size: int = 128,
#     normalize: bool = True,
#     device: Optional[str] = None,
#     show_progress: bool = True,
#     max_seq_length: int = 512
# ) -> Dict[str, Any]:
#     """
#     Encode chunks and save to disk (convenience function).
#
#     Parameters
#     ----------
#     chunks : List[Dict[str, Any]]
#         List of dicts with "text" field
#     out_dir : Path
#         Output directory
#     model_name : str
#         HuggingFace model ID
#     batch_size : int
#         Encoding batch size
#     normalize : bool
#         L2-normalize embeddings
#     device : Optional[str]
#         Device for model
#     show_progress : bool
#         Show progress bar
#     max_seq_length : int
#         Maximum sequence length for the model
#
#     Returns
#     -------
#     Dict[str, Any]
#         Paths and stats
#     """
#     embeddings = embed_chunks(
#         chunks=chunks,
#         model_name=model_name,
#         batch_size=batch_size,
#         normalize=normalize,
#         device=device,
#         show_progress=show_progress,
#         max_seq_length=max_seq_length
#     )
#
#     return save_embeddings(
#         embeddings=embeddings,
#         chunks=chunks,
#         out_dir=out_dir,
#         model_name=model_name,
#         normalized=normalize
#     )
#
# # from pathlib import Path
# # from typing import List, Dict, Any, Optional
# # import json
# #
# # import numpy as np
# # import torch
# # from sentence_transformers import SentenceTransformer
# #
# #
# # def embed_chunks(
# #     chunks: List[Dict[str, Any]],
# #     model_name: str = "BAAI/bge-large-en-v1.5",
# #     batch_size: int = 128,
# #     normalize: bool = True,
# #     device: Optional[str] = None,
# #     show_progress: bool = True
# # ) -> np.ndarray:
# #     """
# #     Encode chunks to embeddings.
# #
# #     Parameters
# #     ----------
# #     chunks : List[Dict[str, Any]]
# #         List of dicts with "text" field
# #     model_name : str
# #         HuggingFace model ID
# #     batch_size : int
# #         Encoding batch size
# #     normalize : bool
# #         L2-normalize embeddings
# #     device : Optional[str]
# #         Device for model ('cuda', 'cpu', or None for auto)
# #     show_progress : bool
# #         Show progress bar
# #
# #     Returns
# #     -------
# #     np.ndarray
# #         Embeddings array of shape (N, D)
# #     """
# #     if not chunks:
# #         raise ValueError("Empty chunk list")
# #
# #     texts = [str(c.get("text", "")) for c in chunks]
# #     if not any(t.strip() for t in texts):
# #         raise ValueError("No valid text in chunks")
# #
# #     # Setup device
# #     if device is None:
# #         device = "cuda" if torch.cuda.is_available() else "cpu"
# #
# #     print(f"\nEncoding {len(texts)} chunks with {model_name} on {device}...")
# #
# #     # Load and encode
# #     model = SentenceTransformer(model_name, device=device)
# #     model.max_seq_length = 512
# #
# #     vectors = model.encode(
# #         texts,
# #         batch_size=batch_size,
# #         convert_to_numpy=True,
# #         normalize_embeddings=normalize,
# #         device=device if device == "cuda" else None,
# #         show_progress_bar=show_progress,
# #     )
# #
# #     print(f"✓ Encoding complete: shape {vectors.shape}\n")
# #
# #     return vectors
# #
# #
# # def save_embeddings(
# #     embeddings: np.ndarray,
# #     chunks: List[Dict[str, Any]],
# #     out_dir: Path,
# #     model_name: str = "BAAI/bge-large-en-v1.5",
# #     normalized: bool = True
# # ) -> Dict[str, Any]:
# #     """
# #     Save embeddings and metadata to disk.
# #
# #     Parameters
# #     ----------
# #     embeddings : np.ndarray
# #         Embeddings array
# #     chunks : List[Dict[str, Any]]
# #         Chunk records
# #     out_dir : Path
# #         Output directory
# #     model_name : str
# #         Model name for registry
# #     normalized : bool
# #         Whether embeddings are normalized
# #
# #     Returns
# #     -------
# #     Dict[str, Any]
# #         Paths and stats
# #     """
# #     out_dir = Path(out_dir)
# #     out_dir.mkdir(parents=True, exist_ok=True)
# #
# #     # Save embeddings
# #     vec_path = out_dir / "embeddings.npy"
# #     np.save(vec_path, embeddings)
# #     print(f"✓ Saved embeddings: {vec_path}")
# #
# #     # Save metadata
# #     meta_fields = [
# #         "global_chunk_id", "file_name", "page_number", "local_chunk_id",
# #         "token_count", "start_sentence_index", "end_sentence_index",
# #         "char_count", "word_count",
# #     ]
# #
# #     meta_path = out_dir / "metadata.jsonl"
# #     with meta_path.open("w", encoding="utf-8") as f:
# #         for c in chunks:
# #             m = {k: c.get(k) for k in meta_fields if k in c}
# #             f.write(json.dumps(m, ensure_ascii=False) + "\n")
# #     print(f"✓ Saved metadata: {meta_path}")
# #
# #     # Save registry
# #     reg = {
# #         "model_name": model_name,
# #         "count": int(embeddings.shape[0]),
# #         "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else None,
# #         "normalized": bool(normalized),
# #         "paths": {"embeddings": vec_path.name, "metadata": meta_path.name},
# #     }
# #     reg_path = out_dir / "registry.json"
# #     reg_path.write_text(json.dumps(reg, indent=2))
# #     print(f"✓ Saved registry: {reg_path}\n")
# #
# #     return {
# #         "embeddings": str(vec_path),
# #         "metadata": str(meta_path),
# #         "registry": str(reg_path),
# #         "count": int(embeddings.shape[0]),
# #         "dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else None,
# #     }
# #
# #
# # def embed_and_save(
# #     chunks: List[Dict[str, Any]],
# #     out_dir: Path,
# #     model_name: str = "BAAI/bge-large-en-v1.5",
# #     batch_size: int = 128,
# #     normalize: bool = True,
# #     device: Optional[str] = None,
# #     show_progress: bool = True
# # ) -> Dict[str, Any]:
# #     """
# #     Encode chunks and save to disk (convenience function).
# #
# #     Parameters
# #     ----------
# #     chunks : List[Dict[str, Any]]
# #         List of dicts with "text" field
# #     out_dir : Path
# #         Output directory
# #     model_name : str
# #         HuggingFace model ID
# #     batch_size : int
# #         Encoding batch size
# #     normalize : bool
# #         L2-normalize embeddings
# #     device : Optional[str]
# #         Device for model
# #     show_progress : bool
# #         Show progress bar
# #
# #     Returns
# #     -------
# #     Dict[str, Any]
# #         Paths and stats
# #     """
# #     embeddings = embed_chunks(
# #         chunks=chunks,
# #         model_name=model_name,
# #         batch_size=batch_size,
# #         normalize=normalize,
# #         device=device,
# #         show_progress=show_progress
# #     )
# #
# #     return save_embeddings(
# #         embeddings=embeddings,
# #         chunks=chunks,
# #         out_dir=out_dir,
# #         model_name=model_name,
# #         normalized=normalize
# #     )