"""
token_chunker.py

High-performance token-based chunking with:
- Batch processing
- Multiprocessing support
- Memory optimization (drop text/sentences)
- Progress tracking
- BlingFire token counting
- FIXED: Proper empty page handling and validation
"""

from __future__ import annotations
import logging
from typing import List, Dict, Any, Optional, Callable
from multiprocessing import Pool, cpu_count
from functools import partial
import math

# Try blingfire for fast token counting
try:
    import blingfire

    _BLINGFIRE = True
except Exception:
    _BLINGFIRE = False


# ============================================================
# Token Counting Functions
# ============================================================

def count_tokens_blingfire(text: str) -> int:
    """Fast token counting using BlingFire."""
    if not text or not text.strip():
        return 0
    tokens = blingfire.text_to_words(text)
    return len(tokens.split())


def count_tokens_whitespace(text: str) -> int:
    """Fallback: simple whitespace-based token counting."""
    if not text or not text.strip():
        return 0
    return len(text.split())


def estimate_tokens_by_chars(text: str, chars_per_token: int = 4) -> int:
    """Estimate tokens based on character count (fastest, least accurate)."""
    if not text:
        return 0
    return max(1, len(text) // chars_per_token)


# Choose the best available token counter
if _BLINGFIRE:
    _count_tokens = count_tokens_blingfire
else:
    _count_tokens = count_tokens_whitespace


# ============================================================
# Validation Functions
# ============================================================

def validate_page_data(
        pages_and_text_list: List[Dict[str, Any]],
        logger: Optional[logging.Logger] = None
) -> Dict[str, Any]:
    """
    Validate page data and report statistics.

    Returns
    -------
    Dict with validation stats:
        - total_pages
        - pages_with_sentences
        - pages_without_sentences
        - total_sentences
        - avg_sentences_per_page
    """
    if not pages_and_text_list:
        return {
            'total_pages': 0,
            'pages_with_sentences': 0,
            'pages_without_sentences': 0,
            'total_sentences': 0,
            'avg_sentences_per_page': 0
        }

    total_pages = len(pages_and_text_list)
    pages_with_content = 0
    pages_without_content = 0
    total_sentences = 0

    for page in pages_and_text_list:
        sentences = page.get('sentences', [])
        sentence_count = len(sentences)

        if sentence_count > 0:
            pages_with_content += 1
            total_sentences += sentence_count
        else:
            pages_without_content += 1

    avg_sentences = total_sentences / pages_with_content if pages_with_content > 0 else 0

    stats = {
        'total_pages': total_pages,
        'pages_with_sentences': pages_with_content,
        'pages_without_sentences': pages_without_content,
        'total_sentences': total_sentences,
        'avg_sentences_per_page': round(avg_sentences, 1)
    }

    if logger:
        logger.info("=" * 70)
        logger.info("PAGE VALIDATION REPORT")
        logger.info("=" * 70)
        logger.info(f"Total pages: {total_pages}")
        logger.info(f"Pages with content: {pages_with_content} ({pages_with_content / total_pages * 100:.1f}%)")
        logger.info(f"Empty pages: {pages_without_content} ({pages_without_content / total_pages * 100:.1f}%)")
        logger.info(f"Total sentences: {total_sentences}")
        logger.info(f"Avg sentences/page: {avg_sentences:.1f}")

        if pages_without_content > total_pages * 0.5:
            logger.warning("⚠️  WARNING: More than 50% of pages are empty!")
            logger.warning("   This suggests a problem with text extraction or PDF processing.")
            logger.warning("   Check your PDF extraction pipeline.")

        if total_sentences == 0:
            logger.error("❌ CRITICAL: No sentences found in any pages!")
            logger.error("   Text extraction has completely failed.")

        logger.info("=" * 70)

    return stats


# ============================================================
# Core Chunking Logic
# ============================================================

def chunk_single_page(
        page_dict: Dict[str, Any],
        target_tokens: int,
        overlap_tokens: int,
        approx_chars_per_token: int,
        drop_text: bool,
        drop_sentences: bool,
        skip_empty: bool = True,  # NEW: Skip empty pages by default
) -> List[Dict[str, Any]]:
    """
    Chunk a single page's sentences into token-based chunks.

    Parameters
    ----------
    page_dict : Dict[str, Any]
        Page dictionary with 'sentences' field
    target_tokens : int
        Target number of tokens per chunk
    overlap_tokens : int
        Number of tokens to overlap between chunks
    approx_chars_per_token : int
        Approximate characters per token (for estimation)
    drop_text : bool
        Remove original 'text' field after chunking
    drop_sentences : bool
        Remove 'sentences' field after chunking
    skip_empty : bool
        If True, skip pages with no sentences (default: True)

    Returns
    -------
    List[Dict[str, Any]]
        List of chunk dictionaries (empty list if page has no content and skip_empty=True)
    """
    sentences = page_dict.get("sentences", [])

    # FIXED: Skip empty pages instead of creating empty chunks
    if not sentences or len(sentences) == 0:
        if skip_empty:
            return []  # Return empty list, no chunks created
        else:
            # Only create empty chunk if explicitly requested
            chunk = {
                "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_0",
                "chunk_text": "",
                "chunk_token_count": 0,
                "sentence_count": 0,
                "page_number": page_dict.get("page_number"),
                "file_name": page_dict.get("file_name"),
                "source": page_dict.get("source"),
            }
            return [chunk]

    # Compute token counts for all sentences
    sentence_tokens = [_count_tokens(s) for s in sentences]

    chunks = []
    chunk_idx = 0
    i = 0

    while i < len(sentences):
        chunk_sentences = []
        chunk_token_count = 0

        # Build chunk up to target_tokens
        while i < len(sentences):
            sent = sentences[i]
            sent_tokens = sentence_tokens[i]

            # If adding this sentence would exceed target, stop (unless chunk is empty)
            if chunk_token_count > 0 and (chunk_token_count + sent_tokens) > target_tokens:
                break

            chunk_sentences.append(sent)
            chunk_token_count += sent_tokens
            i += 1

            # If we've hit our target, stop
            if chunk_token_count >= target_tokens:
                break

        # Create chunk dictionary
        chunk_text = " ".join(chunk_sentences)
        chunk = {
            "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_{chunk_idx}",
            "chunk_text": chunk_text,
            "chunk_token_count": chunk_token_count,
            "sentence_count": len(chunk_sentences),
            "page_number": page_dict.get("page_number"),
            "file_name": page_dict.get("file_name"),
            "source": page_dict.get("source"),
        }
        chunks.append(chunk)
        chunk_idx += 1

        # Calculate overlap for next chunk
        if i < len(sentences) and overlap_tokens > 0:
            # Backtrack to create overlap
            overlap_count = 0
            overlap_start = i - 1

            while overlap_start >= 0 and overlap_count < overlap_tokens:
                overlap_count += sentence_tokens[overlap_start]
                overlap_start -= 1

            # Move i back to start of overlap
            i = max(overlap_start + 1, i - len(chunk_sentences) + 1)

    # Optionally drop fields to save memory
    if drop_text and "text" in page_dict:
        del page_dict["text"]
    if drop_sentences and "sentences" in page_dict:
        del page_dict["sentences"]

    return chunks


# ============================================================
# Batch Processing
# ============================================================

def chunk_batch(
        batch: List[Dict[str, Any]],
        target_tokens: int,
        overlap_tokens: int,
        approx_chars_per_token: int,
        drop_text: bool,
        drop_sentences: bool,
        skip_empty: bool = True,
) -> List[Dict[str, Any]]:
    """
    Process a batch of pages.

    Returns flattened list of all chunks from all pages in batch.
    """
    all_chunks = []
    for page_dict in batch:
        chunks = chunk_single_page(
            page_dict=page_dict,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            approx_chars_per_token=approx_chars_per_token,
            drop_text=drop_text,
            drop_sentences=drop_sentences,
            skip_empty=skip_empty,
        )
        all_chunks.extend(chunks)
    return all_chunks


# ============================================================
# Multiprocessing Wrapper
# ============================================================

def _chunk_batch_worker(args):
    """
    Worker function for multiprocessing.
    Unpacks arguments and calls chunk_batch.
    """
    batch, target_tokens, overlap_tokens, approx_chars_per_token, drop_text, drop_sentences, skip_empty = args
    return chunk_batch(
        batch=batch,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        approx_chars_per_token=approx_chars_per_token,
        drop_text=drop_text,
        drop_sentences=drop_sentences,
        skip_empty=skip_empty,
    )


# ============================================================
# Main Function
# ============================================================

def chunk_pages_in_batches(
        pages_and_text_list: List[Dict[str, Any]],
        batch_size: int = 32,
        target_tokens: int = 250,
        overlap_tokens: int = 50,
        approx_chars_per_token: int = 4,
        n_process: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        drop_text: bool = True,
        drop_sentences: bool = True,
        skip_empty: bool = True,  # NEW: Skip empty pages by default
        validate_input: bool = True,  # NEW: Validate input data
        log_every_percent: int = 10,
        progress_callback: Optional[Callable] = None,
) -> List[Dict[str, Any]]:
    """
    Chunk pages into token-based chunks with batching and optional multiprocessing.

    Parameters
    ----------
    pages_and_text_list : List[Dict[str, Any]]
        List of page dictionaries with 'sentences' field
    batch_size : int, optional
        Number of pages per batch (default: 32)
    target_tokens : int, optional
        Target tokens per chunk (default: 250)
    overlap_tokens : int, optional
        Overlap tokens between chunks (default: 50)
    approx_chars_per_token : int, optional
        Approximate characters per token for estimation (default: 4)
    n_process : Optional[int], optional
        Number of processes for multiprocessing (None = single-threaded)
    logger : Optional[logging.Logger], optional
        Logger instance
    drop_text : bool, optional
        Remove 'text' field from page dicts to save memory (default: True)
    drop_sentences : bool, optional
        Remove 'sentences' field from page dicts to save memory (default: True)
    skip_empty : bool, optional
        Skip pages with no sentences instead of creating empty chunks (default: True)
    validate_input : bool, optional
        Validate input data and log statistics (default: True)
    log_every_percent : int, optional
        Log progress every N percent (default: 10)
    progress_callback : Optional[Callable], optional
        Callback function(percent: int, current: int, total: int) for UI progress updates

    Returns
    -------
    List[Dict[str, Any]]
        Flattened list of all chunks across all pages

    Raises
    ------
    ValueError
        If pages_and_text_list is empty or invalid
    """
    if not pages_and_text_list:
        if logger:
            logger.warning("No pages to chunk (empty input)")
        return []

    if not isinstance(pages_and_text_list, list):
        raise TypeError("pages_and_text_list must be a list")

    # NEW: Validate input data
    if validate_input:
        validation_stats = validate_page_data(pages_and_text_list, logger)

        # Warn if most pages are empty
        if validation_stats['pages_without_sentences'] > validation_stats['total_pages'] * 0.8:
            if logger:
                logger.error("=" * 70)
                logger.error("❌ CRITICAL ERROR: 80%+ of pages have no sentences!")
                logger.error("   This will result in very few or no chunks.")
                logger.error("   Please fix your text extraction pipeline before chunking.")
                logger.error("=" * 70)

    total_pages = len(pages_and_text_list)

    if logger:
        logger.info("=" * 70)
        logger.info("STARTING TOKEN-BASED CHUNKING")
        logger.info("=" * 70)
        logger.info(f"Input: {total_pages} pages")
        logger.info(f"Target: {target_tokens} tokens/chunk, overlap={overlap_tokens} tokens")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Processes: {n_process or 1}")
        logger.info(f"Skip empty pages: {skip_empty}")
        logger.info("=" * 70)

    # Create batches
    batches = []
    for i in range(0, total_pages, batch_size):
        batch = pages_and_text_list[i:i + batch_size]
        batches.append(batch)

    if logger:
        logger.info(f"Created {len(batches)} batches (batch_size={batch_size})")

    # Decide on processing strategy
    use_multiprocessing = n_process is not None and n_process > 1

    if use_multiprocessing:
        # Multiprocessing mode
        if logger:
            logger.info(f"Using multiprocessing with {n_process} processes")

        # Prepare arguments for each batch
        batch_args = [
            (batch, target_tokens, overlap_tokens, approx_chars_per_token, drop_text, drop_sentences, skip_empty)
            for batch in batches
        ]

        all_chunks = []

        with Pool(processes=n_process) as pool:
            # Process batches in parallel
            for batch_idx, batch_chunks in enumerate(pool.imap(_chunk_batch_worker, batch_args)):
                all_chunks.extend(batch_chunks)

                # Progress logging
                percent = int(((batch_idx + 1) / len(batches)) * 100)
                current_pages = min((batch_idx + 1) * batch_size, total_pages)

                if logger and percent % log_every_percent == 0:
                    logger.info(
                        f"Progress: {percent}% ({current_pages}/{total_pages} pages, {len(all_chunks)} chunks so far)")

                if progress_callback:
                    try:
                        progress_callback(percent, current_pages, total_pages)
                    except Exception as e:
                        if logger:
                            logger.warning(f"Progress callback failed: {e}")

    else:
        # Single-threaded mode
        if logger:
            logger.info("Using single-threaded processing")

        all_chunks = []
        last_logged_percent = -1

        for batch_idx, batch in enumerate(batches):
            batch_chunks = chunk_batch(
                batch=batch,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                approx_chars_per_token=approx_chars_per_token,
                drop_text=drop_text,
                drop_sentences=drop_sentences,
                skip_empty=skip_empty,
            )
            all_chunks.extend(batch_chunks)

            # Progress logging
            percent = int(((batch_idx + 1) / len(batches)) * 100)
            current_pages = min((batch_idx + 1) * batch_size, total_pages)

            if logger and percent % log_every_percent == 0 and percent != last_logged_percent:
                logger.info(
                    f"Progress: {percent}% ({current_pages}/{total_pages} pages, {len(all_chunks)} chunks so far)")
                last_logged_percent = percent

            if progress_callback:
                try:
                    progress_callback(percent, current_pages, total_pages)
                except Exception as e:
                    if logger:
                        logger.warning(f"Progress callback failed: {e}")

    # Final statistics
    if logger:
        logger.info("=" * 70)
        logger.info("CHUNKING COMPLETE")
        logger.info("=" * 70)

        total_chunks = len(all_chunks)

        if total_chunks == 0:
            logger.error("❌ NO CHUNKS CREATED!")
            logger.error("   All pages were empty or had no sentences.")
            logger.error("   Check your text extraction pipeline.")
        else:
            total_tokens = sum(c.get("chunk_token_count", 0) for c in all_chunks)
            avg_tokens = total_tokens / total_chunks if total_chunks > 0 else 0
            avg_chunks_per_page = total_chunks / total_pages if total_pages > 0 else 0

            # Count non-empty chunks
            non_empty_chunks = sum(1 for c in all_chunks if c.get("chunk_token_count", 0) > 0)
            empty_chunks = total_chunks - non_empty_chunks

            logger.info(f"Total pages processed: {total_pages}")
            logger.info(f"Total chunks created: {total_chunks}")
            logger.info(f"  - Non-empty chunks: {non_empty_chunks}")
            logger.info(f"  - Empty chunks: {empty_chunks}")
            logger.info(f"Total tokens: {total_tokens:,}")
            logger.info(f"Avg tokens/chunk: {avg_tokens:.1f}")
            logger.info(f"Avg chunks/page: {avg_chunks_per_page:.1f}")
            logger.info("=" * 70)

    return all_chunks


# ============================================================
# Alternative: Sentence-Count Based Chunking
# ============================================================

def chunk_by_sentence_count(
        pages_and_text_list: List[Dict[str, Any]],
        sentences_per_chunk: int = 10,
        chunk_overlap: int = 2,
        logger: Optional[logging.Logger] = None,
        drop_text: bool = True,
        drop_sentences: bool = True,
        skip_empty: bool = True,  # NEW: Skip empty pages
        validate_input: bool = True,  # NEW: Validate input
) -> List[Dict[str, Any]]:
    """
    Alternative chunking strategy based on sentence count instead of token count.

    Simpler and faster, but less precise for token limits.

    Parameters
    ----------
    pages_and_text_list : List[Dict[str, Any]]
        List of page dictionaries with 'sentences' field
    sentences_per_chunk : int, optional
        Number of sentences per chunk (default: 10)
    chunk_overlap : int, optional
        Number of sentences to overlap (default: 2)
    logger : Optional[logging.Logger], optional
        Logger instance
    drop_text : bool, optional
        Remove 'text' field to save memory (default: True)
    drop_sentences : bool, optional
        Remove 'sentences' field to save memory (default: True)
    skip_empty : bool, optional
        Skip pages with no sentences (default: True)
    validate_input : bool, optional
        Validate input data (default: True)

    Returns
    -------
    List[Dict[str, Any]]
        List of chunk dictionaries
    """
    if not pages_and_text_list:
        if logger:
            logger.warning("No pages to chunk (empty input)")
        return []

    # NEW: Validate input
    if validate_input:
        validation_stats = validate_page_data(pages_and_text_list, logger)

    if logger:
        logger.info("=" * 70)
        logger.info("SENTENCE-COUNT CHUNKING")
        logger.info("=" * 70)
        logger.info(f"Pages: {len(pages_and_text_list)}")
        logger.info(f"Sentences per chunk: {sentences_per_chunk}")
        logger.info(f"Overlap: {chunk_overlap} sentences")
        logger.info(f"Skip empty: {skip_empty}")
        logger.info("=" * 70)

    all_chunks = []

    for page_dict in pages_and_text_list:
        sentences = page_dict.get("sentences", [])

        # FIXED: Skip empty pages
        if not sentences or len(sentences) == 0:
            if skip_empty:
                continue  # Skip this page
            else:
                # Create empty chunk only if requested
                chunk = {
                    "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_0",
                    "chunk_text": "",
                    "chunk_token_count": 0,
                    "sentence_count": 0,
                    "page_number": page_dict.get("page_number"),
                    "file_name": page_dict.get("file_name"),
                    "source": page_dict.get("file_path"),
                }
                all_chunks.append(chunk)
                continue

        chunk_idx = 0
        i = 0

        while i < len(sentences):
            # Take sentences_per_chunk sentences
            chunk_sents = sentences[i:i + sentences_per_chunk]
            chunk_text = " ".join(chunk_sents)

            chunk = {
                "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_{chunk_idx}",
                "chunk_text": chunk_text,
                "chunk_token_count": _count_tokens(chunk_text),
                "sentence_count": len(chunk_sents),
                "page_number": page_dict.get("page_number"),
                "file_name": page_dict.get("file_name"),
                "source": page_dict.get("file_path"),
            }
            all_chunks.append(chunk)

            # Move forward, accounting for overlap
            i += sentences_per_chunk - chunk_overlap
            chunk_idx += 1

        # Optionally drop fields
        if drop_text and "text" in page_dict:
            del page_dict["text"]
        if drop_sentences and "sentences" in page_dict:
            del page_dict["sentences"]

    if logger:
        logger.info("=" * 70)
        logger.info("CHUNKING COMPLETE")
        logger.info("=" * 70)

        total_chunks = len(all_chunks)

        if total_chunks == 0:
            logger.error("❌ NO CHUNKS CREATED!")
            logger.error("   All pages were empty.")
        else:
            avg_tokens = sum(
                c.get("chunk_token_count", 0) for c in all_chunks) / total_chunks if total_chunks > 0 else 0
            logger.info(f"Total chunks: {total_chunks}")
            logger.info(f"Avg tokens/chunk: {avg_tokens:.1f}")

        logger.info("=" * 70)

    return all_chunks


# ============================================================
# Export
# ============================================================

__all__ = [
    'chunk_pages_in_batches',
    'chunk_by_sentence_count',
    'validate_page_data',
    'count_tokens_blingfire',
    'count_tokens_whitespace',
]

# """
# token_chunker.py
#
# High-performance token-based chunking with:
# - Batch processing
# - Multiprocessing support
# - Memory optimization (drop text/sentences)
# - Progress tracking
# - BlingFire token counting
# """
#
# from __future__ import annotations
# import logging
# from typing import List, Dict, Any, Optional, Callable
# from multiprocessing import Pool, cpu_count
# from functools import partial
# import math
#
# # Try blingfire for fast token counting
# try:
#     import blingfire
#
#     _BLINGFIRE = True
# except Exception:
#     _BLINGFIRE = False
#
#
# # ============================================================
# # Token Counting Functions
# # ============================================================
#
# def count_tokens_blingfire(text: str) -> int:
#     """Fast token counting using BlingFire."""
#     if not text or not text.strip():
#         return 0
#     tokens = blingfire.text_to_words(text)
#     return len(tokens.split())
#
#
# def count_tokens_whitespace(text: str) -> int:
#     """Fallback: simple whitespace-based token counting."""
#     if not text or not text.strip():
#         return 0
#     return len(text.split())
#
#
# def estimate_tokens_by_chars(text: str, chars_per_token: int = 4) -> int:
#     """Estimate tokens based on character count (fastest, least accurate)."""
#     if not text:
#         return 0
#     return max(1, len(text) // chars_per_token)
#
#
# # Choose the best available token counter
# if _BLINGFIRE:
#     _count_tokens = count_tokens_blingfire
# else:
#     _count_tokens = count_tokens_whitespace
#
#
# # ============================================================
# # Core Chunking Logic
# # ============================================================
#
# def chunk_single_page(
#         page_dict: Dict[str, Any],
#         target_tokens: int,
#         overlap_tokens: int,
#         approx_chars_per_token: int,
#         drop_text: bool,
#         drop_sentences: bool,
# ) -> List[Dict[str, Any]]:
#     """
#     Chunk a single page's sentences into token-based chunks.
#
#     Parameters
#     ----------
#     page_dict : Dict[str, Any]
#         Page dictionary with 'sentences' field
#     target_tokens : int
#         Target number of tokens per chunk
#     overlap_tokens : int
#         Number of tokens to overlap between chunks
#     approx_chars_per_token : int
#         Approximate characters per token (for estimation)
#     drop_text : bool
#         Remove original 'text' field after chunking
#     drop_sentences : bool
#         Remove 'sentences' field after chunking
#
#     Returns
#     -------
#     List[Dict[str, Any]]
#         List of chunk dictionaries
#     """
#     sentences = page_dict.get("sentences", [])
#
#     if not sentences:
#         # Return empty chunk with metadata
#         chunk = {
#             "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_0",
#             "chunk_text": "",
#             "chunk_token_count": 0,
#             "sentence_count": 0,
#             "page_number": page_dict.get("page_number"),
#             "file_name": page_dict.get("file_name"),
#             "source": page_dict.get("source"),
#         }
#         return [chunk]
#
#     # Compute token counts for all sentences
#     sentence_tokens = [_count_tokens(s) for s in sentences]
#
#     chunks = []
#     chunk_idx = 0
#     i = 0
#
#     while i < len(sentences):
#         chunk_sentences = []
#         chunk_token_count = 0
#
#         # Build chunk up to target_tokens
#         while i < len(sentences):
#             sent = sentences[i]
#             sent_tokens = sentence_tokens[i]
#
#             # If adding this sentence would exceed target, stop (unless chunk is empty)
#             if chunk_token_count > 0 and (chunk_token_count + sent_tokens) > target_tokens:
#                 break
#
#             chunk_sentences.append(sent)
#             chunk_token_count += sent_tokens
#             i += 1
#
#             # If we've hit our target, stop
#             if chunk_token_count >= target_tokens:
#                 break
#
#         # Create chunk dictionary
#         chunk_text = " ".join(chunk_sentences)
#         chunk = {
#             "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_{chunk_idx}",
#             "chunk_text": chunk_text,
#             "chunk_token_count": chunk_token_count,
#             "sentence_count": len(chunk_sentences),
#             "page_number": page_dict.get("page_number"),
#             "file_name": page_dict.get("file_name"),
#             "source": page_dict.get("source"),
#         }
#         chunks.append(chunk)
#         chunk_idx += 1
#
#         # Calculate overlap for next chunk
#         if i < len(sentences) and overlap_tokens > 0:
#             # Backtrack to create overlap
#             overlap_count = 0
#             overlap_start = i - 1
#
#             while overlap_start >= 0 and overlap_count < overlap_tokens:
#                 overlap_count += sentence_tokens[overlap_start]
#                 overlap_start -= 1
#
#             # Move i back to start of overlap
#             i = max(overlap_start + 1, i - len(chunk_sentences) + 1)
#
#     # Optionally drop fields to save memory
#     if drop_text and "text" in page_dict:
#         del page_dict["text"]
#     if drop_sentences and "sentences" in page_dict:
#         del page_dict["sentences"]
#
#     return chunks
#
#
# # ============================================================
# # Batch Processing
# # ============================================================
#
# def chunk_batch(
#         batch: List[Dict[str, Any]],
#         target_tokens: int,
#         overlap_tokens: int,
#         approx_chars_per_token: int,
#         drop_text: bool,
#         drop_sentences: bool,
# ) -> List[Dict[str, Any]]:
#     """
#     Process a batch of pages.
#
#     Returns flattened list of all chunks from all pages in batch.
#     """
#     all_chunks = []
#     for page_dict in batch:
#         chunks = chunk_single_page(
#             page_dict=page_dict,
#             target_tokens=target_tokens,
#             overlap_tokens=overlap_tokens,
#             approx_chars_per_token=approx_chars_per_token,
#             drop_text=drop_text,
#             drop_sentences=drop_sentences,
#         )
#         all_chunks.extend(chunks)
#     return all_chunks
#
#
# # ============================================================
# # Multiprocessing Wrapper
# # ============================================================
#
# def _chunk_batch_worker(args):
#     """
#     Worker function for multiprocessing.
#     Unpacks arguments and calls chunk_batch.
#     """
#     batch, target_tokens, overlap_tokens, approx_chars_per_token, drop_text, drop_sentences = args
#     return chunk_batch(
#         batch=batch,
#         target_tokens=target_tokens,
#         overlap_tokens=overlap_tokens,
#         approx_chars_per_token=approx_chars_per_token,
#         drop_text=drop_text,
#         drop_sentences=drop_sentences,
#     )
#
#
# # ============================================================
# # Main Function
# # ============================================================
#
# def chunk_pages_in_batches(
#         pages_and_text_list: List[Dict[str, Any]],
#         batch_size: int = 32,
#         target_tokens: int = 250,
#         overlap_tokens: int = 50,
#         approx_chars_per_token: int = 4,
#         n_process: Optional[int] = None,
#         logger: Optional[logging.Logger] = None,
#         drop_text: bool = True,
#         drop_sentences: bool = True,
#         log_every_percent: int = 10,
#         progress_callback: Optional[Callable[[int, int, int], None]] = None,
# ) -> List[Dict[str, Any]]:
#     """
#     Chunk pages into token-based chunks with batch and multiprocessing support.
#
#     Parameters
#     ----------
#     pages_and_text_list : List[Dict[str, Any]]
#         List of page dictionaries with 'sentences' field
#     batch_size : int, optional
#         Number of pages to process per batch (default: 32)
#     target_tokens : int, optional
#         Target number of tokens per chunk (default: 250)
#     overlap_tokens : int, optional
#         Number of tokens to overlap between chunks (default: 50)
#     approx_chars_per_token : int, optional
#         Approximate characters per token for estimation (default: 4)
#     n_process : Optional[int], optional
#         Number of processes for multiprocessing. If None or 1, uses single-threaded.
#         If > 1, uses multiprocessing.Pool (default: None)
#     logger : Optional[logging.Logger], optional
#         Logger instance for progress messages
#     drop_text : bool, optional
#         Remove original 'text' field from page dicts to save memory (default: True)
#     drop_sentences : bool, optional
#         Remove 'sentences' field from page dicts to save memory (default: True)
#     log_every_percent : int, optional
#         Log progress every N percent (default: 10)
#     progress_callback : Optional[Callable], optional
#         Callback function(percent: int, current: int, total: int) for UI progress updates
#
#     Returns
#     -------
#     List[Dict[str, Any]]
#         Flattened list of all chunks across all pages
#
#     Raises
#     ------
#     ValueError
#         If pages_and_text_list is empty or invalid
#     """
#     if not pages_and_text_list:
#         if logger:
#             logger.warning("No pages to chunk (empty input)")
#         return []
#
#     if not isinstance(pages_and_text_list, list):
#         raise TypeError("pages_and_text_list must be a list")
#
#     total_pages = len(pages_and_text_list)
#
#     if logger:
#         logger.info(
#             f"Starting chunking: {total_pages} pages | "
#             f"target={target_tokens} tokens, overlap={overlap_tokens} tokens | "
#             f"batch_size={batch_size}, n_process={n_process or 1}"
#         )
#
#     # Create batches
#     batches = []
#     for i in range(0, total_pages, batch_size):
#         batch = pages_and_text_list[i:i + batch_size]
#         batches.append(batch)
#
#     if logger:
#         logger.info(f"Created {len(batches)} batches (batch_size={batch_size})")
#
#     # Decide on processing strategy
#     use_multiprocessing = n_process is not None and n_process > 1
#
#     if use_multiprocessing:
#         # Multiprocessing mode
#         if logger:
#             logger.info(f"Using multiprocessing with {n_process} processes")
#
#         # Prepare arguments for each batch
#         batch_args = [
#             (batch, target_tokens, overlap_tokens, approx_chars_per_token, drop_text, drop_sentences)
#             for batch in batches
#         ]
#
#         all_chunks = []
#
#         with Pool(processes=n_process) as pool:
#             # Process batches in parallel
#             for batch_idx, batch_chunks in enumerate(pool.imap(_chunk_batch_worker, batch_args)):
#                 all_chunks.extend(batch_chunks)
#
#                 # Progress logging
#                 percent = int(((batch_idx + 1) / len(batches)) * 100)
#                 current_pages = min((batch_idx + 1) * batch_size, total_pages)
#
#                 if logger and percent % log_every_percent == 0:
#                     logger.info(
#                         f"Progress: {percent}% ({current_pages}/{total_pages} pages, {len(all_chunks)} chunks so far)")
#
#                 if progress_callback:
#                     try:
#                         progress_callback(percent, current_pages, total_pages)
#                     except Exception as e:
#                         if logger:
#                             logger.warning(f"Progress callback failed: {e}")
#
#     else:
#         # Single-threaded mode
#         if logger:
#             logger.info("Using single-threaded processing")
#
#         all_chunks = []
#         last_logged_percent = -1
#
#         for batch_idx, batch in enumerate(batches):
#             batch_chunks = chunk_batch(
#                 batch=batch,
#                 target_tokens=target_tokens,
#                 overlap_tokens=overlap_tokens,
#                 approx_chars_per_token=approx_chars_per_token,
#                 drop_text=drop_text,
#                 drop_sentences=drop_sentences,
#             )
#             all_chunks.extend(batch_chunks)
#
#             # Progress logging
#             percent = int(((batch_idx + 1) / len(batches)) * 100)
#             current_pages = min((batch_idx + 1) * batch_size, total_pages)
#
#             if logger and percent % log_every_percent == 0 and percent != last_logged_percent:
#                 logger.info(
#                     f"Progress: {percent}% ({current_pages}/{total_pages} pages, {len(all_chunks)} chunks so far)")
#                 last_logged_percent = percent
#
#             if progress_callback:
#                 try:
#                     progress_callback(percent, current_pages, total_pages)
#                 except Exception as e:
#                     if logger:
#                         logger.warning(f"Progress callback failed: {e}")
#
#     # Final statistics
#     if logger:
#         total_chunks = len(all_chunks)
#         total_tokens = sum(c.get("chunk_token_count", 0) for c in all_chunks)
#         avg_tokens = total_tokens / total_chunks if total_chunks > 0 else 0
#         avg_chunks_per_page = total_chunks / total_pages if total_pages > 0 else 0
#
#         logger.info(
#             f"[SUCCESS] Chunking complete: "
#             f"{total_pages} pages → {total_chunks} chunks | "
#             f"Total tokens: {total_tokens:,} | "
#             f"Avg: {avg_tokens:.1f} tokens/chunk, {avg_chunks_per_page:.1f} chunks/page"
#         )
#
#     return all_chunks
#
#
# # ============================================================
# # Alternative: Sentence-Count Based Chunking
# # ============================================================
#
# def chunk_by_sentence_count(
#         pages_and_text_list: List[Dict[str, Any]],
#         sentences_per_chunk: int = 10,
#         chunk_overlap: int = 2,
#         logger: Optional[logging.Logger] = None,
#         drop_text: bool = True,
#         drop_sentences: bool = True,
# ) -> List[Dict[str, Any]]:
#     """
#     Alternative chunking strategy based on sentence count instead of token count.
#
#     Simpler and faster, but less precise for token limits.
#
#     Parameters
#     ----------
#     pages_and_text_list : List[Dict[str, Any]]
#         List of page dictionaries with 'sentences' field
#     sentences_per_chunk : int, optional
#         Number of sentences per chunk (default: 10)
#     chunk_overlap : int, optional
#         Number of sentences to overlap (default: 2)
#     logger : Optional[logging.Logger], optional
#         Logger instance
#     drop_text : bool, optional
#         Remove 'text' field to save memory (default: True)
#     drop_sentences : bool, optional
#         Remove 'sentences' field to save memory (default: True)
#
#     Returns
#     -------
#     List[Dict[str, Any]]
#         List of chunk dictionaries
#     """
#     if not pages_and_text_list:
#         if logger:
#             logger.warning("No pages to chunk (empty input)")
#         return []
#
#     if logger:
#         logger.info(
#             f"Chunking by sentence count: {len(pages_and_text_list)} pages | "
#             f"{sentences_per_chunk} sentences/chunk, overlap={chunk_overlap}"
#         )
#
#     all_chunks = []
#
#     for page_dict in pages_and_text_list:
#         sentences = page_dict.get("sentences", [])
#
#         if not sentences:
#             # Empty page, create empty chunk
#             chunk = {
#                 "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_0",
#                 "chunk_text": "",
#                 "chunk_token_count": 0,
#                 "sentence_count": 0,
#                 "page_number": page_dict.get("page_number"),
#                 "file_name": page_dict.get("file_name"),
#                 "source": page_dict.get("file_path"),
#             }
#             all_chunks.append(chunk)
#             continue
#
#         chunk_idx = 0
#         i = 0
#
#         while i < len(sentences):
#             # Take sentences_per_chunk sentences
#             chunk_sents = sentences[i:i + sentences_per_chunk]
#             chunk_text = " ".join(chunk_sents)
#
#             chunk = {
#                 "chunk_id": f"{page_dict.get('file_name', 'unknown')}_{page_dict.get('page_number', 0)}_chunk_{chunk_idx}",
#                 "chunk_text": chunk_text,
#                 "chunk_token_count": _count_tokens(chunk_text),
#                 "sentence_count": len(chunk_sents),
#                 "page_number": page_dict.get("page_number"),
#                 "file_name": page_dict.get("file_name"),
#                 "source": page_dict.get("file_path"),
#             }
#             all_chunks.append(chunk)
#
#             # Move forward, accounting for overlap
#             i += sentences_per_chunk - chunk_overlap
#             chunk_idx += 1
#
#         # Optionally drop fields
#         if drop_text and "text" in page_dict:
#             del page_dict["text"]
#         if drop_sentences and "sentences" in page_dict:
#             del page_dict["sentences"]
#
#     if logger:
#         total_chunks = len(all_chunks)
#         avg_tokens = sum(c.get("chunk_token_count", 0) for c in all_chunks) / total_chunks if total_chunks > 0 else 0
#         logger.info(
#             f"[SUCCESS] Sentence-based chunking complete: {total_chunks} chunks | "
#             f"Avg: {avg_tokens:.1f} tokens/chunk"
#         )
#
#     return all_chunks
