# token_chunker.py
# -*- coding: utf-8 -*-
"""
FIXED: Batch-processing chunker WITH MULTIPROCESSING support.

Key features:
- ✅ MULTIPROCESSING: Parallel chunking across multiple CPU cores
- Processes pages in configurable batches (default: 5 pages)
- Logs progress every 10% of total pages processed (configurable)
- Memory-efficient processing
- Stable chunk ID generation
- Streamlit-friendly with progress callback support

MAJOR CHANGES:
- Added multiprocessing.Pool for parallel page processing
- Auto-detects CPU count
- Falls back to single-threaded if needed
- Progress callback properly integrated
"""

from __future__ import annotations

import gc
import re
import logging
import hashlib
from math import ceil
from multiprocessing import Pool, cpu_count
from functools import partial
from typing import List, Dict, Any, Optional, Iterator, Callable

# --- SAFE TQDM IMPORT ---
try:
    from tqdm.auto import tqdm as _tqdm
except Exception:
    import tqdm as _tqdm_mod

    _tqdm = getattr(_tqdm_mod, "tqdm", None) or _tqdm_mod

# --- Optional tiktoken ---
try:
    import tiktoken

    _enc = tiktoken.get_encoding("cl100k_base")
    _TIKTOKEN_AVAILABLE = True
except Exception:
    _enc = None
    _TIKTOKEN_AVAILABLE = False

# --- Optional spaCy ---
try:
    import spacy

    _SPACY_AVAILABLE = True
except Exception:
    _SPACY_AVAILABLE = False

# ------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------
DEFAULT_APPROX_CHARS_PER_TOKEN = 4


# ------------------------------------------------------------------------
# Token utilities
# ------------------------------------------------------------------------
def _token_lens_batch(texts: List[str], approx_chars_per_token: int) -> List[int]:
    """Fast batched token counts using tiktoken; falls back to char-based estimate."""
    if _TIKTOKEN_AVAILABLE and _enc is not None:
        try:
            encode_batch = getattr(_enc, "encode_ordinary_batch", None) or getattr(_enc, "encode_batch", None)
            if encode_batch is not None:
                return [len(toks) for toks in encode_batch(texts)]
        except Exception:
            pass
    k = max(1, int(approx_chars_per_token))
    return [(len(t) + k - 1) // k for t in texts]


def _token_len(text: str, approx_chars_per_token: int) -> int:
    """Single-string token length."""
    if _TIKTOKEN_AVAILABLE and _enc is not None:
        try:
            return len(_enc.encode(text))
        except Exception:
            pass
    k = max(1, int(approx_chars_per_token))
    return (len(text) + k - 1) // k


# ------------------------------------------------------------------------
# Sentence utilities
# ------------------------------------------------------------------------
def _ensure_sentences(page: Dict[str, Any]) -> List[str]:
    """Ensure page['sentences'] exists; otherwise split page['text'] with a light regex."""
    sents = page.get("sentences") or []
    if sents:
        return [str(s).strip() for s in sents if str(s).strip()]
    txt = str(page.get("text", "") or "")
    if not txt.strip():
        return []
    rough = re.split(r'(?<=[.!?])\s+', txt)
    return [s.strip() for s in rough if s.strip()]


# ------------------------------------------------------------------------
# Stable chunk ID generation
# ------------------------------------------------------------------------
def _generate_chunk_id(file_name: str, page_number: int, local_chunk_id: int, text_sample: str) -> str:
    """
    Generate a stable, unique chunk ID based on content.

    Provides stable IDs across runs for deduplication.
    """
    content = f"{file_name}:{page_number}:{local_chunk_id}:{text_sample[:100]}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]


# ------------------------------------------------------------------------
# Core per-page processor (MULTIPROCESSING WORKER)
# ------------------------------------------------------------------------
def _process_single_page(
        page: Dict[str, Any],
        target_tokens: int,
        overlap_tokens: int,
        approx_chars_per_token: int,
        drop_text: bool,
        drop_sentences: bool,
) -> Dict[str, Any]:
    """
    Chunk a single page into token-budgeted sentence chunks.

    This function is called by multiprocessing workers, so it must:
    - Be picklable (no local functions or lambdas)
    - Return a complete result (no side effects)
    - Handle its own errors gracefully
    """
    try:
        sents = _ensure_sentences(page)
        page["page_sentence_count"] = len(sents)
        page["sentence_chunks"] = []

        if not sents:
            page["num_chunks"] = 0
            if drop_sentences:
                page.pop("sentences", None)
            if drop_text:
                page.pop("text", None)
            return page

        sent_tokens = _token_lens_batch(sents, approx_chars_per_token)

        buf_indices: List[int] = []
        buf_tok = 0
        local_id = 0
        chunks: List[Dict[str, Any]] = []

        i = 0
        while i < len(sents):
            s_tok = sent_tokens[i]

            # If a single sentence exceeds target, emit it alone
            if s_tok > target_tokens and not buf_indices:
                chunk_text = sents[i].strip()
                if chunk_text:
                    chunks.append({
                        "local_chunk_id": local_id,
                        "text_chunk": chunk_text,
                        "token_estimate": s_tok,
                        "token_count": s_tok,
                        "num_sentences": 1,
                        "start_sentence_index": i,
                        "end_sentence_index": i + 1,
                        "char_count": len(chunk_text),
                        "word_count": len(chunk_text.split()),
                    })
                    local_id += 1
                i += 1
                continue

            # Pack sentences until soft cap
            if (buf_tok + s_tok) <= target_tokens or not buf_indices:
                buf_indices.append(i)
                buf_tok += s_tok
                i += 1
                continue

            # Emit current buffer as a chunk
            chunk_text = " ".join(sents[idx] for idx in buf_indices).strip()
            if chunk_text:
                chunks.append({
                    "local_chunk_id": local_id,
                    "text_chunk": chunk_text,
                    "token_estimate": buf_tok,
                    "token_count": buf_tok,
                    "num_sentences": len(buf_indices),
                    "start_sentence_index": buf_indices[0],
                    "end_sentence_index": buf_indices[-1] + 1,
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                })
                local_id += 1

            # Build overlap
            tmp: List[int] = []
            overlap_tok = 0
            for j in range(len(buf_indices) - 1, -1, -1):
                idx = buf_indices[j]
                tok = sent_tokens[idx]
                if overlap_tok + tok <= overlap_tokens:
                    tmp.insert(0, idx)
                    overlap_tok += tok
                else:
                    break

            buf_indices = tmp
            buf_tok = overlap_tok

        # Final buffer
        if buf_indices:
            chunk_text = " ".join(sents[idx] for idx in buf_indices).strip()
            if chunk_text:
                chunks.append({
                    "local_chunk_id": local_id,
                    "text_chunk": chunk_text,
                    "token_estimate": buf_tok,
                    "token_count": buf_tok,
                    "num_sentences": len(buf_indices),
                    "start_sentence_index": buf_indices[0],
                    "end_sentence_index": buf_indices[-1] + 1,
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                })

        page["sentence_chunks"] = chunks
        page["num_chunks"] = len(chunks)

        # Drop heavy fields
        if drop_sentences:
            page.pop("sentences", None)
        if drop_text:
            page.pop("text", None)

        return page

    except Exception as e:
        # If processing fails, return the page with error marker
        page["sentence_chunks"] = []
        page["num_chunks"] = 0
        page["processing_error"] = str(e)
        return page


# ------------------------------------------------------------------------
# MULTIPROCESSING CHUNKER - Main Function
# ------------------------------------------------------------------------
def chunk_pages_in_batches(
        pages_and_text_list: List[Dict[str, Any]],
        batch_size: int = 5,
        target_tokens: int = 256,
        overlap_tokens: int = 48,
        approx_chars_per_token: int = DEFAULT_APPROX_CHARS_PER_TOKEN,
        n_process: Optional[int] = None,  # ← NEW: Multiprocessing support
        logger: Optional[logging.Logger] = None,
        drop_text: bool = True,
        drop_sentences: bool = True,
        log_every_percent: int = 10,
        progress_callback: Optional[Callable[[int, int, int], None]] = None) -> List[Dict[str, Any]]:
    """
    Convenience function to process pages in batches WITH MULTIPROCESSING.

    NEW FEATURE: Parallel processing across multiple CPU cores!

    Args:
        pages_and_text_list: List of pages to process
        batch_size: Pages per batch (used for progress tracking)
        target_tokens: Target tokens per chunk
        overlap_tokens: Overlap between chunks
        approx_chars_per_token: Char estimation
        n_process: Number of parallel processes (None = auto-detect)
        logger: Optional logger
        drop_text: Drop 'text' field after processing
        drop_sentences: Drop 'sentences' field after processing
        log_every_percent: Log progress every N% (default: 10)
        progress_callback: Optional callback(percent, current, total) for UI updates

    Returns:
        List of all processed pages
    """
    print("pages_and_text_list", pages_and_text_list)
    print("batch size",batch_size)
    print("target_tokens", target_tokens)
    print("overlap_tokens", overlap_tokens)
    print("approx_chars_per_token", approx_chars_per_token)
    print("n_process", n_process)
    print("logger", logger)
    print("drop_text", drop_text)
    print("drop_sentences", drop_sentences)
    print("log_every_percent", log_every_percent)
    print("progress_callback", progress_callback)

    return "Testing"


#     if not pages_and_text_list:
#         if logger:
#             logger.warning("No pages to chunk")
#         return []
#
#     total_pages = len(pages_and_text_list)
#
#     # Auto-detect n_process
#     if n_process is None:
#         n_process = max(1, cpu_count() - 1)
#     else:
#         n_process = max(1, min(n_process, cpu_count()))
#
#     # Decide whether to use multiprocessing
#     use_multiprocessing = n_process > 1 and total_pages > 10
#
#     if logger:
#         if use_multiprocessing:
#             logger.info(f"🚀 Chunking {total_pages} pages using {n_process} parallel processes")
#         else:
#             logger.info(f"Chunking {total_pages} pages (single-threaded)")
#
#     # ==================================================================
#     # MULTIPROCESSING MODE
#     # ==================================================================
#     if use_multiprocessing:
#         try:
#             # Create worker function with fixed parameters
#             worker_func = partial(
#                 _process_single_page,
#                 target_tokens=target_tokens,
#                 overlap_tokens=overlap_tokens,
#                 approx_chars_per_token=approx_chars_per_token,
#                 drop_text=drop_text,
#                 drop_sentences=drop_sentences,
#             )
#
#             # Calculate optimal chunksize for work distribution
#             chunksize = max(1, total_pages // (n_process * 4))
#
#             if logger:
#                 logger.info(f"Using chunksize={chunksize} for work distribution")
#
#             results: List[Dict[str, Any]] = []
#             total_chunks = 0
#             next_log_threshold = log_every_percent
#             last_logged_percent = 0
#
#             # Process with multiprocessing pool
#             with Pool(processes=n_process) as pool:
#                 # imap returns results in order, processes in parallel
#                 imap_iter = pool.imap(worker_func, pages_and_text_list, chunksize=chunksize)
#
#                 for i, result in enumerate(imap_iter, 1):
#                     results.append(result)
#                     total_chunks += result.get("num_chunks", 0)
#
#                     # Calculate progress
#                     current_percent = int((i / total_pages) * 100)
#
#                     # Progress callback (throttled for performance)
#                     if progress_callback and i % 5 == 0:
#                         try:
#                             progress_callback(current_percent, i, total_pages)
#                         except Exception as e:
#                             if logger:
#                                 logger.warning(f"Progress callback failed: {e}")
#
#                     # Percent-based logging
#                     while current_percent >= next_log_threshold and next_log_threshold <= 100:
#                         if current_percent != last_logged_percent:
#                             if logger:
#                                 logger.info(
#                                     f"📊 Chunking progress: {next_log_threshold}% complete "
#                                     f"({i}/{total_pages} pages, {total_chunks} chunks)"
#                                 )
#                             last_logged_percent = next_log_threshold
#                         next_log_threshold += log_every_percent
#
#             # Final progress callback
#             if progress_callback:
#                 try:
#                     progress_callback(100, total_pages, total_pages)
#                 except Exception:
#                     pass
#
#             # Final log
#             if logger:
#                 errors = sum(1 for p in results if "processing_error" in p)
#                 if errors > 0:
#                     logger.warning(f"⚠️ {errors} pages had processing errors")
#                 logger.info(
#                     f"✅ Chunking complete: {total_pages} pages → {total_chunks} chunks "
#                     f"(avg: {total_chunks / total_pages:.1f} chunks/page)"
#                 )
#
#             return results
#
#         except Exception as e:
#             if logger:
#                 logger.error(f"Multiprocessing failed: {e}, falling back to single-threaded")
#             # Fall through to single-threaded mode
#             use_multiprocessing = False
#
#     # ==================================================================
#     # SINGLE-THREADED MODE (Fallback)
#     # ==================================================================
#     if not use_multiprocessing:
#         if logger:
#             logger.info("Processing in single-threaded mode")
#
#         processor = BatchChunkProcessor(
#             batch_size=batch_size,
#             target_tokens=target_tokens,
#             overlap_tokens=overlap_tokens,
#             approx_chars_per_token=approx_chars_per_token,
#             drop_text=drop_text,
#             drop_sentences=drop_sentences,
#             logger=logger,
#         )
#
#         # Process all batches
#         for _ in processor.process_all_pages(
#                 pages_and_text_list,
#                 store_results=True,
#                 log_every_percent=log_every_percent,
#                 progress_callback=progress_callback,
#         ):
#             pass
#
#         return processor.get_all_results()
#
#
# # ------------------------------------------------------------------------
# # BATCH PROCESSING - Legacy single-threaded processor
# # ------------------------------------------------------------------------
# class BatchChunkProcessor:
#     """
#     Memory-efficient batch processor for chunking pages (single-threaded).
#
#     NOTE: This is kept for backward compatibility and fallback.
#     For better performance, use chunk_pages_in_batches with n_process > 1.
#     """
#
#     def __init__(
#             self,
#             batch_size: int = 5,
#             target_tokens: int = 256,
#             overlap_tokens: int = 48,
#             approx_chars_per_token: int = DEFAULT_APPROX_CHARS_PER_TOKEN,
#             use_sentence_splitting: bool = False,
#             spacy_model: str = "blank_en_sentencizer",
#             drop_text: bool = True,
#             drop_sentences: bool = True,
#             logger: Optional[logging.Logger] = None,
#     ):
#         """Initialize the batch processor."""
#         self.batch_size = max(1, min(batch_size, 20))
#         self.target_tokens = target_tokens
#         self.overlap_tokens = overlap_tokens
#         self.approx_chars_per_token = approx_chars_per_token
#         self.use_sentence_splitting = use_sentence_splitting
#         self.spacy_model = spacy_model
#         self.drop_text = drop_text
#         self.drop_sentences = drop_sentences
#         self.logger = logger
#
#         self.processed_pages: List[Dict[str, Any]] = []
#         self.total_chunks = 0
#         self.total_pages_processed = 0
#
#     def process_batch(self, pages_batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
#         """Process a single batch of pages."""
#         if not pages_batch:
#             return []
#
#         processed_batch = []
#         for page in pages_batch:
#             try:
#                 processed_page = _process_single_page(
#                     page,
#                     target_tokens=self.target_tokens,
#                     overlap_tokens=self.overlap_tokens,
#                     approx_chars_per_token=self.approx_chars_per_token,
#                     drop_text=self.drop_text,
#                     drop_sentences=self.drop_sentences,
#                 )
#                 processed_batch.append(processed_page)
#                 self.total_chunks += processed_page.get("num_chunks", 0)
#             except Exception as e:
#                 if self.logger:
#                     self.logger.error(f"Failed to process page {page.get('page_number', '?')}: {e}")
#
#         self.total_pages_processed += len(processed_batch)
#
#         if self.total_pages_processed % (self.batch_size * 10) == 0:
#             gc.collect()
#
#         return processed_batch
#
#     def process_all_pages(
#             self,
#             all_pages: List[Dict[str, Any]],
#             store_results: bool = True,
#             log_every_percent: int = 10,
#             progress_callback: Optional[Callable[[int, int, int], None]] = None,
#     ) -> Iterator[List[Dict[str, Any]]]:
#         """Process all pages in batches."""
#         total_pages = len(all_pages)
#
#         if not total_pages:
#             if self.logger:
#                 self.logger.warning("No pages to process")
#             return
#
#         if self.logger:
#             self.logger.info(f"Processing {total_pages} pages in batches of {self.batch_size}")
#
#         disable_tqdm = True if self.logger else False
#         next_log_threshold = log_every_percent
#         last_logged_percent = 0
#
#         for batch_start in _tqdm(
#                 range(0, total_pages, self.batch_size),
#                 desc=f"[BATCH] Processing {self.batch_size} pages at a time",
#                 total=ceil(total_pages / self.batch_size) if total_pages else 0,
#                 disable=disable_tqdm,
#         ):
#             batch_end = min(batch_start + self.batch_size, total_pages)
#             pages_batch = all_pages[batch_start:batch_end]
#
#             processed_batch = self.process_batch(pages_batch)
#
#             if store_results:
#                 self.processed_pages.extend(processed_batch)
#
#             yield processed_batch
#
#             processed_pages = self.total_pages_processed
#             current_percent = int((processed_pages / total_pages) * 100) if total_pages > 0 else 100
#
#             if progress_callback:
#                 try:
#                     progress_callback(current_percent, processed_pages, total_pages)
#                 except Exception as e:
#                     if self.logger:
#                         self.logger.warning(f"Progress callback failed: {e}")
#
#             while current_percent >= next_log_threshold and next_log_threshold <= 100:
#                 if current_percent != last_logged_percent:
#                     if self.logger:
#                         self.logger.info(
#                             f"📊 Chunking progress: {next_log_threshold}% complete "
#                             f"({processed_pages}/{total_pages} pages, {self.total_chunks} chunks)"
#                         )
#                     last_logged_percent = next_log_threshold
#                 next_log_threshold += log_every_percent
#
#             del pages_batch
#             del processed_batch
#
#         if self.logger and last_logged_percent < 100:
#             self.logger.info(
#                 f"✅ Chunking complete: 100% "
#                 f"({self.total_pages_processed}/{total_pages} pages, "
#                 f"{self.total_chunks} chunks)"
#             )
#
#         if progress_callback:
#             try:
#                 progress_callback(100, self.total_pages_processed, total_pages)
#             except Exception:
#                 pass
#
#     def get_all_results(self) -> List[Dict[str, Any]]:
#         """Get all stored processed pages."""
#         return self.processed_pages
#
#     def flatten_chunks(self) -> List[Dict[str, Any]]:
#         """Flatten all chunks from processed pages into a single list."""
#         return flatten_chunks(self.processed_pages)
#
#     def clear_results(self):
#         """Clear stored results to free memory."""
#         self.processed_pages.clear()
#         self.total_chunks = 0
#         self.total_pages_processed = 0
#         gc.collect()
#
#
# # ------------------------------------------------------------------------
# # Flattening utility
# # ------------------------------------------------------------------------
# def flatten_chunks(pages_and_text_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
#     """
#     Flatten page['sentence_chunks'] into a global list of chunk records.
#
#     Generates stable chunk IDs for deduplication.
#     """
#     records: List[Dict[str, Any]] = []
#     global_id = 0
#
#     for p in pages_and_text_list:
#         file_name = p.get("file_name", "unknown")
#         page_number = p.get("page_number", 0)
#
#         for c in (p.get("sentence_chunks") or []):
#             text = c.get("text_chunk", "")
#             local_id = c.get("local_chunk_id", 0)
#
#             # Generate stable chunk ID
#             stable_id = _generate_chunk_id(file_name, page_number, local_id, text)
#
#             rec = {
#                 "global_chunk_id": global_id,
#                 "stable_chunk_id": stable_id,
#                 "file_name": file_name,
#                 "page_number": page_number,
#                 "local_chunk_id": local_id,
#                 "text": text,
#                 "token_count": c.get("token_count", c.get("token_estimate", 0)),
#                 "start_sentence_index": c.get("start_sentence_index"),
#                 "end_sentence_index": c.get("end_sentence_index"),
#                 "char_count": c.get("char_count"),
#                 "word_count": c.get("word_count"),
#             }
#             records.append(rec)
#             global_id += 1
#
#     return records
#
#
# __all__ = [
#     "BatchChunkProcessor",
#     "chunk_pages_in_batches",
#     "flatten_chunks",
# ]
#
