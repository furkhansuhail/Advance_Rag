# token_chunker.py
# -*- coding: utf-8 -*-
"""
Batch-processing chunker with percent-based logging.

Key features:
- Processes pages in configurable batches (default: 5 pages)
- Logs progress every 10% of total pages processed (configurable)
- Yields results after each batch (stream-friendly)
- Clears memory aggressively between batches
- Stores results in a structured object for flattening
- Streamlit-friendly with progress callback support

FIXES:
- Progress callback now called correctly in main loop
- Consistent token counting
- Better memory management
"""

from __future__ import annotations

import gc
import re
import logging
import hashlib
from math import ceil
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

    FIXED: Provides stable IDs across runs for deduplication
    """
    # Create stable identifier from content
    content = f"{file_name}:{page_number}:{local_chunk_id}:{text_sample[:100]}"
    return hashlib.sha256(content.encode('utf-8')).hexdigest()[:16]


# ------------------------------------------------------------------------
# Fast sentence splitting
# ------------------------------------------------------------------------
def batch_sentence_split(
        pages_batch: List[Dict[str, Any]],
        model_name: str = "blank_en_sentencizer",
        batch_size: int = 512,
        logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """High-throughput sentence splitting for a batch of pages."""
    if not _SPACY_AVAILABLE:
        if logger:
            logger.warning("spaCy not installed. Falling back to regex sentence split.")
        return pages_batch

    try:
        if model_name == "blank_en_sentencizer":
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
        else:
            nlp = spacy.load(model_name)

        texts = [str(page.get("text", "") or "") for page in pages_batch]

        docs = list(nlp.pipe(texts, batch_size=batch_size))
        for page, doc in zip(pages_batch, docs):
            page["sentences"] = [s.text.strip() for s in doc.sents if s.text.strip()]

    except Exception as e:
        if logger:
            logger.error(f"Sentencizing error: {e}; falling back to regex split.")

    return pages_batch


# ------------------------------------------------------------------------
# Core per-page processor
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

    FIXED: More consistent token counting
    """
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


# ------------------------------------------------------------------------
# BATCH PROCESSING - Main Feature
# ------------------------------------------------------------------------
class BatchChunkProcessor:
    """
    Memory-efficient batch processor for chunking pages.

    Processes pages in configurable batches with percent-based progress logging.

    FIXED: Progress callback now properly integrated
    """

    def __init__(
            self,
            batch_size: int = 5,
            target_tokens: int = 256,
            overlap_tokens: int = 48,
            approx_chars_per_token: int = DEFAULT_APPROX_CHARS_PER_TOKEN,
            use_sentence_splitting: bool = False,
            spacy_model: str = "blank_en_sentencizer",
            drop_text: bool = True,
            drop_sentences: bool = True,
            logger: Optional[logging.Logger] = None,
    ):
        """
        Initialize the batch processor.

        Args:
            batch_size: Number of pages to process at once (1-10 recommended)
            target_tokens: Target tokens per chunk
            overlap_tokens: Overlap between chunks
            approx_chars_per_token: Char estimation for tokens
            use_sentence_splitting: Whether to use spaCy for sentence splitting
            spacy_model: Which spaCy model to use
            drop_text: Drop the 'text' field after processing
            drop_sentences: Drop the 'sentences' field after processing
            logger: Optional logger
        """
        self.batch_size = max(1, min(batch_size, 20))  # Cap at 20 for safety
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.approx_chars_per_token = approx_chars_per_token
        self.use_sentence_splitting = use_sentence_splitting
        self.spacy_model = spacy_model
        self.drop_text = drop_text
        self.drop_sentences = drop_sentences
        self.logger = logger

        # Storage for processed results
        self.processed_pages: List[Dict[str, Any]] = []
        self.total_chunks = 0
        self.total_pages_processed = 0

    def process_batch(self, pages_batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a single batch of pages.

        Args:
            pages_batch: List of page dictionaries to process

        Returns:
            List of processed pages with chunks
        """
        if not pages_batch:
            return []

        # Step 1: Sentence splitting
        if self.use_sentence_splitting:
            try:
                pages_batch = batch_sentence_split(
                    pages_batch,
                    model_name=self.spacy_model,
                    logger=self.logger
                )
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Sentence splitting failed: {e}")

        # Step 2: Process each page in the batch
        processed_batch = []
        for page in pages_batch:
            try:
                processed_page = _process_single_page(
                    page,
                    target_tokens=self.target_tokens,
                    overlap_tokens=self.overlap_tokens,
                    approx_chars_per_token=self.approx_chars_per_token,
                    drop_text=self.drop_text,
                    drop_sentences=self.drop_sentences,
                )
                processed_batch.append(processed_page)
                self.total_chunks += processed_page.get("num_chunks", 0)
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Failed to process page {page.get('page_number', '?')}: {e}")
                # Continue processing other pages

        self.total_pages_processed += len(processed_batch)

        # Force garbage collection only every 10 batches
        if self.total_pages_processed % (self.batch_size * 10) == 0:
            gc.collect()

        return processed_batch

    def process_all_pages(
            self,
            all_pages: List[Dict[str, Any]],
            store_results: bool = True,
            log_every_percent: int = 10,
            progress_callback: Optional[Callable[[int, int, int], None]] = None,
    ) -> Iterator[List[Dict[str, Any]]]:
        """
        Process all pages in batches, yielding results after each batch.

        FIXED: Progress callback is now called correctly in the main loop

        Args:
            all_pages: Complete list of pages to process
            store_results: Whether to store results in self.processed_pages
            log_every_percent: Emit a log line whenever progress crosses this % threshold (default: 10%)
            progress_callback: Optional callback(percent, pages_done, total_pages) for UI updates

        Yields:
            Processed batch of pages
        """
        total_pages = len(all_pages)

        if not total_pages:
            if self.logger:
                self.logger.warning("No pages to process")
            return

        if self.logger:
            self.logger.info(f"Processing {total_pages} pages in batches of {self.batch_size}")
            self.logger.info(f"Progress will be logged every {log_every_percent}%")

        # If we already have logging, disable tqdm visual noise
        disable_tqdm = True if self.logger else False

        next_log_threshold = log_every_percent
        last_logged_percent = 0

        # Process in batches
        for batch_start in _tqdm(
                range(0, total_pages, self.batch_size),
                desc=f"[BATCH] Processing {self.batch_size} pages at a time",
                total=ceil(total_pages / self.batch_size) if total_pages else 0,
                disable=disable_tqdm,
        ):
            batch_end = min(batch_start + self.batch_size, total_pages)
            pages_batch = all_pages[batch_start:batch_end]

            # Process this batch
            processed_batch = self.process_batch(pages_batch)

            # Store if requested
            if store_results:
                self.processed_pages.extend(processed_batch)

            # Yield the batch for immediate use/storage
            yield processed_batch

            # Calculate current progress
            processed_pages = self.total_pages_processed
            current_percent = int((processed_pages / total_pages) * 100) if total_pages > 0 else 100

            # FIXED: Call progress callback in main loop, not nested
            if progress_callback:
                try:
                    progress_callback(current_percent, processed_pages, total_pages)
                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"Progress callback failed: {e}")

            # Log when crossing thresholds
            while current_percent >= next_log_threshold and next_log_threshold <= 100:
                if current_percent != last_logged_percent:
                    if self.logger:
                        self.logger.info(
                            f"📊 Chunking progress: {next_log_threshold}% complete "
                            f"({processed_pages}/{total_pages} pages, {self.total_chunks} chunks)"
                        )
                    last_logged_percent = next_log_threshold
                next_log_threshold += log_every_percent

            # Clear the batch from memory
            del pages_batch
            del processed_batch

        # Final 100% log
        if self.logger and last_logged_percent < 100:
            self.logger.info(
                f"✅ Chunking complete: 100% "
                f"({self.total_pages_processed}/{total_pages} pages, "
                f"{self.total_chunks} chunks)"
            )

        # Final progress callback
        if progress_callback:
            try:
                progress_callback(100, self.total_pages_processed, total_pages)
            except Exception:
                pass

    def get_all_results(self) -> List[Dict[str, Any]]:
        """Get all stored processed pages."""
        return self.processed_pages

    def flatten_chunks(self) -> List[Dict[str, Any]]:
        """Flatten all chunks from processed pages into a single list."""
        return flatten_chunks(self.processed_pages)

    def clear_results(self):
        """Clear stored results to free memory."""
        self.processed_pages.clear()
        self.total_chunks = 0
        self.total_pages_processed = 0
        gc.collect()


# ------------------------------------------------------------------------
# Convenience function for quick batch processing
# ------------------------------------------------------------------------
def chunk_pages_in_batches(
        pages_and_text_list: List[Dict[str, Any]],
        batch_size: int = 5,
        target_tokens: int = 256,
        overlap_tokens: int = 48,
        approx_chars_per_token: int = DEFAULT_APPROX_CHARS_PER_TOKEN,
        logger: Optional[logging.Logger] = None,
        drop_text: bool = True,
        drop_sentences: bool = True,
        log_every_percent: int = 10,
        progress_callback: Optional[Callable[[int, int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Convenience function to process pages in batches.

    Args:
        pages_and_text_list: List of pages to process
        batch_size: Pages per batch (1-10 recommended for large documents)
        target_tokens: Target tokens per chunk
        overlap_tokens: Overlap between chunks
        approx_chars_per_token: Char estimation
        logger: Optional logger
        drop_text: Drop 'text' field after processing
        drop_sentences: Drop 'sentences' field after processing
        log_every_percent: Log progress every N% (default: 10)
        progress_callback: Optional callback(percent, current, total) for UI updates

    Returns:
        List of all processed pages
    """
    processor = BatchChunkProcessor(
        batch_size=batch_size,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        approx_chars_per_token=approx_chars_per_token,
        drop_text=drop_text,
        drop_sentences=drop_sentences,
        logger=logger,
    )

    # Process all batches with percent-based logging
    for _ in processor.process_all_pages(
            pages_and_text_list,
            store_results=True,
            log_every_percent=log_every_percent,
            progress_callback=progress_callback,
    ):
        pass  # Results are stored in processor

    return processor.get_all_results()


# ------------------------------------------------------------------------
# Flattening utility
# ------------------------------------------------------------------------
def flatten_chunks(pages_and_text_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Flatten page['sentence_chunks'] into a global list of chunk records.

    FIXED: Now generates stable chunk IDs
    """
    records: List[Dict[str, Any]] = []
    global_id = 0

    for p in pages_and_text_list:
        file_name = p.get("file_name", "unknown")
        page_number = p.get("page_number", 0)

        for c in (p.get("sentence_chunks") or []):
            text = c.get("text_chunk", "")
            local_id = c.get("local_chunk_id", 0)

            # Generate stable chunk ID
            stable_id = _generate_chunk_id(file_name, page_number, local_id, text)

            rec = {
                "global_chunk_id": global_id,
                "stable_chunk_id": stable_id,  # NEW: Stable ID for deduplication
                "file_name": file_name,
                "page_number": page_number,
                "local_chunk_id": local_id,
                "text": text,
                "token_count": c.get("token_count", c.get("token_estimate", 0)),
                "start_sentence_index": c.get("start_sentence_index"),
                "end_sentence_index": c.get("end_sentence_index"),
                "char_count": c.get("char_count"),
                "word_count": c.get("word_count"),
            }
            records.append(rec)
            global_id += 1

    return records


__all__ = [
    "BatchChunkProcessor",
    "chunk_pages_in_batches",
    "flatten_chunks",
]