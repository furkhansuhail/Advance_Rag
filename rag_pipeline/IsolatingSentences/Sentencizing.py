
from __future__ import annotations
import os
import logging
from multiprocessing import Pool, cpu_count
from typing import List, Dict, Any, Optional, Iterable, Callable

# Try blingfire if available (pip install blingfire)
try:
    import blingfire
    _BLINGFIRE = True
except Exception:
    _BLINGFIRE = False

# Optional spaCy (only used when backend="spacy")
try:
    from spacy.lang.en import English
except Exception:
    English = None  # type: ignore

def _default_progress(iterable: Iterable, total: int, desc: str):
    # Minimal, no-op progress wrapper; replace with your iter_with_progress/tqdm if you like
    for x in iterable:
        yield x

def _split_with_blingfire(text: str) -> List[str]:
    # Ultra-fast sentence splitter
    # Returns [] for empty/whitespace text
    if not text or not text.strip():
        return []
    # BlingFire returns sentences separated by \n
    s = blingfire.text_to_sentences(text)
    # Strip and drop empties
    return [line.strip() for line in s.splitlines() if line.strip()]

def _split_with_regex(text: str) -> List[str]:
    # Very fast, “good-enough” regex splitter (you can refine abbreviations)
    import re
    if not text or not text.strip():
        return []
    # Split on sentence enders followed by space/newline, keep the punctuation
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]

def _split_with_spacy_factory(n_process: int = 1, batch_size: int = 64) -> Callable[[Iterable[str], int, Callable], Iterable[List[str]]]:
    # Build a streaming splitter using spaCy sentencizer
    if English is None:
        raise RuntimeError("spaCy not installed but backend='spacy' was requested.")
    nlp = English()
    nlp.add_pipe("sentencizer")

    def _runner(texts: Iterable[str], total: int, progress):
        docs = nlp.pipe(texts, n_process=n_process, batch_size=batch_size)
        for doc in progress(docs, total=total, desc="[NLP] Sentencizing"):
            yield [str(s).strip() for s in doc.sents if str(s).strip()]

    return _runner

def sentencize_pages_fast(
    pages_and_text_list: List[Dict[str, Any]],
    logger: Optional[logging.Logger] = None,
    *,
    backend: str = "blingfire",     # "blingfire" | "spacy" | "regex"
    n_process: int = 1,             # used only for backend="spacy"
    batch_size: int = 64,           # used only for backend="spacy"
    progress=_default_progress,
    do_clean: Optional[Callable[[str], str]] = None,  # pass your clean_text_for_rag to avoid import cycles
) -> List[Dict[str, Any]]:

    """
    Faster, memory-lean sentence splitter with pluggable backends.

    - backend="blingfire": fastest (recommended for large corpora)
    - backend="spacy":     use spaCy sentencizer (parallelizable)
    - backend="regex":     lightweight pure-Python fallback

    Returns the same list, mutating each page dict to include:
    - "sentences"
    - "page_sentence_count_spacy" (kept for compatibility; it's a count regardless of backend)
    """
    if not isinstance(pages_and_text_list, list):
        raise TypeError("pages_and_text_list must be a list")

    total_pages = len(pages_and_text_list)
    if total_pages == 0:
        if logger:
            logger.warning("No pages to process for sentencizing")
        return pages_and_text_list

    if logger:
        logger.info(f"Sentencizing {total_pages} pages using backend='{backend}'")

    # Choose backend
    if backend.lower() == "blingfire":
        if not _BLINGFIRE:
            if logger:
                logger.warning("blingfire not installed; falling back to regex backend.")
            splitter = _split_with_regex
            runner = None
        else:
            splitter = _split_with_blingfire
            runner = None
    elif backend.lower() == "regex":
        splitter = _split_with_regex
        runner = None
    elif backend.lower() == "spacy":
        runner = _split_with_spacy_factory(n_process=n_process, batch_size=batch_size)
        splitter = None
    else:
        raise ValueError("backend must be one of: 'blingfire', 'spacy', 'regex'")

    # Optional: clean in-place (once)
    if do_clean is not None:
        cleaned = 0
        for item in pages_and_text_list:
            txt = item.get("text", "")
            new_txt = do_clean(txt) if (txt and isinstance(txt, str)) else ""
            item["text"] = new_txt
            if new_txt:
                cleaned += 1
        if logger:
            logger.info(f"Cleaned {cleaned}/{total_pages} pages before splitting")

    # Streaming: no big intermediate lists
    if runner is not None:
        # spaCy runner consumes an iterable of strings
        def _texts():
            for it in pages_and_text_list:
                yield it.get("text", "") or ""
        for item, sents in zip(pages_and_text_list, runner(_texts(), total_pages, progress)):
            item["sentences"] = sents
            item["page_sentence_count_spacy"] = len(sents)
    else:
        # BlingFire / Regex; simple fast loop
        for item in progress(pages_and_text_list, total=total_pages, desc="[Split] Sentences"):
            txt = item.get("text", "") or ""
            sents = splitter(txt)
            item["sentences"] = sents
            item["page_sentence_count_spacy"] = len(sents)

    if logger:
        total_sents = sum(len(it.get("sentences", [])) for it in pages_and_text_list)
        avg = total_sents / total_pages if total_pages else 0.0
        logger.info(f"[DONE] Sentencizing complete: {total_pages} pages, {total_sents} sentences (avg {avg:.1f}/page)")

    return pages_and_text_list



















































# # 2) Then call faster splitter:
# sentencize_pages_fast(
#     pages_and_text_list,
#     logger=self.logger,
#     backend="blingfire",          # try "blingfire" first; fallback "spacy" or "regex"
#     n_process=4,                  # only matters for backend="spacy"
#     batch_size=128,               # tune for your machine
#     progress=iter_with_progress,  # your existing progress wrapper
#     do_clean=clean_text_for_rag,  # optional, to clean here if not already done upstream
# )


# from typing import List, Dict, Any, Optional
# import logging
#
# from spacy.lang.en import English
# from tqdm import tqdm
# from rag_pipeline.readPDF.reading_documents import clean_text_for_rag
#
# # ============================================================
# # 📇 Streamlit Warning Suppressor
# # ============================================================
#
# def _suppress_streamlit_warnings():
#     """
#     Suppress 'missing ScriptRunContext' warnings when running outside Streamlit.
#     FIXED: Better error handling
#     """
#     try:
#         logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)
#         logging.getLogger("streamlit.runtime.scriptrunner").setLevel(logging.ERROR)
#     except Exception:
#         pass
# # Call suppression once when this module loads
# _suppress_streamlit_warnings()
#
#
# # ============================================================
# # Streamlit Context Detector
# # ============================================================
#
# def _is_streamlit_active() -> bool:
#     """Check if code is running in Streamlit context."""
#     try:
#         from streamlit.runtime.scriptrunner import get_script_run_ctx
#         return get_script_run_ctx() is not None
#     except Exception:
#         return False
#
#
# # ============================================================
# # Streamlit / tqdm Progress Wrapper
# # ============================================================
#
# def iter_with_progress(iterable, total: Optional[int], desc: str = ""):
#     """
#     Iterate with progress bar (Streamlit-aware).
#
#     FIXED: Better error handling in Streamlit mode
#     """
#     if _is_streamlit_active():
#         try:
#             import streamlit as st
#             if total is None:
#                 for x in iterable:
#                     yield x
#                 return
#             prog = st.progress(0.0, text=desc or "Working...")
#             for i, x in enumerate(iterable, 1):
#                 yield x
#                 try:
#                     prog.progress(i / total, text=f"{desc} {i}/{total}")
#                 except Exception:
#                     # Streamlit may be in invalid state
#                     pass
#             try:
#                 prog.empty()
#             except Exception:
#                 pass
#         except Exception:
#             # Fall back to regular iteration if Streamlit fails
#             yield from iterable
#     else:
#         yield from tqdm(iterable, total=total, desc=desc)
#
#
# # ============================================================
# # Main Sentencizing Function
# # ============================================================
#
# def sentencize_pages(
#         pages_and_text_list: List[Dict[str, Any]],
#         logger: Optional[logging.Logger] = None,
#         n_process: int = 4,
#         batch_size: int = 64
# ) -> List[Dict[str, Any]]:
#     """
#     Split text into sentences using spaCy's sentencizer after cleaning.
#
#     FIXED:
#     - Better error handling for individual pages
#     - Continues processing even if some pages fail
#     - More informative logging
#     - Input validation
#
#     Parameters
#     ----------
#     pages_and_text_list : List[Dict[str, Any]]
#         List of page dicts, each must have a 'text' field
#     logger : Optional[logging.Logger]
#         Logger instance for progress messages
#     n_process : int, optional
#         Number of parallel processes for spaCy (default: 4)
#     batch_size : int, optional
#         Batch size for spaCy processing (default: 64)
#
#     Returns
#     -------
#     List[Dict[str, Any]]
#         Same list with added fields:
#         - page["sentences"]: List of sentence strings
#         - page["page_sentence_count_spacy"]: Number of sentences detected
#     """
#     # FIXED: Validate input
#     if not pages_and_text_list:
#         if logger:
#             logger.warning("No pages to process for sentencizing")
#         return pages_and_text_list
#
#     if not isinstance(pages_and_text_list, list):
#         raise TypeError("pages_and_text_list must be a list")
#
#     if logger:
#         logger.info(
#             f"Starting sentencizing: {len(pages_and_text_list)} pages "
#             f"(n_process={n_process}, batch_size={batch_size})"
#         )
#
#     # FIXED: Better spaCy initialization with error handling
#     try:
#         nlp = English()
#         nlp.add_pipe("sentencizer")
#     except Exception as e:
#         if logger:
#             logger.error(f"Failed to initialize spaCy: {e}")
#         raise RuntimeError(f"spaCy initialization failed: {e}")
#
#     # Clean all texts first
#     cleaned_count = 0
#     failed_clean = 0
#
#     for i, item in enumerate(pages_and_text_list):
#         if not isinstance(item, dict):
#             if logger:
#                 logger.warning(f"Page {i} is not a dict, skipping")
#             continue
#
#         text = item.get("text", "")
#         try:
#             cleaned = clean_text_for_rag(text)
#             item["text"] = cleaned
#             if cleaned:
#                 cleaned_count += 1
#         except Exception as e:
#             failed_clean += 1
#             if logger:
#                 logger.warning(f"Failed to clean text for page {item.get('page_number', i)}: {e}")
#             item["text"] = ""
#
#     if logger:
#         logger.info(
#             f"Cleaned {cleaned_count}/{len(pages_and_text_list)} pages "
#             f"({len(pages_and_text_list) - cleaned_count} were empty)"
#         )
#         if failed_clean > 0:
#             logger.warning(f"Failed to clean {failed_clean} pages")
#
#     # Extract cleaned texts for batch processing
#     texts = [item.get("text", "") for item in pages_and_text_list]
#     sentences_lists: List[List[str]] = []
#
#     # FIXED: Better error handling in spaCy processing
#     try:
#         docs_iter = nlp.pipe(texts, n_process=n_process, batch_size=batch_size)
#
#         for doc_idx, doc in enumerate(iter_with_progress(docs_iter, total=len(texts), desc="[NLP] Sentencizing")):
#             try:
#                 sentences_lists.append([str(s).strip() for s in doc.sents])
#             except Exception as e:
#                 if logger:
#                     logger.warning(f"Failed to extract sentences from document {doc_idx}: {e}")
#                 sentences_lists.append([])  # Add empty list to maintain alignment
#
#     except Exception as e:
#         if logger:
#             logger.error(f"spaCy processing failed: {e}")
#         raise RuntimeError(f"Sentence tokenization failed: {e}")
#
#     # FIXED: Validate alignment
#     if len(sentences_lists) != len(pages_and_text_list):
#         error_msg = (
#             f"Mismatch: {len(sentences_lists)} sentence lists for "
#             f"{len(pages_and_text_list)} pages"
#         )
#         if logger:
#             logger.error(error_msg)
#         raise RuntimeError(error_msg)
#
#     # Attach sentence data to each page
#     total_sentences = 0
#     for item, sents in zip(pages_and_text_list, sentences_lists):
#         item["sentences"] = sents
#         item["page_sentence_count_spacy"] = len(sents)
#         total_sentences += len(sents)
#
#     if logger:
#         avg_sents = total_sentences / len(pages_and_text_list) if pages_and_text_list else 0
#         logger.info(
#             f"[SUCCESS] Sentencizing complete: "
#             f"{len(pages_and_text_list)} pages, {total_sentences} total sentences "
#             f"(avg: {avg_sents:.1f} sentences/page)"
#         )
#
#     return pages_and_text_list