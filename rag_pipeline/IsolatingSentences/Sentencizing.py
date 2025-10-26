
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

