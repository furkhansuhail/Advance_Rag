from tqdm import tqdm
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging, random, numpy as np, re, math, pandas as pd,  unicodedata


# Precompiled regexes (faster in loops)
_RE_CTRL = re.compile(r'[\x01-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]')
_RE_WS = re.compile(r'\s+')
_RE_NL3PLUS = re.compile(r'\n\s*\n\s*\n+')
_RE_PARA = re.compile(r'\n\s*\n')
# De-hyphenate only when a hyphen is followed by a line break, not for words like e-mail
_RE_DEHYPH = re.compile(r'(?<=\w)-\s*\n\s*(?=\w)')

# A rarer paragraph sentinel (record separator symbol) that won’t collide with normal text
DEFAULT_PARA_TOKEN = " ␞ "  # U+241E; change if you prefer '\n\n' downstream

_CP1252_REPL = {
    '\x91': "'", '\x92': "'", '\x93': '"', '\x94': '"',
    '\x95': '•', '\x96': '–',  # en dash
    '\x97': '—',               # em dash
    '\x85': '…',               # ellipsis
    '\x99': '™',
}

# --- SAFE TQDM IMPORT ---
try:
    from tqdm.auto import tqdm as _tqdm
except Exception:
    import tqdm as _tqdm_mod
    _tqdm = getattr(_tqdm_mod, "tqdm", None) or _tqdm_mod


def _try_import_fitz():
    """Lazy-load PyMuPDF (fitz) with a helpful error if it's missing."""
    try:
        import fitz  # PyMuPDF
    except Exception as e:
        raise ImportError(
            "PyMuPDF (package name: 'pymupdf') is required for PDF reading. "
            "Install with: pip install pymupdf"
        ) from e
    return fitz

def ensure_defaults(approx_chars_per_token: Optional[int]) -> int:
    """
    Backstop for older cached instances (e.g., Streamlit hot-reload).
    Returns a safe approx_chars_per_token value.
    """
    if not approx_chars_per_token or approx_chars_per_token <= 0:
        return 4
    return approx_chars_per_token

def read_pdf_files(pdf_paths: List[Path], *, approx_chars_per_token: Optional[int] = None, logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    """
    Read and process PDF files with robust error handling.

    Parameters
    ----------
    pdf_paths : List[Path]
        List of PDF file/folder paths to process. Folders are expanded recursively to *.pdf.
    approx_chars_per_token : Optional[int]
        Approximate number of characters per token used to estimate token counts. Defaults to 4.
    logger : Optional[logging.Logger]
        Logger instance for progress messages.

    Returns
    -------
    List[Dict[str, Any]]
        List of page records, each containing text and metadata.
    """

    if logger:
        logger.info("=" * 60)
        logger.info("STEP 1: Reading PDF Files")
        logger.info("=" * 60)

    approx_chars_per_token = ensure_defaults(approx_chars_per_token)

    fitz = _try_import_fitz()
    pages_and_text_list: List[Dict[str, Any]] = []

    # Expand folders → PDFs
    expanded: List[Path] = []
    for p in pdf_paths:
        if p.is_dir():
            expanded += list(p.rglob("*.pdf"))
        else:
            expanded.append(p)

    expanded = [p for p in expanded if p.exists() and p.suffix.lower() == ".pdf"]
    if not expanded:
        raise FileNotFoundError("No valid PDFs provided.")

    for file_path in expanded:
        with fitz.open(str(file_path)) as doc:
            iterator = _tqdm(
                enumerate(doc, start=1),
                total=doc.page_count,
                desc=f"[READ] {file_path.name}",
                unit="page",
            )
            for idx, page in iterator:
                raw = page.get_text("text") or ""
                text = clean_text_for_rag(raw)

                char_count = len(text)
                word_count = len(text.split())
                sentence_count = len([s for s in re.split(r"[.!?]\s+", text) if s])

                approx = approx_chars_per_token if approx_chars_per_token > 0 else 4
                token_estimate = int(math.ceil(char_count / approx))

                pages_and_text_list.append({
                    "file_name": file_path.name,
                    "file_path": str(file_path),
                    "page_number": idx,
                    "text": text,
                    "page_char_count": char_count,
                    "page_word_count": word_count,
                    "page_sentence_count_raw": sentence_count,
                    "page_token_count": token_estimate,
                    "is_empty": (char_count == 0),
                })

    if logger:
        logger.info(f"Loaded {len(pages_and_text_list)} pages from {len(expanded)} PDF(s).")

    return pages_and_text_list


def clean_text_for_rag(
    text: str,
    logger: Optional[logging.Logger] = None,
    para_token: str = DEFAULT_PARA_TOKEN,
) -> str:
    """
    Clean/normalize text for RAG embeddings & retrieval while preserving semantics.
    Steps:
      - Unicode normalize (NFKC)
      - Fix common Windows-1252 artifacts
      - Preserve paragraph boundaries using `para_token`
      - De-hyphenate words split *across line breaks* only
      - Remove control chars (keep structure first, remove \n later)
      - Collapse whitespace (single spaces)
    """
    if not text:
        return ""

    try:
        # Unicode normalization
        text = unicodedata.normalize("NFKC", text)

        # cp1252 fixes (minimal & semantic)
        for old, new in _CP1252_REPL.items():
            text = text.replace(old, new)

        # NBSP and nulls
        text = text.replace("\u00A0", " ").replace("\x00", "")

        # Remove control chars except \n and \t (preserve structure for now)
        text = _RE_CTRL.sub("", text)

        # De-hyphenate ONLY when the break was at a line boundary
        text = _RE_DEHYPH.sub("", text)

        # Normalize excessive newlines: collapse 3+ to 2 (paragraphs)
        text = _RE_NL3PLUS.sub("\n\n", text)

        # Convert paragraph breaks to a sentinel token
        text = _RE_PARA.sub(para_token, text)

        # Replace remaining single newlines/tabs with a space
        text = text.replace("\n", " ").replace("\t", " ")

        # Collapse whitespace runs
        text = _RE_WS.sub(" ", text).strip()

        return text

    except Exception as e:
        if logger:
            logger.warning(f"Text formatting failed: {e}")
        return text.strip() if text else ""


def clean_text_for_sentencizing(text: str) -> str:
    """
    Gentle cleanup for sentence segmentation.
    Keeps punctuation & symbols; preserves paragraph/newline signals.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00A0", " ").replace("\x00", "")
    # Remove control chars but keep \n and \t
    text = _RE_CTRL.sub("", text)
    # De-hyphenate only if split at newline
    text = _RE_DEHYPH.sub("", text)
    # Collapse 3+ newlines to double newline (paragraphs)
    text = _RE_NL3PLUS.sub("\n\n", text)
    # Trim/minify spaces while preserving newlines and tabs
    # (don’t wipe single newlines here—sentence splitter needs them)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text

