from __future__ import annotations
import importlib
import sys, os, logging, threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from time import time

# SingleTon

# ---------- Optional torch (safe import) ----------
try:
    import torch

    _TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False

# ------------ Optional psutil --------------------
try:
    import psutil  # optional but helpful
except Exception:
    psutil = None

# ========== Streamlit must come after stdlib imports ==========
import streamlit as st

# ──────────────────────────────────────────────────────────
# 1) MUST be the first Streamlit call
# ──────────────────────────────────────────────────────────
st.set_page_config(page_title="AdvanceRAG + ChromaDB", layout="wide")

# ========== Log area for streaming logs ==========
# 2) Only now create Streamlit placeholders/containers
_log_area = st.empty()

# ---------- Robust import path setup (MOVED UP) ----------
_THIS_FILE = Path(__file__).resolve()
_CANDIDATE_ROOTS = [
    _THIS_FILE.parent,  # current dir
    _THIS_FILE.parent.parent,  # parent dir
    _THIS_FILE.parent / "src",  # ./src
    _THIS_FILE.parent.parent / "src",  # ../src
]
for _root in _CANDIDATE_ROOTS:
    if (_root / "rag_pipeline").exists() and str(_root) not in sys.path:
        sys.path.append(str(_root))
        break

# ======================== Pipeline Imports ==============================
# Ensure project root is in Python path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# ========================= Your cached loader ===========================
@st.cache_resource(show_spinner=False)
def load_pipeline_class():
    """Loads the pipeline class (cached to avoid reimporting)"""
    from rag_pipeline.core.pipeline import AdvanceRAGPipeline
    return AdvanceRAGPipeline


def try_load_pipeline_class():
    """Wrapper that catches import errors"""
    try:
        return load_pipeline_class(), None
    except Exception as e:
        return None, e


# ===================== CRITICAL FIX: Cache Pipeline Instance =====================
@st.cache_resource(show_spinner=False)
def get_or_create_pipeline(
        target_tokens: int,
        overlap_tokens: int,
        approx_chars_per_token: int,
        embed_model_name: str,
        embed_device: str,
        embed_batch_size: int,
        chroma_path: str,
        sentences_per_chunk: int,
        chunk_overlap: int,
        _logger: logging.Logger = None,  # Note: prefix with _ to exclude from hash
):
    """
    Create or retrieve cached pipeline instance.

    CRITICAL: This function is cached with @st.cache_resource, which means:
    - Pipeline is created ONCE per unique set of parameters
    - ChromaDB client is initialized ONCE
    - Subsequent calls return the same instance
    - This prevents the "instance already exists" error

    Parameters with _ prefix are excluded from caching hash but still passed to function.
    """
    try:
        PipelineClass, error = try_load_pipeline_class()
        if error:
            raise error

        pipeline = PipelineClass(
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            approx_chars_per_token=approx_chars_per_token,
            embed_model_name=embed_model_name,
            embed_device=embed_device,
            embed_batch_size=embed_batch_size,
            use_chroma=True,
            chroma_path=str(chroma_path),
            logger=_logger,
            n_process=1,  # Force single-threaded for Streamlit
            batch_size=embed_batch_size,
            skip_empty_pages=True,
            skip_front_matter=True,
            sentences_per_chunks=sentences_per_chunk,
            chunk_overlap=chunk_overlap
        )
        return pipeline, None
    except Exception as e:
        return None, e


# ================== Constants ============================
DEFAULT_CHROMA_DIR = "data/vectorstores/chroma"
DEFAULT_MODEL = "BAAI/bge-large-en-v1.5"


# ----------------------- Helper Functions -----------------------------
def _get_total_cores() -> int:
    if psutil and psutil.cpu_count():
        return int(psutil.cpu_count(logical=True))
    return os.cpu_count() or 2


def _get_physical_cores(total_cores: int) -> int:
    if psutil and psutil.cpu_count():
        return int(psutil.cpu_count(logical=False) or max(1, total_cores // 2))
    return max(1, total_cores // 2)


def _get_mem_gb() -> float:
    if psutil and hasattr(psutil, "virtual_memory"):
        return psutil.virtual_memory().total / (1024 ** 3)
    return 8.0


def choose_safe_n_process(
        requested: int,
        total_cores: int | None = None,
        hard_cap_small: int = 8,
        hard_cap_large: int = 12,
        reserve_gb: float | None = None,
) -> tuple[int, str | None]:
    total = total_cores or _get_total_cores()
    phys = _get_physical_cores(total)
    mem_gb = _get_mem_gb()
    is_windows = sys.platform.startswith("win")

    if reserve_gb is None:
        reserve_gb = 2.0 if mem_gb >= 12 else 1.0

    est_gb_per_proc = 0.8
    max_by_mem = max(1, int((mem_gb - reserve_gb) // est_gb_per_proc))
    max_by_cores = max(1, total - 1)
    hard_cap = hard_cap_small if total <= 16 else hard_cap_large
    max_safe = min(max_by_mem, max_by_cores, hard_cap)

    if is_windows:
        max_safe = min(max_safe, phys)

    max_safe = int(max(1, min(max_safe, total)))
    effective = int(max(1, min(requested, max_safe)))

    reason = None
    if effective != requested:
        reason = (f"Requested {requested}, but the safe maximum is {max_safe} given "
                  f"{total} cores (~{phys} physical) and ~{mem_gb:.1f} GB RAM.")
    return effective, reason


class StreamlitHandler(logging.Handler):
    """
    Custom logging handler for Streamlit.

    FIXED: UI updates no longer inside lock
    """
    _lock = threading.Lock()

    def __init__(self, area, max_lines: int = 250):
        super().__init__()
        self.area = area
        self.max_lines = max_lines
        self._buf: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            try:
                msg = str(record.msg)
            except Exception:
                msg = "<logging-format-error>"

        # Build buffer inside lock
        with self._lock:
            self._buf.append(msg)
            if len(self._buf) > self.max_lines:
                self._buf = self._buf[-self.max_lines:]
            display_text = "\n".join(self._buf)

        # Update UI outside lock to prevent deadlocks
        try:
            self.area.code(display_text)
        except Exception:
            pass  # Streamlit may be in invalid state


def _setup_logger(name: str = "AdvanceRAG", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    def _has_streamlit_handler() -> bool:
        return any(isinstance(h, StreamlitHandler) for h in logger.handlers)

    if not _has_streamlit_handler():
        sh = StreamlitHandler(_log_area, max_lines=250)
        sh.setLevel(level)
        sh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(sh)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, StreamlitHandler)
               for h in logger.handlers):
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
        logger.addHandler(ch)

    return logger


def list_pdfs(folder: str) -> List[Path]:
    """
    List all PDF files in a folder.

    FIXED: Better validation
    """
    if not folder or not folder.strip():
        return []

    try:
        p = Path(folder).expanduser().resolve()
        if not p.exists() or not p.is_dir():
            return []
        # Handle both .pdf and .PDF
        return sorted({*p.glob("*.pdf"), *p.glob("*.PDF")}, key=lambda x: x.name.lower())
    except Exception:
        return []


LOGGER = _setup_logger()

# ======================================================================
# ================================== UI =================================
# ======================================================================

# ---------- Page header ----------
st.title("📚 AdvanceRAG + ChromaDB")
st.caption("Pick PDFs → embed → semantic search (Chroma persistent collection)")
st.divider()

# ========================================= SIDEBAR ================================================
with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown("**Embedding model being used :**")
    st.code(DEFAULT_MODEL, language="text")

    st.divider()

    # Folder input
    folder_path = st.text_input(
        "📁 PDF Folder",
        value="data",
        help="Path to folder containing PDF files",
        key="folder_input"
    )

    # List PDFs
    pdf_files = list_pdfs(folder_path)
    if not pdf_files:
        st.warning(f"⚠️ No PDFs found in: {folder_path}")
        selected_files = []
    else:
        st.success(f"✅ Found {len(pdf_files)} PDF(s)")
        selected_files = st.multiselect(
            "Select PDFs to process",
            options=pdf_files,
            default=pdf_files[:min(3, len(pdf_files))],
            format_func=lambda x: x.name,
            key="pdf_selector"
        )

    st.divider()

    # Processing parameters
    st.subheader("Processing Parameters")

    n_process = st.slider(
        "Number of processes",
        min_value=1,
        max_value=_get_total_cores(),
        value=1,
        help="Note: Multiprocessing disabled for Streamlit compatibility",
        key="n_process_slider"
    )

    batch_size = st.slider(
        "Batch size",
        min_value=8,
        max_value=128,
        value=32,
        step=8,
        key="batch_size_slider"
    )

    sentences_per_chunk = st.slider(
        "Sentences per chunk",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of sentences to include in each chunk",
        key="sentences_per_chunk_slider"
    )

    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=0,
        max_value=5,
        value=1,
        help="Number of sentences to overlap between chunks",
        key="chunk_overlap_slider"
    )

st.markdown("---")

# ======================== MAIN SECTION ========================
st.subheader("1) Select & Process PDFs")

if not selected_files:
    st.info("ℹ️ Please select PDF files from the sidebar to begin processing")
else:
    st.write(f"**Selected files ({len(selected_files)}):**")
    for i, f in enumerate(selected_files, 1):
        st.text(f"  {i}. {f.name}")

st.markdown("---")

# ======================== EMBEDDING PIPELINE ========================
st.subheader("2) Run Embedding Pipeline")

run_button = st.button(
    "🚀 Process & Embed Selected PDFs",
    use_container_width=True,
    type="primary",
    disabled=(len(selected_files) == 0),
    key="run_pipeline_button"
)

if run_button:
    if not selected_files:
        st.error("❌ No files selected!")
    else:
        # Multiprocessing warning
        if n_process > 1:
            st.info(
                f"ℹ️ Note: Multiprocessing disabled for Streamlit compatibility. Using single-threaded processing instead.")
            LOGGER.info(f"Overriding n_process={n_process} → 1 for Streamlit compatibility")

        # Progress indicators
        progress_bar = st.progress(0.0)
        status_text = st.empty()


        def update_progress(current: int, total: int, message: str = ""):
            progress = current / total if total > 0 else 0.0
            progress_bar.progress(progress)
            status_text.text(f"Progress: {current}/{total} - {message}")


        try:
            # ============= CRITICAL FIX: Use cached pipeline =============
            pipeline, error = get_or_create_pipeline(
                target_tokens=250,
                overlap_tokens=50,
                approx_chars_per_token=4,
                embed_model_name=DEFAULT_MODEL,
                embed_device="cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu",
                embed_batch_size=batch_size,
                chroma_path=DEFAULT_CHROMA_DIR,
                sentences_per_chunk=sentences_per_chunk,
                chunk_overlap=chunk_overlap,
                _logger=LOGGER,  # Prefix with _ to exclude from cache hash
            )

            if error:
                st.error(f"❌ Failed to initialize pipeline: {error}")
                LOGGER.error(f"Pipeline initialization failed: {error}", exc_info=True)
            else:
                st.info("✅ Pipeline loaded from cache (ChromaDB already initialized)")

                # Run the pipeline
                stats = pipeline.run_text_to_embedding_pipeline(
                    selected_files_path=selected_files,
                    progress_callback=update_progress,
                    skip_existing_in_chroma=True,
                )

                # Store results in session state
                st.session_state.pipeline_instance = pipeline
                st.session_state.processed_files = selected_files
                st.session_state.processing_stats = stats

                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()

                if stats.get('success'):
                    st.success(f"✅ Pipeline completed successfully!")
                    st.json(stats)
                else:
                    st.error(f"❌ Pipeline failed: {stats.get('error', 'Unknown error')}")

        except Exception as e:
            st.error(f"❌ Unexpected error: {str(e)}")
            LOGGER.error(f"Pipeline execution failed: {e}", exc_info=True)

st.markdown("***")

# ===============================   Search Integration (CORRECTED) =====================================
st.subheader("3) Search ChromaDB")


# Add search_module import at the top of your file (after other imports)
# from search_module import create_search_engine

@st.cache_resource(show_spinner=False)
def get_search_engine():
    """
    Load search engine independently from pipeline.
    Creates its own console-only logger to avoid Streamlit caching issues.
    """
    try:
        from rag_pipeline.search.search_module import create_search_engine
        import logging

        # Create a simple console-only logger (no Streamlit handlers)
        console_logger = logging.getLogger("SearchEngine")
        console_logger.setLevel(logging.INFO)

        # Only add console handler if not already present
        if not console_logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(
                logging.Formatter("%(levelname)s - %(message)s")
            )
            console_logger.addHandler(console_handler)

        device = "cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"

        search_engine = create_search_engine(
            chroma_path=DEFAULT_CHROMA_DIR,
            collection_name="rag_documents",
            embed_model_name=DEFAULT_MODEL,
            device=device,
            logger=console_logger  # Use console logger, not Streamlit logger
        )
        return search_engine, None
    except Exception as e:
        return None, e


# Initialize search engine (independent of pipeline)
search_engine, search_error = get_search_engine()

if search_error:
    st.error(f"❌ Failed to initialize search engine: {search_error}")
    LOGGER.error(f"Search engine initialization failed: {search_error}", exc_info=True)

# Search UI
query_col1, query_col2 = st.columns([4, 1])
with query_col1:
    user_query = st.text_input(
        "Your question",
        placeholder="e.g., What does the paper say about cross-entropy vs MSE?",
        key="search_query_input"
    )
    search_method = st.selectbox(
        "Search Method",
        ["dot_product", "hybrid", "bm25"],
        help="dot_product: semantic similarity (fastest), hybrid: combines semantic + keyword, bm25: keyword-based",
        key="search_method_select"
    )

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=20,
        value=5,
        key="top_k_slider"
    )

with query_col2:
    query_go = st.button("🔍 Search", use_container_width=True, type="primary")

# |||||||||||||||||||||||||||||||||||||||||   QUERY SEARCH (CORRECTED)   ||||||||||||||||||||||||||||||||||||||||||

if query_go:
    # Validation
    if not user_query or not user_query.strip():
        st.warning("⚠️ Please enter a search query")
    elif not search_engine:
        st.error("❌ Search engine not initialized. Please check the error above.")
    else:
        # Check if ChromaDB has documents
        try:
            doc_count = search_engine.get_document_count()

            if doc_count == 0:
                st.warning("⚠️ No documents in ChromaDB. Please process and embed documents first.")
            else:
                st.info(f"📊 Searching through {doc_count:,} chunks in ChromaDB...")

                # Perform the search
                with st.spinner(f"🔎 Searching using {search_method} method..."):
                    import time

                    search_start = time.time()

                    results = search_engine.search(
                        query=user_query,
                        method=search_method,
                        top_k=top_k
                    )

                    search_time = time.time() - search_start

                # Display results
                if results:
                    st.success(f"✅ Found {len(results)} results in {search_time:.2f}s")

                    # Display each result
                    for i, result in enumerate(results, 1):
                        with st.expander(f"📄 Result {i} - Score: {result.get('score', 0):.4f}", expanded=(i == 1)):
                            # Show the text
                            st.markdown("**Text:**")
                            st.write(result['text'])

                            # Show metadata in columns
                            st.markdown("**Metadata:**")
                            meta = result.get('metadata', {})

                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.markdown(f"**Source:** {meta.get('source', 'N/A')}")
                            with col2:
                                st.markdown(f"**Page:** {meta.get('page_number', 'N/A')}")
                            with col3:
                                chunk_id = meta.get('chunk_id', 'N/A')
                                display_id = chunk_id[:8] + "..." if len(chunk_id) > 8 else chunk_id
                                st.markdown(f"**Chunk ID:** {display_id}")

                            # Show scores if hybrid
                            if search_method == "hybrid":
                                score_col1, score_col2, score_col3 = st.columns(3)
                                with score_col1:
                                    st.metric("Hybrid Score", f"{result.get('score', 0):.4f}")
                                with score_col2:
                                    st.metric("Semantic", f"{result.get('semantic_score', 0):.4f}")
                                with score_col3:
                                    st.metric("BM25", f"{result.get('bm25_score', 0):.4f}")

                            # Show raw metadata as JSON
                            with st.expander("🔍 View Full Metadata"):
                                st.json(meta)
                else:
                    st.warning("No results found. Try a different query or search method.")

        except Exception as e:
            st.error(f"❌ Search error: {str(e)}")
            LOGGER.error(f"Search failed: {e}", exc_info=True)

st.markdown("---")

# Optional: Add search history
if 'search_history' not in st.session_state:
    st.session_state.search_history = []

if query_go and user_query and results:
    st.session_state.search_history.append({
        'query': user_query,
        'method': search_method,
        'results_count': len(results),
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
    })

# Show search history
if st.session_state.search_history:
    with st.expander("📜 Search History"):
        for i, search in enumerate(reversed(st.session_state.search_history[-10:]), 1):
            st.text(
                f"{i}. [{search['timestamp']}] \"{search['query']}\" - {search['method']} - {search['results_count']} results")


# from __future__ import annotations
# import importlib
# import sys, os, logging, threading
# from pathlib import Path
# from typing import List, Dict, Any, Optional
# from time import time
#
# # SingleTon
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
#     st.caption("SentenceTransformers model ID (display only)")
#
#     # GPU Information (defensive)
#     if _TORCH_AVAILABLE and hasattr(torch, "cuda") and callable(
#             getattr(torch.cuda, "is_available", None)) and torch.cuda.is_available():  # type: ignore[attr-defined]
#         try:
#             device_name = torch.cuda.get_device_name(0)  # type: ignore[union-attr]
#         except Exception:
#             device_name = "CUDA device"
#         cuda_version = getattr(getattr(torch, "version", None), "cuda", None) or "unknown"
#         st.success(f"✅ GPU Detected: {device_name}")
#         st.markdown(f"**CUDA Version:** `{cuda_version}`")
#         try:
#             st.markdown(f"**Device Count:** `{torch.cuda.device_count()}`")  # type: ignore[union-attr]
#         except Exception:
#             pass
#     else:
#         if not _TORCH_AVAILABLE:
#             st.warning("⚠️ PyTorch not installed. Running on CPU only.")
#             st.markdown("Install a CUDA-enabled PyTorch build to use a GPU.")
#         else:
#             st.warning("⚠️ No GPU detected. Running on CPU only.")
#             st.markdown("If you have a GPU, ensure a CUDA-enabled PyTorch is installed.")
#
#     st.divider()
#
#     total_cores = _get_total_cores()
#     phys_cores = _get_physical_cores(total_cores)
#     st.markdown(f"**Logical CPU Cores:** `{total_cores}`")
#     st.markdown(f"**Physical CPU Cores:** `{phys_cores}`")
#     mem_gb = _get_mem_gb()
#     st.markdown(f"**Estimated RAM:** `{mem_gb:.1f} GB`")
#
#     st.divider()
#
#     n_process = st.slider(
#         "n_process (parallel workers)",
#         1,
#         min(total_cores, 16),
#         min(4, total_cores),
#         help=(
#             "**💡 Optimal `n_process` Guide**\n"
#             "| System Type                | RAM       | Recommended `n_process` |\n"
#             "|----------------------------|-----------|---------------------------|\n"
#             "| Laptop (4–8 cores)         | 8–16 GB   | 2–4                      |\n"
#             "| Desktop (8–16 cores)       | 16–32 GB  | 4–8                      |\n"
#             "| Workstation (16–32 cores)  | 32–64 GB  | 6–10                     |\n"
#             "| Server (32+ cores)        | 64+       | 8–12                     |\n\n"
#             "> ⚠️ Using more processes increases RAM use.\n"
#             "> Start with **half your cores**, max **8** for most cases."
#         ),
#     )
#     safe_n, warning_msg = choose_safe_n_process(n_process, total_cores)
#     if warning_msg:
#         st.warning(warning_msg)
#     n_process = safe_n
#
#     batch_size = st.slider("Embedding batch size", 16, 256, 64, 16,
#                            help=(
#                                "**💡 Optimal Batch Size Guide**\n"
#                                "| System Type         | RAM    | Recommended `batch_size` |\n"
#                                "|---------------------|--------|---------------------------|\n"
#                                "| Laptop (≤8 GB)      | 8 GB   | 8–32                      |\n"
#                                "| Desktop (16 GB)     | 16 GB  | 32–64                     |\n"
#                                "| Workstation (32 GB) | 32 GB  | 64–128                    |\n"
#                                "| Server (64 GB+)     | 64 GB+ | 128–256                   |\n"
#                                "> Larger batches reduce overhead but use more memory."
#                            ))
#
#     st.divider()
#
#     sentences_per_chunk = st.number_input("Sentences per chunk", 4, 50, 10, 1)
#     chunk_overlap = st.number_input("Chunk overlap", 0, 10, 2, 1)
#
#     st.divider()
#
#     st.markdown("**ChromaDB Stored at :**")
#     st.code(DEFAULT_CHROMA_DIR, language="text")
#     st.divider()
#
#     top_k = st.slider("Top-K results (search)", 1, 20, 5)
#     st.divider()
#
# # -------- Directory picker --------
# st.subheader("1) Pick a directory of PDFs")
# col1, col2 = st.columns([3, 1])
#
# with col1:
#     base_dir: str = st.text_input(
#         "Directory path",
#         value="",
#         placeholder="e.g. C:\\Docs\\PDFs or ~/Documents/pdfs"
#     )
#
# with col2:
#     scan_clicked = st.button(
#         "Scan",
#         use_container_width=True,
#         disabled=not base_dir or not Path(base_dir).exists()
#     )
#
# # Optional: feedback for the user
# if not base_dir:
#     st.warning("Please enter a directory path to enable scanning.")
# elif not Path(base_dir).exists():
#     st.error("The given path does not exist.")
#
# pdf_files: List[Path] = []
# if scan_clicked and base_dir.strip():
#     pdf_files = list_pdfs(base_dir.strip())
#     if not pdf_files:
#         st.warning("No PDFs found in that folder.")
# else:
#     if base_dir and Path(base_dir).exists():
#         pdf_files = list_pdfs(base_dir)
#
# # --- Session state setup ---
# if "show_selector" not in st.session_state:
#     st.session_state.show_selector = True
# if "selection_mode" not in st.session_state:
#     st.session_state.selection_mode = "Multiple"
# if "last_selection" not in st.session_state:
#     st.session_state.last_selection = []
# if "selection_confirmed" not in st.session_state:
#     st.session_state.selection_confirmed = False
#
# # FIXED: Better state management
# if "pipeline_instance" not in st.session_state:
#     st.session_state.pipeline_instance = None
# if "processed_files" not in st.session_state:
#     st.session_state.processed_files = []
# if "processing_stats" not in st.session_state:
#     st.session_state.processing_stats = {}
#
# # --- Mode toggle ---
# mode = st.radio(
#     "Selection mode",
#     options=["Single", "Multiple"],
#     index=0 if st.session_state.selection_mode == "Single" else 1,
#     horizontal=True,
#     help="Choose whether to select one file or multiple files.",
#     key="selection_mode",
# )
#
# # --- Detect mode change and reset selector ---
# if mode != st.session_state.get("_prev_mode", mode):
#     st.session_state.show_selector = True
#     st.session_state.last_selection = []
#     st.session_state.selection_confirmed = False
# st.session_state._prev_mode = mode
#
# if pdf_files:
#     st.success(f"Found {len(pdf_files)} PDF(s).")
#     labels = [f"{i + 1:02d}. {p.name}" for i, p in enumerate(pdf_files)]
#     options = list(range(len(pdf_files)))
#
#     # --- Show selector only while picking ---
#     if st.session_state.show_selector:
#         with st.expander("📂 Select PDFs to embed", expanded=True):
#             if mode == "Single":
#                 sentinel = "— Select a PDF —"
#                 single_labels = [sentinel] + labels
#                 choice = st.selectbox("Select one PDF:", options=single_labels, index=0)
#                 selections: List[int] = []
#                 if choice != sentinel:
#                     idx = labels.index(choice)
#                     selections = [idx]
#                     st.session_state.last_selection = selections
#                     st.session_state.show_selector = False
#                     st.rerun()
#             else:
#                 selections = st.multiselect(
#                     "Select one or more PDFs:",
#                     options=options,
#                     format_func=lambda i: labels[i],
#                     placeholder="Choose PDFs to embed…",
#                     key="multi_idxs",
#                 )
#
#                 if selections:
#                     if st.button("✅ Confirm Selection", use_container_width=True):
#                         st.session_state.last_selection = selections
#                         st.session_state.show_selector = False
#                         st.rerun()
#     else:
#         # --- Collapsed state: show the chosen files & a way to edit ---
#         chosen = st.session_state.last_selection
#         st.markdown("### 📂 Files Selected:")
#         for i in chosen:
#             st.markdown(f"- {labels[i]}")
#         st.markdown("---")
#
#         colA, colB = st.columns(2)
#         with colA:
#             if st.button("🔄 Change selection", use_container_width=True):
#                 st.session_state.show_selector = True
#                 st.session_state.selection_confirmed = False
#                 st.rerun()
#
#         with colB:
#             if st.button("✅ Confirm & Proceed", type="primary", use_container_width=True):
#                 st.session_state.selection_confirmed = True
#                 st.rerun()
#
#     selected_files = [pdf_files[i] for i in st.session_state.last_selection]
#
#     if st.session_state.selection_confirmed and selected_files:
#         st.success(f"✅ {len(selected_files)} PDF(s) confirmed for embedding!")
# else:
#     st.warning("No PDF files found in the selected directory.")
#     st.session_state.last_selection = []
#     selected_files = []
#     st.session_state.selection_confirmed = False
#
# # print(selected_files)
# # st.markdown("---")
#
# # =============================  Main Pipeline Integration ================================
# st.subheader("2) Embed Selected PDFs into ChromaDB")
#
#
# # FIXED: Better duplicate processing detection
# def files_already_processed(selected: List[Path], processed: List[Path]) -> bool:
#     """Check if exact same files were already processed."""
#     if not processed:
#         return False
#     return set(str(f) for f in selected) == set(str(f) for f in processed)
#
#
# # Check if these exact files were already processed
# already_processed = files_already_processed(
#     selected_files,
#     st.session_state.processed_files
# )
#
# if already_processed and st.session_state.processing_stats:
#     st.info("ℹ️ These files have already been processed. Click 'Run Pipeline' to reprocess.")
#
# # Run button
# run_pipeline_trigger = st.button(
#     "Run Pipeline (Read → Sentences → Chunks → Embed → Chroma upsert)",
#     type="primary",
#     disabled=(not st.session_state.selection_confirmed or not selected_files)
# )
#
# # FIXED: Proper pipeline execution with progress tracking
# if run_pipeline_trigger:
#     if not selected_files:
#         st.warning("Please select at least one document.")
#         st.stop()
#
#     st.success("✅ Pipeline started!")
#
#     # Create progress bar and status
#     progress_bar = st.progress(0)
#     status_text = st.empty()
#
#     def update_progress(percent: int, current: int, total: int):
#         """Progress callback for UI updates."""
#         progress_bar.progress(percent / 100)
#         status_text.text(f"Processing: {percent}% ({current}/{total} pages)")
#
#
#     PipelineClass, import_err = try_load_pipeline_class()
#     if import_err:
#         st.error(f"Failed to import pipeline: {import_err}")
#         LOGGER.exception("Pipeline import failed", exc_info=import_err)
#         st.stop()
#     # print("***************************************************************")
#     # print(selected_files)
#     # print("***************************************************************")
#
#     # FIXED: Create pipeline instance WITHOUT executing
#
#     # Add this BEFORE pipeline = PipelineClass(...)
#     if n_process > 1:
#         st.info(
#             f"ℹ️ Note: Multiprocessing disabled for Streamlit compatibility. Using single-threaded processing instead.")
#         LOGGER.info(f"Overriding n_process={n_process} → 1 for Streamlit compatibility")
#
#
#     pipeline = PipelineClass(
#         target_tokens=250,
#         overlap_tokens=50,
#         approx_chars_per_token=4,
#         embed_model_name=DEFAULT_MODEL,
#         embed_device="cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu",
#         embed_batch_size=batch_size,
#         use_chroma=True,
#         chroma_path=str(DEFAULT_CHROMA_DIR),
#         logger=LOGGER,
#         n_process=1,  # ← CHANGED: Force single-threaded (Streamlit doesn't support multiprocessing)
#         batch_size=batch_size,
#         skip_empty_pages=True,
#         skip_front_matter=True,
#         sentences_per_chunks=sentences_per_chunk,
#         chunk_overlap=chunk_overlap
#     )
#
#
#     stats = pipeline.run_text_to_embedding_pipeline(
#         selected_files_path=selected_files,
#         progress_callback=update_progress,
#         skip_existing_in_chroma = True,
#     )
#
#     # Store results in session state
#     st.session_state.pipeline_instance = pipeline
#     st.session_state.processed_files = selected_files
#     st.session_state.processing_stats = stats
#
#     # Clear progress indicators
#     progress_bar.empty()
#     status_text.empty()
#
#     if stats.get('success'):
#         st.success(f"✅ Pipeline completed successfully!")
#         st.json(stats)
#     else:
#         st.error(f"❌ Pipeline failed: {stats.get('error', 'Unknown error')}")
#
# st.markdown("***")
#
# # ===============================   Search Integration (CORRECTED) =====================================
# st.subheader("3) Search ChromaDB")
#
#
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
