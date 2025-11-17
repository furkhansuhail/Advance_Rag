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
st.set_page_config(page_title="AdvanceRAG + ChromaDB (RAG 2.0)", layout="wide")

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


# ========== RAG 2.0 IMPORTS (NEW) ==========
try:
    from rag2.agentic_rag import AgenticRAG, RetrievalStrategy
    from rag2.search_module_v2 import EnhancedSearchEngine
    from rag2.query_optimizer import QueryOptimizer
    from rag2.reranker import ResultReranker
    from rag2.context_optimizer import ContextOptimizer
    _RAG2_AVAILABLE = True
except ImportError as e:
    _RAG2_AVAILABLE = False
    _RAG2_IMPORT_ERROR = str(e)


# ========================= Your cached loader ===========================
@st.cache_resource(show_spinner=False)
def load_pipeline_class():
    """Loads the pipeline class (cached to avoid reimporting)"""
    from core.pipeline import AdvanceRAGPipeline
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
):
    """
    Create or retrieve cached pipeline instance.

    CRITICAL: This function is cached with @st.cache_resource, which means:
    - Pipeline is created ONCE per unique set of parameters
    - ChromaDB client is initialized ONCE
    - Subsequent calls return the same instance
    - This prevents the "instance already exists" error

    Note: Logger is created inside to avoid Streamlit caching issues.
    """
    try:
        # Create a console-only logger (no Streamlit handlers to avoid cache replay issues)
        cache_logger = logging.getLogger("CachedPipeline")
        cache_logger.setLevel(logging.INFO)

        # Only add console handler if not already present
        if not cache_logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(
                logging.Formatter("%(levelname)s - %(message)s")
            )
            cache_logger.addHandler(console_handler)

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
            logger=cache_logger,  # Use console logger, not Streamlit logger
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


# ========== RAG 2.0 INITIALIZATION (NEW FUNCTION) ==========
@st.cache_resource(show_spinner=False)
def initialize_rag2_system(
        chroma_path: str = "data/vectorstores/chroma",
        collection_name: str = "rag_documents",
        embed_model_name: str = "BAAI/bge-large-en-v1.5",
        device: str = "cuda",
        max_iterations: int = 3,
        min_confidence: float = 0.7,
):
    """
    Initialize RAG 2.0 system with all components.
    Cached for performance - only created once.

    Returns:
        tuple: (agentic_rag, search_engine, error)
    """
    if not _RAG2_AVAILABLE:
        return None, None, f"RAG 2.0 not available: {_RAG2_IMPORT_ERROR}"

    try:
        logger = logging.getLogger("RAG2")
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
            logger.addHandler(handler)

        # Initialize enhanced search engine
        search_engine = EnhancedSearchEngine(
            chroma_path=chroma_path,
            collection_name=collection_name,
            embed_model_name=embed_model_name,
            device=device,
            logger=logger
        )

        # Initialize RAG 2.0 components
        query_optimizer = QueryOptimizer(logger=logger)
        reranker = ResultReranker(
            cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
            device=device,
            logger=logger
        )
        context_optimizer = ContextOptimizer(
            max_context_length=4000,
            min_relevance_score=0.5,
            logger=logger
        )

        # Create Agentic RAG
        agentic_rag = AgenticRAG(
            search_engine=search_engine,
            embedding_generator=search_engine.embed_model,
            query_optimizer=query_optimizer,
            reranker=reranker,
            context_optimizer=context_optimizer,
            max_iterations=max_iterations,
            min_confidence_threshold=min_confidence,
            logger=logger
        )

        logger.info("✅ RAG 2.0 system initialized successfully")
        return agentic_rag, search_engine, None

    except Exception as e:
        return None, None, str(e)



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


def get_streamlit_logger(name: str = "RAGPipeline", level: int = logging.INFO) -> logging.Logger:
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


# LOGGER = _setup_logger()

# ======================================================================
# ================================== UI =================================
# ======================================================================

# ---------- Page header ----------
st.title("📚 Advanced RAG Pipeline + ChromaDB")
st.caption("Pick PDFs → embed → semantic search (Chroma persistent collection)")
if _RAG2_AVAILABLE:
    st.success("✅ RAG 2.0 Available")
else:
    st.warning("⚠️ RAG 2.0 not available - using RAG 1.0 only")
st.markdown("**Complete pipeline:** PDF → Text → Sentences → Chunks → Embeddings → ChromaDB → Search")

# Initialize logger
# LOGGER = get_streamlit_logger("RAGPipeline", _log_area)
LOGGER = get_streamlit_logger()
st.divider()


# ========================================= SIDEBAR ================================================
with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown("**Embedding model being used :**")
    st.code(DEFAULT_MODEL, language="text")
    st.caption("SentenceTransformers model ID (display only)")

    # GPU Information (defensive)
    if _TORCH_AVAILABLE and hasattr(torch, "cuda") and callable(
            getattr(torch.cuda, "is_available", None)) and torch.cuda.is_available():  # type: ignore[attr-defined]
        try:
            device_name = torch.cuda.get_device_name(0)  # type: ignore[union-attr]
        except Exception:
            device_name = "CUDA device"
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None) or "unknown"
        st.success(f"✅ GPU Detected: {device_name}")
        st.markdown(f"**CUDA Version:** `{cuda_version}`")
        try:
            st.markdown(f"**Device Count:** `{torch.cuda.device_count()}`")  # type: ignore[union-attr]
        except Exception:
            pass
    else:
        if not _TORCH_AVAILABLE:
            st.warning("⚠️ PyTorch not installed. Running on CPU only.")
            st.markdown("Install a CUDA-enabled PyTorch build to use a GPU.")
        else:
            st.warning("⚠️ No GPU detected. Running on CPU only.")
            st.markdown("If you have a GPU, ensure a CUDA-enabled PyTorch is installed.")

    st.divider()

    total_cores = _get_total_cores()
    phys_cores = _get_physical_cores(total_cores)
    st.markdown(f"**Logical CPU Cores:** `{total_cores}`")
    st.markdown(f"**Physical CPU Cores:** `{phys_cores}`")
    mem_gb = _get_mem_gb()
    st.markdown(f"**Estimated RAM:** `{mem_gb:.1f} GB`")

    st.divider()

    n_process = st.slider(
        "n_process (parallel workers)",
        1,
        min(total_cores, 16),
        min(4, total_cores),
        help=(
            "**💡 Optimal `n_process` Guide**\n"
            "| System Type                | RAM       | Recommended `n_process` |\n"
            "|----------------------------|-----------|---------------------------|\n"
            "| Laptop (4–8 cores)         | 8–16 GB   | 2–4                      |\n"
            "| Desktop (8–16 cores)       | 16–32 GB  | 4–8                      |\n"
            "| Workstation (16–32 cores)  | 32–64 GB  | 6–10                     |\n"
            "| Server (32+ cores)        | 64+       | 8–12                     |\n\n"
            "> ⚠️ Using more processes increases RAM use.\n"
            "> Start with **half your cores**, max **8** for most cases."
        ),
    )
    safe_n, warning_msg = choose_safe_n_process(n_process, total_cores)
    if warning_msg:
        st.warning(warning_msg)
    n_process = safe_n

    batch_size = st.slider("Embedding batch size", 16, 256, 64, 16,
                           help=(
                               "**💡 Optimal Batch Size Guide**\n"
                               "| System Type         | RAM    | Recommended `batch_size` |\n"
                               "|---------------------|--------|---------------------------|\n"
                               "| Laptop (≤8 GB)      | 8 GB   | 8–32                      |\n"
                               "| Desktop (16 GB)     | 16 GB  | 32–64                     |\n"
                               "| Workstation (32 GB) | 32 GB  | 64–128                    |\n"
                               "| Server (64 GB+)     | 64 GB+ | 128–256                   |\n"
                               "> Larger batches reduce overhead but use more memory."
                           ))

    st.divider()

    sentences_per_chunk = st.number_input("Sentences per chunk", 4, 50, 10, 1)
    chunk_overlap = st.number_input("Chunk overlap", 0, 10, 2, 1)

    st.divider()

    st.markdown("**ChromaDB Stored at :**")
    st.code(DEFAULT_CHROMA_DIR, language="text")
    st.divider()

    top_k = st.slider("Top-K results (search)", 1, 20, 5)
    st.divider()

# -------- Directory picker --------
st.subheader("1) Pick a directory of PDFs")
col1, col2 = st.columns([3, 1])

with col1:
    base_dir: str = st.text_input(
        "Directory path",
        value="",
        placeholder="e.g. C:\\Docs\\PDFs or ~/Documents/pdfs"
    )

with col2:
    scan_clicked = st.button(
        "Scan",
        use_container_width=True,
        disabled=not base_dir or not Path(base_dir).exists()
    )

# Optional: feedback for the user
if not base_dir:
    st.warning("Please enter a directory path to enable scanning.")
elif not Path(base_dir).exists():
    st.error("The given path does not exist.")

pdf_files: List[Path] = []
if scan_clicked and base_dir.strip():
    pdf_files = list_pdfs(base_dir.strip())
    if not pdf_files:
        st.warning("No PDFs found in that folder.")
else:
    if base_dir and Path(base_dir).exists():
        pdf_files = list_pdfs(base_dir)

# --- Session state setup ---
if "show_selector" not in st.session_state:
    st.session_state.show_selector = True
if "selection_mode" not in st.session_state:
    st.session_state.selection_mode = "Multiple"
if "last_selection" not in st.session_state:
    st.session_state.last_selection = []
if "selection_confirmed" not in st.session_state:
    st.session_state.selection_confirmed = False

# FIXED: Better state management
if "pipeline_instance" not in st.session_state:
    st.session_state.pipeline_instance = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "processing_stats" not in st.session_state:
    st.session_state.processing_stats = {}

# --- Mode toggle ---
mode = st.radio(
    "Selection mode",
    options=["Single", "Multiple"],
    index=0 if st.session_state.selection_mode == "Single" else 1,
    horizontal=True,
    help="Choose whether to select one file or multiple files.",
    key="selection_mode",
)

# --- Detect mode change and reset selector ---
if mode != st.session_state.get("_prev_mode", mode):
    st.session_state.show_selector = True
    st.session_state.last_selection = []
    st.session_state.selection_confirmed = False
st.session_state._prev_mode = mode

if pdf_files:
    st.success(f"Found {len(pdf_files)} PDF(s).")
    labels = [f"{i + 1:02d}. {p.name}" for i, p in enumerate(pdf_files)]
    options = list(range(len(pdf_files)))

    # --- Show selector only while picking ---
    if st.session_state.show_selector:
        with st.expander("📂 Select PDFs to embed", expanded=True):
            if mode == "Single":
                sentinel = "— Select a PDF —"
                single_labels = [sentinel] + labels
                choice = st.selectbox("Select one PDF:", options=single_labels, index=0)
                selections: List[int] = []
                if choice != sentinel:
                    idx = labels.index(choice)
                    selections = [idx]
                    st.session_state.last_selection = selections
                    st.session_state.show_selector = False
                    st.rerun()
            else:
                selections = st.multiselect(
                    "Select one or more PDFs:",
                    options=options,
                    format_func=lambda i: labels[i],
                    placeholder="Choose PDFs to embed…",
                    key="multi_idxs",
                )

                if selections:
                    if st.button("✅ Confirm Selection", use_container_width=True):
                        st.session_state.last_selection = selections
                        st.session_state.show_selector = False
                        st.rerun()
    else:
        # --- Collapsed state: show the chosen files & a way to edit ---
        chosen = st.session_state.last_selection
        st.markdown("### 📂 Files Selected:")
        for i in chosen:
            st.markdown(f"- {labels[i]}")
        st.markdown("---")

        colA, colB = st.columns(2)
        with colA:
            if st.button("🔄 Change selection", use_container_width=True):
                st.session_state.show_selector = True
                st.session_state.selection_confirmed = False
                st.rerun()

        with colB:
            if st.button("✅ Confirm & Proceed", type="primary", use_container_width=True):
                st.session_state.selection_confirmed = True
                st.rerun()

    selected_files = [pdf_files[i] for i in st.session_state.last_selection]

    if st.session_state.selection_confirmed and selected_files:
        st.success(f"✅ {len(selected_files)} PDF(s) confirmed for embedding!")
else:
    st.warning("No PDF files found in the selected directory.")
    st.session_state.last_selection = []
    selected_files = []
    st.session_state.selection_confirmed = False

# print(selected_files)
# st.markdown("---")

# =============================  Main Pipeline Integration ================================
st.subheader("2) Embed Selected PDFs into ChromaDB")


# FIXED: Better duplicate processing detection
def files_already_processed(selected: List[Path], processed: List[Path]) -> bool:
    """Check if exact same files were already processed."""
    if not processed:
        return False
    return set(str(f) for f in selected) == set(str(f) for f in processed)


# Check if these exact files were already processed
already_processed = files_already_processed(
    selected_files,
    st.session_state.processed_files
)

if already_processed and st.session_state.processing_stats:
    st.info("ℹ️ These files have already been processed. Click 'Run Pipeline' to reprocess.")

# Run button
run_pipeline_trigger = st.button(
    "Run Pipeline (Read → Sentences → Chunks → Embed → Chroma upsert)",
    type="primary",
    disabled=(not st.session_state.selection_confirmed or not selected_files)
)

# FIXED: Proper pipeline execution with progress tracking
if run_pipeline_trigger:
    if not selected_files:
        st.warning("Please select at least one document.")
        st.stop()

    st.success("✅ Pipeline started!")

    # Create progress bar and status
    progress_bar = st.progress(0)
    status_text = st.empty()


    def update_progress(percent: int, current: int, total: int):
        """Progress callback for UI updates."""
        progress_bar.progress(percent / 100)
        status_text.text(f"Processing: {percent}% ({current}/{total} pages)")


    # CRITICAL FIX: Use cached pipeline to prevent ChromaDB instance conflict
    if n_process > 1:
        st.info(
            f"ℹ️ Note: Multiprocessing disabled for Streamlit compatibility. Using single-threaded processing instead.")
        LOGGER.info(f"Overriding n_process={n_process} → 1 for Streamlit compatibility")

    # Use cached pipeline function instead of direct instantiation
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
    )

    if error:
        st.error(f"❌ Failed to initialize pipeline: {error}")
        LOGGER.error(f"Pipeline initialization failed: {error}", exc_info=True)
        st.stop()

    st.info("✅ Pipeline loaded from cache (ChromaDB already initialized)")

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

st.markdown("***")


# ===============================   Search Integration (INTEGRATED WITH PIPELINE) =====================================
# ========================================================================================================
# ================================   SECTION 3: Search with RAG 1.0/2.0   ================================
# ========================================================================================================

st.subheader("3) Search Documents - ChromaDB")


# ========== SEARCH MODE SELECTOR (NEW) ==========
search_mode = st.radio(
    "Search Mode:",
    options=["RAG 1.0 (Simple)", "RAG 2.0 (Agentic)"] if _RAG2_AVAILABLE else ["RAG 1.0 (Simple)"],
    horizontal=True,
    help="RAG 1.0: Traditional single-shot retrieval | RAG 2.0: Agentic with iterative refinement"
)


# Get the cached pipeline instance for search (reuses same ChromaDB client)
search_pipeline, search_error = get_or_create_pipeline(
    target_tokens=250,
    overlap_tokens=50,
    approx_chars_per_token=4,
    embed_model_name=DEFAULT_MODEL,
    embed_device="cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu",
    embed_batch_size=batch_size,
    chroma_path=DEFAULT_CHROMA_DIR,
    sentences_per_chunk=sentences_per_chunk,
    chunk_overlap=chunk_overlap,
)

if search_error:
    st.error(f"❌ Failed to initialize search: {search_error}")
    LOGGER.error(f"Search initialization failed: {search_error}", exc_info=True)

# ╔════════════════════════════════════════════════════════════════╗
# ║             RAG 2.0 INITIALIZATION (NEW CODE)                  ║
# ║  This runs ONCE at startup, not per query                      ║
# ╚════════════════════════════════════════════════════════════════╝
if _RAG2_AVAILABLE:
    try:
        # Initialize RAG 2.0 with same ChromaDB path as RAG 1.0
        rag2_system, rag2_search_engine, rag2_init_error = initialize_rag2_system(
            chroma_path=DEFAULT_CHROMA_DIR,
            device="cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu",
            max_iterations=3
        )

        if rag2_init_error:
            st.sidebar.warning(f"⚠️ RAG 2.0 initialization issue: {rag2_init_error}")
            st.sidebar.info("💡 Using RAG 1.0 mode only")
            rag2_system = None
            rag2_available_for_use = False
        else:
            rag2_available_for_use = True
            st.sidebar.success("✅ RAG 2.0 system ready!")
    except Exception as e:
        st.sidebar.error(f"❌ RAG 2.0 initialization failed: {e}")
        LOGGER.error(f"RAG 2.0 initialization error: {e}", exc_info=True)
        rag2_system, rag2_search_engine, rag2_init_error = None, None, str(e)
        rag2_available_for_use = False
else:
    rag2_system, rag2_search_engine, rag2_init_error = None, None, "RAG 2.0 modules not available"
    rag2_available_for_use = False
# ╚════════════════════════════════════════════════════════════════╝


# Search UI
query_col1, query_col2 = st.columns([4, 1])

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



with query_col1:
    user_query = st.text_input(
        "Your question",
        placeholder="e.g., What are the differences between BERT and GPT?",
        key="search_query_input"
    )

    # ========== RAG 2.0 SPECIFIC CONTROLS (NEW) ==========
    if search_mode == "RAG 2.0 (Agentic)":
        col_strategy, col_iterations = st.columns(2)

        with col_strategy:
            strategy_option = st.selectbox(
                "Retrieval Strategy:",
                options=["Auto", "Simple", "Iterative", "Decompose", "HyDE"],
                help="""
                Auto: System chooses best strategy
                Simple: Single retrieval (fast)
                Iterative: Multiple retrievals with refinement (quality)
                Decompose: Break into sub-questions (comparative)
                HyDE: Generate hypothetical answer first (conceptual)
                """
            )

        with col_iterations:
            max_iterations = st.slider(
                "Max Iterations:",
                min_value=1,
                max_value=5,
                value=3,
                help="Maximum retrieval iterations for quality"
            )
    else:
        # RAG 1.0 controls
        search_method = st.selectbox(
            "Search Method",
            ["dot_product", "hybrid", "bm25"],
            help="dot_product: semantic similarity (fastest), hybrid: combines semantic + keyword, bm25: keyword-based",
            key="search_method_select"
        )
    # ====================================================

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=20,
        value=5,
        key="top_k_slider"
    )

with query_col2:
    query_go = st.button("🔍 Search", use_container_width=True, type="primary")



# ========================================================================================================
# ====================================   DISPLAY FUNCTIONS   =============================================
# ========================================================================================================

def display_rag1_results(results, search_time, search_method):
    """Display RAG 1.0 search results (original format)."""
    if results:
        st.success(f"✅ Found {len(results)} results in {search_time:.2f}s")

        for i, result in enumerate(results, 1):
            with st.expander(f"📄 Result {i} - Score: {result.get('score', 0):.4f}", expanded=(i == 1)):
                st.markdown("**Text:**")
                st.write(result['text'])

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

                if search_method == "hybrid":
                    score_col1, score_col2, score_col3 = st.columns(3)
                    with score_col1:
                        st.metric("Hybrid Score", f"{result.get('score', 0):.4f}")
                    with score_col2:
                        st.metric("Semantic", f"{result.get('semantic_score', 0):.4f}")
                    with score_col3:
                        st.metric("BM25", f"{result.get('bm25_score', 0):.4f}")

                with st.expander("🔍 View Full Metadata"):
                    st.json(meta)
    else:
        st.warning("No results found. Try a different query or search method.")


def display_rag2_results(result):
    """
    Display RAG 2.0 results with enhanced metadata.

    Args:
        result: RAG 2.0 query result dictionary
    """
    st.success(f"✅ Found {result['total_results']} results in {result['time_elapsed']:.2f}s")

    # Show strategy and metadata
    with st.expander("🎯 Retrieval Details", expanded=True):
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Strategy", result['retrieval_info']['strategy'].upper())

        with col2:
            if 'iterations' in result['retrieval_info']:
                st.metric("Iterations", result['retrieval_info']['iterations'])
            else:
                st.metric("Iterations", 1)

        with col3:
            st.metric("Sources", result['context_summary']['source_count'])

        with col4:
            st.metric("Avg Score", f"{result['context_summary']['avg_score']:.3f}")

        # Context summary
        st.markdown("**Context Summary:**")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.write(f"📦 Total chunks: {result['context_summary']['total_chunks']}")
        with col_b:
            st.write(f"📝 Total chars: {result['context_summary']['total_characters']:,}")
        with col_c:
            st.write(f"📖 Total words: {result['context_summary']['total_words']:,}")

        # Show iteration history if available
        if 'iteration_history' in result['retrieval_info']:
            st.markdown("**Iteration History:**")
            for iter_info in result['retrieval_info']['iteration_history']:
                confidence = iter_info['assessment']['confidence']
                is_sufficient = iter_info['assessment']['is_sufficient']
                status = "✅" if is_sufficient else "🔄"
                st.write(
                    f"{status} Iteration {iter_info['iteration']}: "
                    f"{iter_info['results_count']} results, "
                    f"confidence: {confidence:.2f}"
                )

        # Show sub-queries if decomposed
        if 'sub_queries' in result['retrieval_info']:
            st.markdown("**Sub-queries Generated:**")
            for sq in result['retrieval_info']['sub_queries']:
                st.write(f"• {sq['sub_query']} ({sq['count']} results)")

        # Show HyDE document if used
        if 'hyde_document' in result['retrieval_info']:
            st.markdown("**HyDE Document:**")
            st.info(result['retrieval_info']['hyde_document'])

    # Display results
    st.subheader("📄 Results")

    for i, res in enumerate(result['results'], 1):
        with st.container():
            # Header with citation and score
            col1, col2, col3 = st.columns([2, 1, 1])

            with col1:
                citation = res.get('citation', f'[{i}]')
                st.markdown(f"### {citation}")

            with col2:
                if 'rerank_score' in res:
                    st.metric("Re-rank", f"{res['rerank_score']:.3f}")

            with col3:
                if 'score' in res:
                    st.metric("Score", f"{res['score']:.3f}")

            # Metadata
            metadata = res.get('metadata', {})
            st.caption(
                f"📄 {metadata.get('source', 'Unknown')} | "
                f"Page {metadata.get('page_number', 'N/A')}"
            )

            # Content
            st.write(res['text'])

            # Show if truncated
            if res.get('truncated'):
                st.caption("⚠️ Content truncated to fit context limits")

            st.divider()




# |||||||||||||||||||||||||||||||||||||||||   QUERY SEARCH (CORRECTED)   ||||||||||||||||||||||||||||||||||||||||||

if query_go:
    # Validation
    results = None
    result = None
    if not user_query or not user_query.strip():
        st.warning("⚠️ Please enter a search query")
    elif search_error or not search_pipeline:
        st.error("❌ Search not available. Please check the error above.")
    else:
        # Check if ChromaDB has documents
        try:
            doc_count = search_pipeline.embedding_pipeline.vector_store.count()

            if doc_count == 0:
                st.warning("⚠️ No documents in ChromaDB. Please process and embed documents first.")
            else:
                st.info(f"📊 Searching through {doc_count:,} chunks in ChromaDB...")

                # ========== RAG 2.0 SEARCH (NEW) ==========
                if search_mode == "RAG 2.0 (Agentic)" and _RAG2_AVAILABLE:
                    with st.spinner("🤖 RAG 2.0 searching with agentic retrieval..."):
                        import time
                        search_start = time.time()

                        # # Initialize RAG 2.0
                        # agentic_rag, _, rag2_error = initialize_rag2_system(
                        #     chroma_path=DEFAULT_CHROMA_DIR,
                        #     device="cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu",
                        #     max_iterations=max_iterations
                        # )
                        #
                        # if rag2_error:
                        #     st.error(f"❌ RAG 2.0 initialization failed: {rag2_error}")
                        # Use the cached RAG 2.0 system initialized at startup
                        agentic_rag = rag2_system
                        rag2_error = rag2_init_error

                        if rag2_error or agentic_rag is None:
                            st.error(f"❌ RAG 2.0 not available: {rag2_error}")

                        else:
                            # Map strategy
                            strategy_map = {
                                "Auto": None,
                                "Simple": RetrievalStrategy.SIMPLE,
                                "Iterative": RetrievalStrategy.ITERATIVE,
                                "Decompose": RetrievalStrategy.DECOMPOSE,
                                "HyDE": RetrievalStrategy.HYDE,
                            }

                            # Query with RAG 2.0
                            result = agentic_rag.query(
                                query=user_query,
                                strategy=strategy_map[strategy_option],
                                top_k=top_k,
                                optimize_context=True,
                            )

                            # Display RAG 2.0 results
                            display_rag2_results(result)

                # ========== RAG 1.0 SEARCH (ORIGINAL) ==========
                else:
                    with st.spinner(f"🔎 Searching using {search_method} method..."):
                        import time
                        search_start = time.time()

                        # Use pipeline's query method (semantic search only for now)
                        if search_method == "dot_product" or search_method == "semantic":
                            query_result = search_pipeline.embedding_pipeline.query(
                                query_text=user_query,
                                top_k=top_k,
                            )

                            # Format results
                            results = []
                            for i in range(len(query_result.get('ids', []))):
                                results.append({
                                    'id': query_result['ids'][i],
                                    'text': query_result['documents'][i],
                                    'metadata': query_result['metadatas'][i],
                                    'distance': query_result['distances'][i],
                                    'score': 1 - query_result['distances'][i]
                                })

                        elif search_method == "bm25":
                            st.warning(
                                "⚠️ BM25 search not yet implemented in integrated mode. Using semantic search instead.")
                            query_result = search_pipeline.embedding_pipeline.query(
                                query_text=user_query,
                                top_k=top_k,
                            )
                            results = []
                            for i in range(len(query_result.get('ids', []))):
                                results.append({
                                    'id': query_result['ids'][i],
                                    'text': query_result['documents'][i],
                                    'metadata': query_result['metadatas'][i],
                                    'distance': query_result['distances'][i],
                                    'score': 1 - query_result['distances'][i]
                                })

                        elif search_method == "hybrid":
                            st.warning(
                                "⚠️ Hybrid search not yet implemented in integrated mode. Using semantic search instead.")
                            query_result = search_pipeline.embedding_pipeline.query(
                                query_text=user_query,
                                top_k=top_k,
                            )
                            results = []
                            for i in range(len(query_result.get('ids', []))):
                                results.append({
                                    'id': query_result['ids'][i],
                                    'text': query_result['documents'][i],
                                    'metadata': query_result['metadatas'][i],
                                    'distance': query_result['distances'][i],
                                    'score': 1 - query_result['distances'][i],
                                    'semantic_score': 1 - query_result['distances'][i],
                                    'bm25_score': 0
                                })

                        search_time = time.time() - search_start

                    # Display RAG 1.0 results
                    display_rag1_results(results, search_time, search_method)

        except Exception as e:
            st.error(f"❌ Search error: {str(e)}")
            LOGGER.error(f"Search failed: {e}", exc_info=True)

st.markdown("---")

# Optional: Add search history
if 'search_history' not in st.session_state:
    st.session_state.search_history = []

#0 if query_go and user_query:
#     st.session_state.search_history.append({
#         'query': user_query,
#         'mode': search_mode,
#         'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
#     })

# if query_go and user_query and results:
#     st.session_state.search_history.append({
#         'query': user_query,
#         'method': search_method,
#         'results_count': len(results),
#         'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
#     })



if query_go and user_query:
    # Track RAG 1.0 queries
    if results is not None and len(results) > 0:
        st.session_state.search_history.append({
            'query': user_query,
            'method': search_method,
            'results_count': len(results),
            'rag_version': '1.0',
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        })
    # Track RAG 2.0 queries
    elif result is not None and isinstance(result, dict):
        st.session_state.search_history.append({
            'query': user_query,
            'method': result.get('retrieval_info', {}).get('strategy', 'unknown'),
            'results_count': result.get('total_results', 0),
            'rag_version': '2.0',
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        })

# Show search history
if st.session_state.search_history:
    with st.expander("📜 Search History"):
        for i, search in enumerate(reversed(st.session_state.search_history[-10:]), 1):
            # st.text(
            #     f"{i}. [{search['timestamp']}] \"{search['query']}\" - {search['mode']}")
            # st.text(
            #     f"{i}. [{search['timestamp']}] \"{search['query']}\" - {search['method']} - {search['results_count']} results")
            rag_badge = search.get('rag_version', '1.0')
            st.text(
                f"{i}. [{search['timestamp']}] RAG {rag_badge} | \"{search['query']}\" - "
                f"{search['method']} - {search['results_count']} results"
            )

if st.button("Restart App"):
    st.write("Restarting...")
    st.rerun()

if st.button("Close App"):
    st.write("Closing Streamlit app...")
    # time.sleep(1)
    os._exit(0)



#
        #         # Perform the search using pipeline's integrated embedding and vector store
        #         with st.spinner(f"🔎 Searching using {search_method} method..."):
        #             import time
        #
        #             search_start = time.time()
        #
        #             # Use pipeline's query method (semantic search only for now)
        #             if search_method == "dot_product" or search_method == "semantic":
        #                 # Use the pipeline's integrated query method
        #                 query_result = search_pipeline.embedding_pipeline.query(
        #                     query_text=user_query,
        #                     top_k=top_k,
        #                 )
        #
        #                 # Format results
        #                 results = []
        #                 for i in range(len(query_result.get('ids', []))):
        #                     results.append({
        #                         'id': query_result['ids'][i],
        #                         'text': query_result['documents'][i],
        #                         'metadata': query_result['metadatas'][i],
        #                         'distance': query_result['distances'][i],
        #                         'score': 1 - query_result['distances'][i]  # Convert distance to similarity
        #                     })
        #
        #             elif search_method == "bm25":
        #                 st.warning(
        #                     "⚠️ BM25 search not yet implemented in integrated mode. Using semantic search instead.")
        #                 # Fallback to semantic
        #                 query_result = search_pipeline.embedding_pipeline.query(
        #                     query_text=user_query,
        #                     top_k=top_k,
        #                 )
        #                 results = []
        #                 for i in range(len(query_result.get('ids', []))):
        #                     results.append({
        #                         'id': query_result['ids'][i],
        #                         'text': query_result['documents'][i],
        #                         'metadata': query_result['metadatas'][i],
        #                         'distance': query_result['distances'][i],
        #                         'score': 1 - query_result['distances'][i]
        #                     })
        #
        #             elif search_method == "hybrid":
        #                 st.warning(
        #                     "⚠️ Hybrid search not yet implemented in integrated mode. Using semantic search instead.")
        #                 # Fallback to semantic
        #                 query_result = search_pipeline.embedding_pipeline.query(
        #                     query_text=user_query,
        #                     top_k=top_k,
        #                 )
        #                 results = []
        #                 for i in range(len(query_result.get('ids', []))):
        #                     results.append({
        #                         'id': query_result['ids'][i],
        #                         'text': query_result['documents'][i],
        #                         'metadata': query_result['metadatas'][i],
        #                         'distance': query_result['distances'][i],
        #                         'score': 1 - query_result['distances'][i],
        #                         'semantic_score': 1 - query_result['distances'][i],
        #                         'bm25_score': 0
        #                     })
        #
        #             search_time = time.time() - search_start
        #
        #         # Display results
        #         if results:
        #             st.success(f"✅ Found {len(results)} results in {search_time:.2f}s")
        #
        #             # Display each result
        #             for i, result in enumerate(results, 1):
        #                 with st.expander(f"📄 Result {i} - Score: {result.get('score', 0):.4f}", expanded=(i == 1)):
        #                     # Show the text
        #                     st.markdown("**Text:**")
        #                     st.write(result['text'])
        #
        #                     # Show metadata in columns
        #                     st.markdown("**Metadata:**")
        #                     meta = result.get('metadata', {})
        #
        #                     col1, col2, col3 = st.columns(3)
        #                     with col1:
        #                         st.markdown(f"**Source:** {meta.get('source', 'N/A')}")
        #                     with col2:
        #                         st.markdown(f"**Page:** {meta.get('page_number', 'N/A')}")
        #                     with col3:
        #                         chunk_id = meta.get('chunk_id', 'N/A')
        #                         display_id = chunk_id[:8] + "..." if len(chunk_id) > 8 else chunk_id
        #                         st.markdown(f"**Chunk ID:** {display_id}")
        #
        #                     # Show scores if hybrid
        #                     if search_method == "hybrid":
        #                         score_col1, score_col2, score_col3 = st.columns(3)
        #                         with score_col1:
        #                             st.metric("Hybrid Score", f"{result.get('score', 0):.4f}")
        #                         with score_col2:
        #                             st.metric("Semantic", f"{result.get('semantic_score', 0):.4f}")
        #                         with score_col3:
        #                             st.metric("BM25", f"{result.get('bm25_score', 0):.4f}")
        #
        #                     # Show raw metadata as JSON
        #                     with st.expander("🔍 View Full Metadata"):
        #                         st.json(meta)
        #         else:
        #             st.warning("No results found. Try a different query or search method.")
        #
        # except Exception as e:
        #     st.error(f"❌ Search error: {str(e)}")
        #     LOGGER.error(f"Search failed: {e}", exc_info=True)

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
#



