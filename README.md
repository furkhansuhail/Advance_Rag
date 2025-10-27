Advanced RAG Pipeline with ChromaDB Vector Store
Table of Contents 
    Overview
    Architecture
    Technical Stack
    Core Components
    Design Decisions & Rationale
    Installation
    Usage
    Pipeline Flow
    Performance Optimization
    Troubleshooting
    API Reference


Overview
This is a production-grade Retrieval-Augmented Generation (RAG) pipeline designed for semantic document search and 
retrieval. The system processes PDF documents, generates embeddings, stores them in a persistent vector database, 
and enables fast semantic search.

Key Features

    Multi-stage PDF processing pipeline with text extraction and cleaning
    Intelligent text chunking using sentence-aware tokenization
    High-performance embedding generation with GPU acceleration
    Persistent vector storage using ChromaDB
    Content-based deduplication to prevent redundant storage
    Streamlit UI for interactive document processing and search
    Cached architecture to prevent resource conflicts
    Progress tracking for long-running operations


Architecture

    High-Level System Design

![high_level_system_design.png](readme_images/high_level_system_design.png)


Component Interaction Flow

    PDF Files
       ↓
    unpacking_Directory.py ──→ Validates and lists PDF files
       ↓
    reading_documents.py ──→ Extracts text using PyMuPDF
       ↓
    Sentencizing.py ──→ Splits into sentences using BlingFire
       ↓
    token_chunker.py ──→ Creates overlapping token-based chunks
       ↓
    deduplications.py ──→ Generates content hashes and removes duplicates
       ↓
    embeddings.py ──→ Generates vector embeddings using SentenceTransformers
       ↓
    embedding_handler.py ──→ Orchestrates embedding + ChromaDB integration
       ↓
    chroma_store.py ──→ Stores embeddings with metadata in ChromaDB
       ↓
    search_module.py ──→ Retrieves relevant chunks using similarity search


Technical Stack - Core Dependencies

<div align="left">
  <img src="readme_images/Core_Dependencies.png" alt="Core Dependencies" width="30%">
</div>
 

Optional Dependencies

    psutil: System resource monitoring
    tqdm: Progress bars for batch operations

Core Components

1. PDF Reading Module (reading_documents.py)
Purpose: Extract and clean text from PDF documents
Design Rationale:
    PyMuPDF chosen over alternatives (PyPDF2, pdfplumber) for:
        10-100x faster text extraction
        Better handling of complex PDF layouts
        Native support for multiple text extraction modes
        Minimal memory footprint

    Key Features:

        pythondef read_pdf_files(pdf_paths, approx_chars_per_token=4):
            """
            Extract text from PDFs with metadata tracking
            
            Returns: List[Dict] with structure:
                {
                    'file_name': str,
                    'page_number': int,
                    'text': str (cleaned),
                    'page_char_count': int,
                    'page_word_count': int,
                    'page_token_count': int (estimated),
                    'is_empty': bool
                }
            """
Text Cleaning Pipeline:

    1. Unicode Normalization (NFKC):
        Converts compatibility characters to standard forms
        Example: ① → 1, ½ → 1/2

    2. Windows-1252 Artifact Correction:
        Fixes common encoding issues from PDF generation
        \x91 → ' (smart quote), \x96 → – (en-dash)

    3. Control Character Removal:
        Strips non-printable characters (0x00-0x1F, 0x7F-0x9F)
        Preserves semantic structure (\n, \t)

    4. Paragraph Preservation:
        Uses sentinel token (➞) to preserve paragraph boundaries
        Critical for maintaining document structure in chunks

    5. Whitespace Normalization:
        Collapses multiple spaces to single space
        Removes leading/trailing whitespace
    
Why This Approach:

    Semantic Preservation: Maintains meaning while removing noise
    Embedding Quality: Clean text produces better embeddings
    Consistent Format: Normalizes text from various PDF sources


2. Sentence Segmentation (Sentencizing.py)

        Purpose: Split text into semantically meaningful sentences
        Design Rationale:
            BlingFire chosen over alternatives (spaCy, NLTK) for:
                * 10-100x faster than spaCy
                * Rule-based (no model loading overhead)
                * Handles abbreviations and edge cases well
                * Zero dependencies beyond the library

Implementation:

    pythondef sentencize_pages_fast(
        pages_and_text_list,
        backend="blingfire",  # blingfire | spacy | regex
        n_process=1,
        batch_size=64
    ):
        """
        Adds 'sentences' field to each page dict
        
        Backend Options:
        - blingfire: Fastest, rule-based (recommended)
        - spacy: Slower, ML-based, more accurate for complex text
        - regex: Fallback, simple split on [.!?]
        """
Why Sentence-Level Segmentation:

    * Natural Semantic Boundaries: Sentences are coherent units of meaning
    * Better Chunking: Chunks won't split mid-sentence
    * Improved Retrieval: More precise matching granularity
    * Context Preservation: Each chunk maintains full thoughts

Validation:

    pythondef validate_page_data(pages_and_text_list):
        """
        Detects issues:
        - Empty pages (text extraction failures)
        - Pages with no sentences (segmentation issues)
        - Abnormal sentence counts (potential errors)
        
        Reports:
        - Total/average sentences per page
        - Percentage of empty pages
        - Warnings for suspicious patterns
        """

3. Token-Based Chunking (token_chunker.py)

    Purpose: Create fixed-size chunks with controlled overlap
    
        Design Rationale:
            Why Token-Based (Not Character-Based):
            * Embedding Models Have Token Limits: Most models cap at 512 tokens
            * Predictable Sizing: Ensures chunks fit within model context windows
            * Semantic Completeness: Prevents mid-word splits
            * Memory Efficiency: Fixed-size chunks = predictable memory usage

Why Overlapping Chunks:

    * Context Continuity: Information at chunk boundaries isn't lost
    * Better Retrieval: Query terms near boundaries appear in multiple chunks
    * Redundancy for Robustness: Important concepts captured multiple times

Implementation:

    pythondef chunk_pages_in_batches(
        pages_and_text_list,
        target_tokens=250,        # Target chunk size
        overlap_tokens=50,        # Overlap between chunks
        approx_chars_per_token=4, # Estimation ratio
        skip_empty=True,          # Skip pages with no sentences
        validate_input=True       # Pre-flight validation
    ):
        """
        Chunking Algorithm:
        
        1. For each page's sentences:
           - Count tokens per sentence (BlingFire)
           - Accumulate sentences until target_tokens reached
           - Create chunk with metadata
           
        2. For overlapping:
           - Backtrack overlap_tokens worth of sentences
           - Start next chunk from overlap position
           
        3. Skip empty pages (optional):
           - Prevents empty chunks from failed extraction
           - Logs warnings for debugging
        """

Token Counting Methods:

    # Priority order:
    1. count_tokens_blingfire()  # Fastest, most accurate
    2. count_tokens_whitespace() # Fast fallback
    3. estimate_tokens_by_chars() # Fastest, least accurate

Why This Design:

    * Performance: Batch processing reduces overhead
    * Memory Safety: drop_text=True removes large text fields after processing
    * Multiprocessing Support: Can parallelize across CPU cores
    * Progress Tracking: Callback support for UI updates
    * Validation: Pre-flight checks catch data issues early

Alternative: Sentence-Count Chunking

    def chunk_by_sentence_count(
        pages_and_text_list,
        sentences_per_chunk=10,
        chunk_overlap=2
    ):
        """
        Simpler alternative when token precision isn't critical
        
        Pros:
        - Faster (no token counting)
        - Simpler implementation
        
        Cons:
        - Variable chunk sizes
        - May exceed model limits
        """

Chunk Metadata:

    python{
        'chunk_id': str,           # Unique identifier
        'chunk_text': str,         # The actual text
        'chunk_token_count': int,  # Actual token count
        'sentence_count': int,     # Number of sentences
        'page_number': int,        # Source page
        'file_name': str,          # Source file
        'source': str              # Full file path
    }

4. Deduplication System (deduplications.py)

   Purpose: Prevent duplicate content from consuming storage and compute 
    
        Design Rationale:
            Why Content-Based Deduplication:
            Same Content from Multiple Sources: PDFs may have overlapping sections
            Repeated Patterns: Headers, footers, boilerplate text
            Multiple Versions: Updated documents with similar content
            Storage Efficiency: Avoid storing identical vectors
            Faster Search: Fewer vectors to compare against

Hash Generation Strategies:

    def generate_stable_chunk_id(chunk, strategy):
        """
        Strategy Options:
        
        1. content_only:
           - Hash: SHA256(normalized_text)
           - Use: When chunking params won't change
           - Pro: Most aggressive deduplication
           
        2. content_with_tokens (DEFAULT):
           - Hash: SHA256(normalized_text + token_count)
           - Use: When chunking params may change
           - Pro: Detects when same text is chunked differently
           
        3. position_based:
           - Hash: SHA256(file + page + chunk_index + text_sample)
           - Use: When you want to preserve empty chunks
           - Pro: No false collisions on empty chunks
           
        4. legacy:
           - Original implementation for backwards compatibility
        """
Why SHA256:

    * Collision Resistance: Virtually impossible to have false duplicates
    * Fixed Length: 64 hex chars = 32 bytes (efficient storage)
    * Fast: Hardware-accelerated on modern CPUs
    * Standard: Widely supported, no dependencies

Deduplication Workflow:
    
    # 1. Add stable IDs to all chunks
    add_stable_ids_to_chunks(chunks, strategy="content_with_tokens")
    
    # 2. Analyze duplicates
    stats = analyze_duplicates(chunks)
    # Returns: total, unique, duplicate count, groups, etc.
    
    # 3. Deduplicate with strategy
    unique_chunks = deduplicate_chunks_simple(
        chunks,
        strategy="merge_metadata"  # keep_first | keep_last | merge_metadata
    )

Merge Metadata Strategy:

    def _merge_chunk_metadata(group):
        """
        When duplicates found:
        - Keep first occurrence's text
        - Merge metadata from all occurrences
        - Track source files and pages
        - Count occurrences
        
        Result:
        {
            ...original_chunk_fields,
            'source_files': [file1, file2, ...],
            'source_pages': [{file, page}, ...],
            'occurrence_count': int,
            'first_seen_file': str,
            'last_seen_file': str
        }
        """
Why This Approach:

    * Audit Trail: Know where duplicates came from
    * Reversible: Can reconstruct original chunks if needed
    * Informative: Helps identify document relationships
    * Flexible: Choose different strategies based on use case

Validation & Statistics:

    class DeduplicationAnalyzer:
        """
        Comprehensive analysis of duplicate chunks
        
        Reports:
        - Total vs unique chunk counts
        - Deduplication rate percentage
        - Empty chunk detection
        - Largest duplicate groups
        - Suspicious patterns (warnings)
        
        Warnings for:
        - >50% deduplication rate (data quality issue?)
        - >50% empty chunks (extraction failure?)
        - All chunks identical (critical error)
        """

5. Embedding Generation (embeddings.py)

    Purpose: Convert text chunks into dense vector representations
    Design Rationale:

        Why SentenceTransformers:
        * State-of-the-Art Quality: Trained on massive semantic similarity datasets
        * Pre-trained Models: No training required, ready to use
        * Efficient: Optimized for batch processing
        * Flexible: Support for hundreds of models
        * GPU Acceleration: Native PyTorch support

    Model Selection: BAAI/bge-large-en-v1.5
    <div align="left">
      <img src="readme_images/ModelSelection.png" alt="Core Dependencies" width="50%">
    </div>
     
Alternative Models:

    # Smaller/Faster:
    "all-MiniLM-L6-v2"  # 384 dim, 80MB, faster but less accurate
    
    # Multilingual:
    "paraphrase-multilingual-mpnet-base-v2"  # 768 dim, supports 50+ languages
    
    # Domain-Specific:
    "allenai/specter"  # Scientific papers
    "sentence-transformers/msmarco-distilbert-base-v4"  # Search-optimized

    Implementation:

    class EmbeddingGenerator:
    """
    Batch embedding generation with GPU support
    
    Features:
    - Lazy model loading (only when needed)
    - Automatic device detection (CUDA > MPS > CPU)
    - Batch processing for efficiency
    - Progress tracking
    - Normalization (L2 norm for cosine similarity)
    - Memory management (cleanup after batches)
    """
    
    def embed_chunks(self, chunks, text_field="text"):
        """
        Process Flow:
        
        1. Load model (if not loaded)
        2. Extract text from chunks
        3. Process in batches (batch_size=32 default)
        4. Normalize embeddings (optional)
        5. Attach embeddings to chunks
        6. Cleanup GPU memory
        7. Return chunks with embeddings
        """

Why Batch Processing:

    GPU Efficiency: Amortize kernel launch overhead
    Throughput: 10-100x faster than single-item processing
    Memory Control: Process large datasets in manageable chunks
    Progress Tracking: Update UI between batches

Device Selection Logic:

    def get_embedding_device(preferred=None):
        """
        Priority Order:
        1. User preference (if valid)
        2. CUDA GPU (if available)
        3. Apple MPS (M1/M2 Macs)
        4. CPU (fallback)
        
        Rationale:
        - CUDA: 10-50x faster than CPU
        - MPS: 3-10x faster than CPU on Apple Silicon
        - CPU: Always available, slower but functional
        """

Normalization:

    normalize_embeddings=True  # DEFAULT

    Why normalize:
    - Cosine similarity = dot product of normalized vectors
    - Faster search (dot product vs cosine formula)
    - Numerical stability
    - Standard practice for semantic search

Memory Management:

    def cleanup_after_batch():
        """
        After each batch:
        1. torch.cuda.empty_cache()  # Free GPU memory
        2. gc.collect()              # Python garbage collection
        
        Why:
        - Prevents OOM errors on large datasets
        - Allows longer processing runs
        - Reduces peak memory usage
        """


6. ChromaDB Integration (chroma_store.py, embedding_handler.py)

    Purpose: Persistent vector storage with fast similarity search
    
    Design Rationale:

       Why ChromaDB:
            Persistent Storage: Data survives process restarts
            HNSW Indexing: Sub-linear search time (O(log n))
            Metadata Support: Rich filtering capabilities
            Embedded: No separate server process required
            Familiar API: Similar to Pinecone, Weaviate
            Open Source: No vendor lock-in
    
    Alternative Vector DBs Considered:
    <div align="left">
      <img src="readme_images/VectorDB.png" alt="Core Dependencies" width="50%">
    </div>    

    ChromaDB Configuration:


    class ChromaVectorStore:
        """
        Wrapper around ChromaDB with best practices
        
        Settings:
        - anonymized_telemetry=False  # Privacy
        - allow_reset=True            # Development convenience
        - hnsw:space="cosine"         # Distance metric
        """
        
        def __init__(self, persist_dir, collection_name):
            """
            Persistent Client:
            - Stores data on disk at persist_dir
            - Creates collection if not exists
            - Loads existing collection if present
            
            Collection:
            - Named container for vectors
            - Isolated from other collections
            - Can have multiple per database
            """

Why Cosine Similarity:

    Normalized Vectors: Our embeddings are L2-normalized
    Angular Distance: Measures angle between vectors
    Scale Invariant: Doesn't depend on vector magnitude

    Standard: Used by most semantic search systems
    
        chunk_metadata = {
        # Required fields
        'chunk_id': str,        # Original chunk identifier
        'file_name': str,       # Source file
        'page_number': int,     # Source page
        
        # Optional fields (preserved from chunking)
        'chunk_token_count': int,
        'sentence_count': int,
        'source': str,          # Full file path
        
        # Deduplication fields (if merged)
        'source_files': List[str],
        'occurrence_count': int,
        
        # Any custom fields from your processing
        }

    Storage ID Strategy:
        
        # Use content hash as ID (from deduplication)
        id_field = "stable_chunk_id"  # or "text_hash"
        
        Why:
        - Automatic deduplication at storage layer
        - Idempotent: Can re-run pipeline safely
        - Skip existing: Only process new content
    
    Integrated Embedding Pipeline:
        
        class IntegratedEmbeddingPipeline:
            """
            Combines:
            - Embedding generation (embeddings.py)
            - Deduplication (deduplications.py)
            - Vector storage (chroma_store.py)
            
            Workflow:
            1. Add content hashes to chunks
            2. Check which chunks already exist in ChromaDB
            3. Generate embeddings for new chunks only
            4. Store embeddings with metadata
            5. Return statistics
            """
            
            def process_chunks(self, chunks, skip_existing=True):
                """
                Intelligent Processing:
                
                if skip_existing:
                    existing_ids = vector_store.check_existing_ids(chunk_ids)
                    new_chunks = [c for c in chunks if c.id not in existing_ids]
                    embeddings = generate_embeddings(new_chunks)
                    vector_store.add(new_chunks, embeddings)
                
                Returns:
                    {
                        'added': int,           # New chunks stored
                        'skipped': int,         # Already existed
                        'already_in_db': int,   # Pre-existing count
                        'total_in_chroma': int  # Final total
                    }
                """
        
    Why Skip Existing:
        Incremental Updates: Add new documents without reprocessing old ones
        Cost Savings: Don't regenerate embeddings unnecessarily
        Idempotency: Safe to re-run pipeline
        Time Savings: Only process what's needed

    Query Interface:
        def query(
            query_text: str,
            top_k: int = 5,
            metadata_filter: Dict = None
        ):
            """
            Search Process:
            
            1. Embed query text (same model as chunks)
            2. Compute similarity to all stored vectors
            3. Rank by similarity score
            4. Apply metadata filters (optional)
            5. Return top_k results
            
            Returns:
                {
                    'ids': List[str],
                    'documents': List[str],
                    'metadatas': List[Dict],
                    'distances': List[float],  # Cosine distance (0 = identical)
                    'scores': List[float]       # Similarity score (1 = identical)
                }
            """

    HNSW Index Explained:
        Hierarchical Navigable Small World (HNSW):

        - Graph-based structure
        - Multiple layers of skip lists
        - Fast approximate nearest neighbor search
        - O(log n) query time vs O(n) for brute force
        - Highly parallelizable
        - Trade-off: 100% recall vs speed (typically 99%+ at high speed)
        
        Construction Parameters (ChromaDB defaults):
        - M=16: Connections per node
        - ef_construction=200: Index build quality
        - ef_search=10: Query time quality
        
        Our use: Default settings work well for <1M vectors


    
7. Streamlit UI Integration (app_ui.py)

       Purpose: Interactive interface for pipeline execution and search
    
       Design Rationale:

       Why Streamlit:

       Rapid Development: Python-only, no HTML/CSS/JS
       Reactive: Auto-reruns on user interaction
       Built-in Widgets: File pickers, sliders, buttons, etc.
       Session State: Preserves data across reruns
       Deployment: One-command deploy to Streamlit Cloud
        
       Critical Design Pattern: Cached Resources


        @st.cache_resource(show_spinner=False)
        def get_or_create_pipeline(...):
            """
            Problem:
            - Streamlit reruns entire script on every interaction
            - Creating new ChromaDB client each time → conflict error
            - Loading embedding model each time → slow
            
            Solution:
            - @st.cache_resource caches the returned object
            - Same parameters → returns cached instance
            - Different parameters → creates new instance
            - Pipeline created once, reused for all operations
            
            Critical:
            - No Streamlit UI elements inside (causes cache replay error)
            - Console-only logger (no Streamlit handlers)
            - Returns (object, error) tuple for error handling
            """

        Why Console Logger in Cached Function:
        
        # PROBLEM:
        @st.cache_resource
        def get_pipeline(_logger):  # _logger has StreamlitHandler
            # When cache replays, StreamlitHandler tries to write to UI
            # But UI elements don't exist in replay context
            # → CacheReplayClosureError
            
        # SOLUTION:
        @st.cache_resource
        def get_pipeline():
            cache_logger = logging.getLogger("CachedPipeline")
            cache_logger.addHandler(logging.StreamHandler())  # Console only
            # Safe to replay - no UI dependencies


        Session State Management:
        # Preserves data across reruns
        st.session_state.pipeline_instance = pipeline
        st.session_state.processed_files = selected_files
        st.session_state.processing_stats = stats
        
        Why:
        - User actions trigger reruns
        - Need to remember what was processed
        - Avoid reprocessing on every interaction
        - Enable features like "skip if already processed"

Progress Tracking:
    
    def update_progress(percent: int, current: int, total: int):
        """
        Callback from pipeline:
        
        progress_bar.progress(percent / 100)
        status_text.text(f"Processing: {percent}% ({current}/{total})")
        
        Why:
        - Long-running operations need user feedback
        - Prevents "is it frozen?" confusion
        - Shows estimated completion
        - Professional UX
        """
    
    Search Integration:
        # Uses same cached pipeline instance
        search_pipeline = get_or_create_pipeline(...)
        
        # Direct access to vector store
        doc_count = search_pipeline.embedding_pipeline.vector_store.count()
        results = search_pipeline.embedding_pipeline.query(query_text, top_k)
        
        Why:
        - Single ChromaDB instance (no conflicts)
        - No separate search engine to initialize
        - Consistent configuration
        - Simpler architecture
    
    UI Layout Strategy:
        
        Sidebar:
        ├── Settings
        │   ├── Model info (read-only)
        │   ├── GPU detection
        │   ├── CPU/RAM info
        │   ├── Processing parameters (sliders)
        │   └── Storage location
        │
        Main Area:
        ├── 1. PDF Selection
        │   ├── Directory picker
        │   ├── File list
        │   └── Confirmation
        │
        ├── 2. Pipeline Execution
        │   ├── Run button
        │   ├── Progress bar
        │   └── Results/stats
        │
        └── 3. Search Interface
            ├── Query input
            ├── Search parameters
            ├── Results display
            └── Search history

    Why This Layout:
        Progressive Disclosure: One step at a time
        Clear Flow: Linear workflow (select → process → search)
        Settings in Sidebar: Don't clutter main workflow
        Collapsible Sections: Reduce visual noise
    
    Design Decisions & Rationale
    
    Decision 1: Token-Based Chunking (Not Fixed Character Length)
        Reasoning:
            Embedding Model Limits: Models have token limits (not character limits)
            Predictability: Ensures chunks fit within context windows
            Fair Comparison: All chunks have similar semantic content
            Optimization: Can tune chunk size for retrieval vs context trade-off
        
        Trade-offs:
            More complex implementation
            Requires token counting (slight overhead)
            Worth it: Better retrieval quality, no model errors
            
    Decision 2: Sentence-Aware Chunking (Not Arbitrary Splits)
        Reasoning:
            Semantic Coherence: Don't split mid-sentence
            Context Preservation: Each chunk has complete thoughts
            Better Retrieval: Chunks are meaningful units
            User Experience: Retrieved text makes sense
        
        Trade-offs:
            Requires sentence segmentation step
            Variable chunk sizes (within range)
            Worth it: Dramatically better search quality
            
    Decision 3: Overlapping Chunks
        Reasoning:
            Boundary Problem: Important info at chunk edges
            Redundancy: Critical concepts appear multiple times
            Better Recall: More likely to retrieve relevant chunks
            Context Continuity: Next chunk has previous context
        
        Trade-offs:
            20-40% more storage (50 token overlap on 250 token chunks)
            Duplicate content in results (can filter)
            Worth it: Significantly improves recall
        
    Overlap Tuning:
        Small overlap (10-20%): More storage efficient, risk missing info
        Medium overlap (20-30%): Balanced (RECOMMENDED)
        Large overlap (40-50%): Maximum recall, high redundancy

        Decision 4: Content-Based Deduplication (Not Position-Based)
        Reasoning:
            True Duplicates: Same content from different sources
            Storage Efficiency: Don't store identical vectors
            Search Efficiency: Fewer vectors to compare
            Update Handling: New version of document only stores diffs
        
        Trade-offs:
            Computation overhead (hashing)
            Complex ID management
            Worth it: 30-70% storage savings in practice

    Decision 5: ChromaDB (Not FAISS or Pinecone)
        Reasoning:
            Persistence: FAISS doesn't persist, Pinecone requires server
            Metadata: FAISS has no metadata, ChromaDB has rich filtering
            Simplicity: Embedded database, no infrastructure
            Cost: Open source, no API fees
            Development Speed: Familiar interface, good docs
        
        Trade-offs:
            FAISS is faster for pure vector search
            Pinecone has better scaling
            Worth it: Balanced performance, ease of use, cost

    Decision 6: BAAI/bge-large-en-v1.5 Model
        Reasoning:
            Quality: Top-tier on MTEB benchmark
            Size: 1024 dimensions = rich representations
            Efficiency: Reasonable size (1.3GB)
            Community: Well-tested, widely used
            License: MIT (commercial use OK)
        
        Trade-offs:
            Slower than smaller models (MiniLM)
            More memory than base models
            Worth it: Retrieval quality is paramount

    Decision 7: Single Pipeline Instance (Cached)
        Reasoning:
            Streamlit Constraint: Script reruns on every interaction
            Resource Management: One ChromaDB client, one model
            Consistency: All operations use same configuration
            Performance: Don't reload model on every rerun

        Trade-offs:
            More complex caching logic
            Careful logger management
            Worth it: Prevents conflicts, much faster

    Decision 8: Batch Processing Throughout
        Reasoning:
            GPU Efficiency: Amortize kernel launch overhead
            Throughput: 10-100x faster than single-item
            Memory Management: Process in chunks
            Progress Tracking: Natural update points
        
        Trade-offs:
            More complex code
            Batch size tuning required
            Worth it: Essential for real-world performance

    Decision 9: Multiprocessing Support (Optional)
        Reasoning:
            CPU-Bound Operations: Text processing, sentence segmentation
            Parallelization: Use multiple cores when available
            Flexibility: Can disable for Streamlit compatibility
            Performance: 2-8x speedup on multi-core systems

        Trade-offs:
            Process overhead (spawning, IPC)
            Memory multiplication (n_process × memory)
            Complexity (thread safety, shared state)
            Worth it: Significant speedup for large documents

        Why Disabled in Streamlit:
            Streamlit's execution model conflicts with multiprocessing
            Cache mechanism doesn't work well with child processes
            Single-threaded mode still reasonably fast
            Can use multiprocessing in CLI mode

    Decision 10: Progressive Validation
        Reasoning:
            Fail Fast: Catch errors early in pipeline
            Debugging: Know where things went wrong
            Data Quality: Report issues for fixing
            User Feedback: Warn about suspicious patterns

    Validation Points:
        1. PDF Loading: File exists, is valid PDF
        2. Text Extraction: Pages have content
        3. Sentence Segmentation: Reasonable sentence counts
        4. Chunking: No empty chunks, token counts in range
        5. Deduplication: Not >80% duplicates (red flag)
        6. Embedding: Vectors have correct dimension
        7. Storage: Chunks stored successfully
        
        Trade-offs:
            Slight performance overhead
            More code complexity
            Worth it: Prevents silent failures, aids debugging


    *************************************************************************************
    Installation - Prerequisites
    *************************************************************************************
    # Python 3.9+
    python --version
    
    # pip (latest)
    pip install --upgrade pip

    Option 1: pip install (Recommended)
        # Clone repository
        git clone <repository_url>
        cd advanced-rag-pipeline
        
        # Install dependencies
        pip install -r requirements.txt
    

    requirements.txt
        # Core dependencies
        chromadb>=0.4.0
        sentence-transformers>=2.2.0
        pymupdf>=1.23.0
        blingfire>=0.1.8
        streamlit>=1.28.0
        numpy>=1.24.0
        tqdm>=4.65.0
        
        # Optional but recommended
        torch>=2.0.0
        psutil>=5.9.0
        
        # For development
        pytest>=7.4.0
        black>=23.7.0

    Verify Installation
        # Test imports
        python -c "import chromadb; import sentence_transformers; import fitz; print('✅ All imports successful')"
        
        # Check GPU availability
        python -c "import torch; print('GPU available:', torch.cuda.is_available())"

    Usage
        1. Command Line Interface
            
            from rag_pipeline.core.pipeline import AdvanceRAGPipeline
            from pathlib import Path
            
            # Initialize pipeline
            pipeline = AdvanceRAGPipeline(
                target_tokens=250,
                overlap_tokens=50,
                embed_model_name="BAAI/bge-large-en-v1.5",
                embed_device="cuda",  # or "cpu"
                chroma_path="data/vectorstores/chroma",
                sentences_per_chunks=10,
                chunk_overlap=2,
            )
            
            # Process documents
            pdf_paths = [Path("document1.pdf"), Path("document2.pdf")]
            stats = pipeline.run_text_to_embedding_pipeline(
                selected_files_path=pdf_paths,
                skip_existing_in_chroma=True,
            )
            
            print(stats)
    
        2. Streamlit UI
            # Run the application
            streamlit run app_ui.py
            
            # Open browser to http://localhost:8501
    
            Workflow:
                Enter directory path with PDFs
                Select files to process
                Adjust parameters in sidebar
                Click "Run Pipeline"
                Enter search queries
                View results

        3. Python API
            # Search existing database
            from rag_pipeline.embeddings.embedding_handler import IntegratedEmbeddingPipeline
            
            # Initialize
            search_pipeline = IntegratedEmbeddingPipeline(
                chroma_path="data/vectorstores/chroma",
                model_name="BAAI/bge-large-en-v1.5",
            )
            
            # Query
            results = search_pipeline.query(
                query_text="What is machine learning?",
                top_k=5,
                metadata_filter={"file_name": "textbook.pdf"}  # Optional
            )
            
            # Process results
            for result in results['documents']:
                print(f"Score: {result['score']}")
                print(f"Text: {result['text']}")
                print(f"Source: {result['metadata']['file_name']}, Page {result['metadata']['page_number']}")
                print("---")

        
        Pipeline Flow
        Complete Processing Flow

        ┌─────────────────────────────────────────────────────────────┐
        │ STAGE 1: Document Loading                                   │
        │ Module: unpacking_Directory.py, reading_documents.py        │
        ├─────────────────────────────────────────────────────────────┤
        │ Input:  List[Path] (PDF files)                              │
        │ Output: List[Dict] (pages with text)                        │
        │                                                             │
        │ Steps:                                                      │
        │ 1. Validate PDF files exist                                 │
        │ 2. Extract text from each page (PyMuPDF)                    │
        │ 3. Clean and normalize text                                 │
        │ 4. Calculate metadata (char/word/token counts)              │
        │ 5. Flag empty pages                                         │
        │                                                             │
        │ Statistics:                                                 │
        │ - Files processed: N                                        │
        │ - Total pages: M                                            │
        │ - Empty pages: K                                            │
        └─────────────────────────────────────────────────────────────┘
                                    ↓
        ┌─────────────────────────────────────────────────────────────┐
        │ STAGE 2: Sentence Segmentation                              │
        │ Module: Sentencizing.py                                     │
        ├─────────────────────────────────────────────────────────────┤
        │ Input:  List[Dict] (pages with text)                        │
        │ Output: List[Dict] (pages with sentences)                   │
        │                                                             │
        │ Steps:                                                      │
        │ 1. Split text into sentences (BlingFire)                    │
        │ 2. Validate sentence counts                                 │
        │ 3. Add 'sentences' field to each page                       │
        │                                                             │
        │ Statistics:                                                 │
        │ - Total sentences: N                                        │
        │ - Avg sentences/page: M                                     │
        │ - Pages with no sentences: K (warning)                      │
        └─────────────────────────────────────────────────────────────┘
                                    ↓
        ┌─────────────────────────────────────────────────────────────┐
        │ STAGE 3: Token-Based Chunking                               │
        │ Module: token_chunker.py                                    │
        ├─────────────────────────────────────────────────────────────┤
        │ Input:  List[Dict] (pages with sentences)                   │
        │ Output: List[Dict] (chunks with metadata)                   │
        │                                                             │
        │ Steps:                                                      │
        │ 1. Count tokens in each sentence                            │
        │ 2. Accumulate sentences until target_tokens reached         │
        │ 3. Create chunk with metadata                               │
        │ 4. Backtrack for overlap                                    │
        │ 5. Repeat until all sentences processed                     │
        │                                                             │
        │ Statistics:                                                 │
        │ - Total chunks: N                                           │
        │ - Avg tokens/chunk: M                                       │
        │ - Avg sentences/chunk: K                                    │
        │ - Empty chunks: 0 (skip_empty=True)                         │
        └─────────────────────────────────────────────────────────────┘
                                    ↓
        ┌─────────────────────────────────────────────────────────────┐
        │ STAGE 4: Deduplication                                      │
        │ Module: deduplications.py                                   │
        ├─────────────────────────────────────────────────────────────┤
        │ Input:  List[Dict] (chunks)                                 │
        │ Output: List[Dict] (unique chunks with stable IDs)          │
        │                                                             │
        │ Steps:                                                      │
        │ 1. Generate content hash for each chunk                     │
        │ 2. Group chunks by hash (find duplicates)                   │
        │ 3. Merge metadata for duplicate groups                      │
        │ 4. Keep one representative per group                        │
        │ 5. Add stable_chunk_id to each chunk                        │
        │                                                             │
        │ Statistics:                                                 │
        │ - Input chunks: N                                           │
        │ - Unique chunks: M                                          │
        │ - Duplicates removed: N-M                                   │
        │ - Deduplication rate: (N-M)/N × 100%                        │
        └─────────────────────────────────────────────────────────────┘
                                    ↓
        ┌─────────────────────────────────────────────────────────────┐
        │ STAGE 5: Embedding Generation                               │
        │ Module: embeddings.py                                       │
        ├─────────────────────────────────────────────────────────────┤
        │ Input:  List[Dict] (unique chunks)                          │
        │ Output: numpy.ndarray (embeddings) + updated chunks         │
        │                                                             │
        │ Steps:                                                      │
        │ 1. Load embedding model (cached)                            │
        │ 2. Extract text from chunks                                 │
        │ 3. Process in batches (batch_size=32)                       │
        │ 4. Generate embeddings (SentenceTransformers)               │
        │ 5. Normalize vectors (L2 norm)                              │
        │ 6. Attach embeddings to chunks                              │
        │ 7. Cleanup GPU memory                                       │
        │                                                             │
        │ Statistics:                                                 │
        │ - Chunks embedded: N                                        │
        │ - Embedding dimension: 1024                                 │
        │ - Time elapsed: M seconds                                   │
        │ - Throughput: N/M chunks/sec                                │
        └─────────────────────────────────────────────────────────────┘
                                    ↓
        ┌─────────────────────────────────────────────────────────────┐
        │ STAGE 6: Vector Storage                                     │
        │ Module: chroma_store.py, embedding_handler.py               │
        ├─────────────────────────────────────────────────────────────┤
        │ Input:  List[Dict] (chunks with embeddings)                 │
        │ Output: Stored in ChromaDB                                  │
        │                                                             │
        │ Steps:                                                      │
        │ 1. Check which chunks already exist (by stable_chunk_id)    │
        │ 2. Filter to only new chunks                                │
        │ 3. Prepare data for ChromaDB format                         │
        │ 4. Upsert embeddings with metadata                          │
        │ 5. Create/update HNSW index                                 │
        │                                                             │
        │ Statistics:                                                 │
        │ - Chunks added: N                                           │
        │ - Chunks skipped (existing): M                              │
        │ - Total in database: N+M+previous                           │
        │ - Storage time: K seconds                                   │
        └─────────────────────────────────────────────────────────────┘
                                    ↓
        ┌─────────────────────────────────────────────────────────────┐
        │ RESULT: Indexed Vector Database                             │
        │                                                             │
        │ Ready for:                                                  │
        │ - Semantic search queries                                   │
        │ - Metadata filtering                                        │
        │ - Top-K retrieval                                           │
        │ - Hybrid search (future)                                    │
        └─────────────────────────────────────────────────────────────┘


Query Flow

    User Query: "What is machine learning?"
                ↓
    ┌─────────────────────────────────────────┐
    │ 1. Query Embedding                      │
    │ - Use same model as documents           │
    │ - Generate 1024-dim vector              │
    │ - Normalize (L2 norm)                   │
    └─────────────────────────────────────────┘
                    ↓
    ┌─────────────────────────────────────────┐
    │ 2. Similarity Search                    │
    │ - ChromaDB HNSW index lookup            │
    │ - Compute cosine similarity             │
    │ - Rank by similarity score              │
    │ - Apply metadata filters (optional)     │
    └─────────────────────────────────────────┘
                    ↓
    ┌─────────────────────────────────────────┐
    │ 3. Return Top-K Results                 │
    │ - IDs, texts, metadata, scores          │
    │ - Sorted by relevance                   │
    │ - Formatted for display                 │
    └─────────────────────────────────────────┘
                    ↓
    Results:
    1. Score: 0.87 | "Machine learning is a subset of AI..."
    2. Score: 0.82 | "Supervised learning algorithms..."
    3. Score: 0.79 | "Neural networks are a type of..."

    
Performance Optimization
    <div align="left">
      <img src="readme_images/hardware%20requirements.png" alt="Core Dependencies" width="30%">
    </div>
    
    # Memory-constrained (8GB RAM, CPU)
    batch_size = 16
    
    # Standard laptop (16GB RAM, no GPU)
    batch_size = 32
    
    # Desktop with GPU (6GB VRAM)
    batch_size = 64
    
    # Workstation with GPU (12GB+ VRAM)
    batch_size = 128-256

Rule of Thumb:

    Each chunk ≈ 1-2 MB in memory during embedding
    GPU VRAM: batch_size × embedding_dim × 4 bytes × 2 (model + activations)
    Start small, increase until OOM or no speed improvement

Multiprocessing Configuration
    
    # Single-threaded (Streamlit, debugging)
    n_process = 1
    
    # Laptop (4-8 cores)
    n_process = 2-4
    
    # Desktop (8-16 cores)
    n_process = 4-8
    
    # Workstation (16+ cores)
    n_process = 8-12  # Diminishing returns beyond this

    Guidelines:
        Leave 1-2 cores for OS
        Each process uses ~500MB-1GB RAM
        Windows: Limit to physical cores (not hyperthreads)
        I/O-bound: More processes helps less

    Chunk Size Tuning
        # Small chunks (better precision, slower)
        target_tokens = 128
        overlap_tokens = 25
        
        # Medium chunks (balanced) - RECOMMENDED
        target_tokens = 250
        overlap_tokens = 50
        
        # Large chunks (more context, less precise)
        target_tokens = 512
        overlap_tokens = 100

**Trade-offs:**
    <div align="left">
      <img src="readme_images/Tradeoff.png" alt="Core Dependencies" width="30%">
    </div>

**Recommendations:**

    Q&A Systems: Smaller chunks (128-256 tokens)
    Summarization: Larger chunks (384-512 tokens)
    General Search: Medium chunks (250 tokens)

**Monitoring Performance**

    # Enable detailed logging
    import logging
    logging.basicConfig(level=logging.INFO)
    
    # Track pipeline stats
    stats = pipeline.run_text_to_embedding_pipeline(...)
    
    print(f"Total time: {stats['total_time']:.2f}s")
    print(f"Pages/sec: {stats['total_pages'] / stats['total_time']:.1f}")
    print(f"Chunks/sec: {stats['total_chunks'] / stats['time_breakdown']['stage6_embed_store']:.1f}")

**Bottleneck Identification**
    
    # Analyze time breakdown
    for stage, duration in stats['time_breakdown'].items():
        percent = (duration / stats['total_time']) * 100
        print(f"{stage}: {duration:.2f}s ({percent:.1f}%)")
    
    # Common bottlenecks:
    # - stage6_embed_store: Embedding generation (GPU helps most)
    # - stage3_sentencize: BlingFire is fast, but CPU-intensive
    # - stage4_chunk: Token counting (use BlingFire if available)

**Troubleshooting**
    
    This are things i learned from my enperience developing this pipeline 
    
    Common Issues
    
    Issue 1: "ChromaDB instance already exists" - This made me cry
    
    Cause: Multiple ChromaDB clients trying to access same directory
    
    Solution:
        # Use cached pipeline (app_ui.py)
        pipeline = get_or_create_pipeline(...)  # Returns cached instance
        
        # Or delete existing database
        import shutil
        shutil.rmtree("data/vectorstores/chroma")
    ******************************************************************************************

    Issue 2: "CacheReplayClosureError" in Streamlit
    
    Cause: Cached function contains Streamlit UI elements
    
    Solution:
        # Wrong:
        @st.cache_resource
        def get_pipeline(_logger):  # StreamlitHandler in logger
            pipeline = Pipeline(logger=_logger)
        
        # Correct:
        @st.cache_resource
        def get_pipeline():
            logger = logging.getLogger("Console")  # Console-only
            pipeline = Pipeline(logger=logger)
    *******************************************************************************************

    Issue 3: Out of Memory (OOM)
    
    Cause: Batch size too large for available RAM/VRAM
    Solution:
        # Reduce batch size
        batch_size = 16  # Start small
        
        # Enable memory cleanup
        drop_text = True
        drop_sentences = True
        
        # Use CPU instead of GPU (more RAM)
        device = "cpu"
        
        # Process in smaller batches
        for pdf_batch in chunks(pdf_files, 10):
            pipeline.process(pdf_batch)
    *********************************************************************************************
    
    Issue 4: Slow Performance
    
    Diagnosis:
    
        # Check GPU availability
        import torch
        print("CUDA available:", torch.cuda.is_available())
        
        # Profile pipeline
        import time
        start = time.time()
        pipeline.process(files)
        print(f"Total time: {time.time() - start:.2f}s")

    Solutions:
        Enable GPU (device="cuda")
        Increase batch size
        Enable multiprocessing
        Use faster model (MiniLM instead of bge-large)
        
    ********************************************************************************************

    Issue 5: Poor Search Results
    
    Diagnosis:

        # Check embedding quality
        results = pipeline.query("test query", top_k=10)
        for r in results['documents']:
            print(f"Score: {r['score']:.3f}")  # Should be >0.5 for good matches
        
        # If all scores low (<0.3):
        # - Wrong model for domain
        # - Poor quality chunks
        # - Need more documents
    
    Solutions:
        Try different embedding model
        Adjust chunk size/overlap
        Add more documents
        Filter out low-quality chunks
        
    Issue 6: Empty Chunks Created

    Cause: Text extraction failed or skip_empty=False

    Solutions
        # Enable empty page skipping
        skip_empty_pages = True
        
        # Validate extraction
        validate_page_data(pages_and_text_list, logger)
        
        # Check PDF quality
        # Some PDFs are images, need OCR (not included)

    Debug Mode
    
        # Enable detailed logging
        import logging
        logging.basicConfig(
            level=logging.DEBUG,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Add validation at each stage
        validate_input = True
        
        # Inspect intermediate results
        chunks = pipeline.chunks  # After chunking
        embeddings = pipeline.embedding_stats  # After embedding

    API Reference
        Pipeline Class

            class AdvanceRAGPipeline:
                def __init__(
                    self,
                    target_tokens: int = 250,
                    overlap_tokens: int = 50,
                    approx_chars_per_token: int = 4,
                    embed_model_name: str = "BAAI/bge-large-en-v1.5",
                    embed_device: str = None,
                    embed_batch_size: int = 32,
                    normalize_embeddings: bool = True,
                    use_chroma: bool = True,
                    chroma_path: str = "data/vectorstores/chroma",
                    collection_name: str = "rag_documents",
                    n_process: int = None,
                    batch_size: int = None,
                    skip_empty_pages: bool = True,
                    enable_deduplication: bool = True,
                    logger: logging.Logger = None,
                    skip_front_matter: bool = True,
                    sentences_per_chunks: int = None,
                    chunk_overlap: int = None,
                )
                
                def run_text_to_embedding_pipeline(
                    self,
                    selected_files_path: List[Path],
                    progress_callback: Callable = None,
                    generate_embeddings: bool = True,
                    store_in_chromadb: bool = True,
                    skip_existing_in_chroma: bool = True,
                ) -> Dict[str, Any]

    ChromaDB Interface
        class ChromaVectorStore:
            def add_chunks(
                self,
                chunks: List[Dict[str, Any]],
                embeddings: np.ndarray,
                id_field: str = "stable_chunk_id",
                skip_existing: bool = True,
            ) -> Dict[str, Any]
            
            def query(
                self,
                query_embedding: np.ndarray | List[float],
                top_k: int = 5,
                where: Dict[str, Any] = None,
                where_document: Dict[str, str] = None,
            ) -> Dict[str, Any]
            
            def count(self) -> int
            
            def delete_by_ids(self, ids: List[str]) -> int
            
            def delete_by_metadata(self, where: Dict[str, Any]) -> int

    Embedding Interface
        class IntegratedEmbeddingPipeline:
            def process_chunks(
                self,
                chunks: List[Dict[str, Any]],
                skip_existing: bool = True,
                progress_callback: Callable = None,
            ) -> Dict[str, Any]
            
            def query(
                self,
                query_text: str,
                top_k: int = 5,
                metadata_filter: Dict[str, Any] = None,
            ) -> Dict[str, Any]

**Future Enhancements**

    Planned Features
    
    1. Hybrid Search
        * Combine semantic (embedding) + keyword (BM25)
        * Weighted score combination
        * Better for exact term matching

    2. Reranking
       * Cross-encoder models for result refinement
       * Higher quality but slower
       * Apply to top-K results
         
    3. Multi-Modal Support
       * Extract images from PDFs
       * CLIP embeddings for images
       * Unified text+image search

    4. Query Expansion
       * Synonym expansion
       * Related term generation
       * Better recall
        
    5. Result Explanation
       * Highlight matching terms
       * Show similarity reasoning
       * Relevance feedback

    6. Performance Monitoring
       * Query latency tracking
       * Result quality metrics
       * A/B testing framework
        
    7. OCR Support
       * Handle scanned PDFs
       * Tesseract integration
       * Confidence filtering
        
    8. Document Update Handling
       * Detect changed documents
       * Incremental reprocessing
       * Version tracking
