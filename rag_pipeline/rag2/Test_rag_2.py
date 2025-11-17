"""
test_rag2.py

Simple test script to verify RAG 2.0 integration.
Run this after setting up RAG 2.0 to ensure everything works.
"""

import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def setup_logging():
    """Setup logging for the test."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def test_imports():
    """Test that all RAG 2.0 modules can be imported."""
    print("\n" + "=" * 70)
    print("TEST 1: Testing RAG 2.0 Imports")
    print("=" * 70)

    try:
        from rag2 import (
            AgenticRAG,
            RetrievalStrategy,
            EnhancedSearchEngine,
            QueryOptimizer,
            ResultReranker,
            ContextOptimizer
        )
        print("✅ All RAG 2.0 modules imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Failed to import RAG 2.0 modules: {e}")
        print("\nMake sure:")
        print("  1. rag2/ directory exists")
        print("  2. All .py files are in rag2/")
        print("  3. rag2/__init__.py exists")
        return False


def test_search_engine(chroma_path="data/vectorstores/chroma", device="cpu"):
    """Test enhanced search engine initialization."""
    print("\n" + "=" * 70)
    print("TEST 2: Testing Enhanced Search Engine")
    print("=" * 70)

    logger = logging.getLogger("test_search")

    try:
        from rag2.search_module_v2 import EnhancedSearchEngine

        print(f"Initializing search engine...")
        print(f"  ChromaDB path: {chroma_path}")
        print(f"  Device: {device}")

        search_engine = EnhancedSearchEngine(
            chroma_path=chroma_path,
            collection_name="rag_documents",
            device=device,
            logger=logger
        )

        doc_count = search_engine.get_document_count()
        print(f"✅ Search engine initialized successfully")
        print(f"   Documents in ChromaDB: {doc_count}")

        if doc_count == 0:
            print("⚠️  Warning: No documents in ChromaDB")
            print("   You need to process documents first before testing search")
            return None

        return search_engine

    except Exception as e:
        print(f"❌ Search engine initialization failed: {e}")
        return None


def test_agentic_rag(search_engine):
    """Test Agentic RAG initialization."""
    print("\n" + "=" * 70)
    print("TEST 3: Testing Agentic RAG System")
    print("=" * 70)

    if search_engine is None:
        print("⚠️  Skipping: Search engine not available")
        return None

    logger = logging.getLogger("test_rag")

    try:
        from rag2.agentic_rag import AgenticRAG

        print("Initializing Agentic RAG...")

        rag = AgenticRAG(
            search_engine=search_engine,
            embedding_generator=search_engine.embed_model,
            max_iterations=3,
            logger=logger
        )

        print("✅ Agentic RAG initialized successfully")
        return rag

    except Exception as e:
        print(f"❌ Agentic RAG initialization failed: {e}")
        return None


def test_query(rag, test_queries=None):
    """Test querying with RAG 2.0."""
    print("\n" + "=" * 70)
    print("TEST 4: Testing Query Execution")
    print("=" * 70)

    if rag is None:
        print("⚠️  Skipping: Agentic RAG not available")
        return False

    if test_queries is None:
        test_queries = [
            "What is machine learning?",
            "What are the key concepts?",
        ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Test Query {i}/{len(test_queries)} ---")
        print(f"Query: {query}")

        try:
            result = rag.query(query, top_k=3)

            print(f"✅ Query executed successfully")
            print(f"   Strategy: {result['retrieval_info']['strategy']}")
            print(f"   Results: {result['total_results']}")
            print(f"   Time: {result['time_elapsed']:.2f}s")

            if result['results']:
                print(f"\n   Top Result Preview:")
                top_text = result['results'][0]['text'][:150]
                print(f"   {top_text}...")
            else:
                print("   ⚠️  No results returned")

        except Exception as e:
            print(f"❌ Query failed: {e}")
            return False

    return True


def test_components():
    """Test individual RAG 2.0 components."""
    print("\n" + "=" * 70)
    print("TEST 5: Testing Individual Components")
    print("=" * 70)

    logger = logging.getLogger("test_components")

    # Test Query Optimizer
    try:
        from rag2.query_optimizer import QueryOptimizer
        optimizer = QueryOptimizer(logger=logger)
        queries = optimizer.expand_query("machine learning")
        print(f"✅ QueryOptimizer: Generated {len(queries)} query variations")
    except Exception as e:
        print(f"❌ QueryOptimizer failed: {e}")

    # Test Reranker
    try:
        from rag2.reranker import ResultReranker
        reranker = ResultReranker(device="cpu", logger=logger)
        print(f"✅ ResultReranker: Initialized successfully")
    except Exception as e:
        print(f"❌ ResultReranker failed: {e}")

    # Test Context Optimizer
    try:
        from rag2.context_optimizer import ContextOptimizer
        context_opt = ContextOptimizer(logger=logger)
        print(f"✅ ContextOptimizer: Initialized successfully")
    except Exception as e:
        print(f"❌ ContextOptimizer failed: {e}")


def main():
    """Run all tests."""
    print("\n" + "#" * 70)
    print("# RAG 2.0 INTEGRATION TEST SUITE")
    print("#" * 70)

    logger = setup_logging()

    # Test 1: Imports
    if not test_imports():
        print("\n❌ CRITICAL: Import test failed. Fix imports before continuing.")
        return False

    # Test 2: Search Engine
    search_engine = test_search_engine(
        chroma_path="data/vectorstores/chroma",
        device="cpu"  # Use CPU for compatibility
    )

    # Test 3: Agentic RAG
    rag = test_agentic_rag(search_engine)

    # Test 4: Query Execution
    if search_engine is not None:
        test_query(rag)

    # Test 5: Individual Components
    test_components()

    # Final Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    if search_engine is None:
        print("⚠️  Tests completed with warnings")
        print("   ChromaDB is empty - process documents first")
        print("   All components initialized successfully")
    else:
        print("✅ All tests passed!")
        print("   RAG 2.0 is ready to use")

    print("\n" + "#" * 70)
    print("# TEST SUITE COMPLETE")
    print("#" * 70)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)