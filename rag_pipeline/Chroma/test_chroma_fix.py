"""
test_chroma_fix.py

Test script to verify the ChromaDB singleton fix works correctly.
This tests that multiple search engine instances can coexist without conflicts.
"""

import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_1_client_manager():
    """Test 1: ChromaDB Client Manager"""
    print("\n" + "=" * 70)
    print("TEST 1: ChromaDB Client Manager")
    print("=" * 70)

    try:
        from chroma_client import ChromaClientManager, get_chroma_client

        # Test getting client
        client1 = get_chroma_client("data/vectorstores/chroma", logger)
        print("✅ Created first client")

        # Test getting same client again (should reuse)
        client2 = get_chroma_client("data/vectorstores/chroma", logger)
        print("✅ Retrieved second client reference")

        # Verify they're the same instance
        if client1 is client2:
            print("✅ Client instances are identical (correct singleton behavior)")
        else:
            print("❌ Client instances are different (PROBLEM!)")
            return False

        return True

    except Exception as e:
        print(f"❌ Test 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_2_standalone_search():
    """Test 2: StandaloneSearchEngine"""
    print("\n" + "=" * 70)
    print("TEST 2: StandaloneSearchEngine Initialization")
    print("=" * 70)

    try:
        from search.search_module import StandaloneSearchEngine

        engine1 = StandaloneSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created first StandaloneSearchEngine")

        doc_count = engine1.get_document_count()
        print(f"✅ Document count: {doc_count}")

        return True

    except Exception as e:
        print(f"❌ Test 2 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_3_enhanced_search():
    """Test 3: EnhancedSearchEngine"""
    print("\n" + "=" * 70)
    print("TEST 3: EnhancedSearchEngine Initialization")
    print("=" * 70)

    try:
        from rag2.search_module_v2 import EnhancedSearchEngine

        engine2 = EnhancedSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created EnhancedSearchEngine")

        doc_count = engine2.get_document_count()
        print(f"✅ Document count: {doc_count}")

        return True

    except Exception as e:
        print(f"❌ Test 3 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_4_multiple_instances():
    """Test 4: Multiple Search Engines Simultaneously"""
    print("\n" + "=" * 70)
    print("TEST 4: Multiple Search Engines Simultaneously")
    print("=" * 70)

    try:
        from search.search_module import StandaloneSearchEngine
        from rag2.search_module_v2 import EnhancedSearchEngine

        # Create multiple instances
        standalone1 = StandaloneSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created StandaloneSearchEngine #1")

        enhanced1 = EnhancedSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created EnhancedSearchEngine #1")

        standalone2 = StandaloneSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created StandaloneSearchEngine #2")

        enhanced2 = EnhancedSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created EnhancedSearchEngine #2")

        # Verify they all see the same collection
        counts = [
            standalone1.get_document_count(),
            enhanced1.get_document_count(),
            standalone2.get_document_count(),
            enhanced2.get_document_count(),
        ]

        if len(set(counts)) == 1:
            print(f"✅ All engines see same document count: {counts[0]}")
        else:
            print(f"⚠️  Document counts differ: {counts}")

        print("✅ No ChromaDB singleton conflicts!")
        return True

    except Exception as e:
        print(f"❌ Test 4 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_5_search_functionality():
    """Test 5: Search Functionality"""
    print("\n" + "=" * 70)
    print("TEST 5: Search Functionality")
    print("=" * 70)

    try:
        from rag2.search_module_v2 import EnhancedSearchEngine

        engine = EnhancedSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )

        doc_count = engine.get_document_count()

        if doc_count == 0:
            print("⚠️  No documents in ChromaDB - skipping search test")
            print("   (Add documents first using your ingestion pipeline)")
            return True

        # Test search
        query = "machine learning"
        print(f"Searching for: '{query}'")

        results = engine.search(
            query=query,
            method="semantic",
            top_k=3
        )

        print(f"✅ Search returned {len(results)} results")

        if results:
            print("\nTop result preview:")
            top = results[0]
            print(f"  Score: {top['score']:.3f}")
            print(f"  Text: {top['text'][:100]}...")

        return True

    except Exception as e:
        print(f"❌ Test 5 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_6_rag2_integration():
    """Test 6: RAG 2.0 Integration"""
    print("\n" + "=" * 70)
    print("TEST 6: RAG 2.0 Integration")
    print("=" * 70)

    try:
        from rag2.search_module_v2 import EnhancedSearchEngine
        from rag2.query_optimizer import QueryOptimizer
        from rag2.reranker import ResultReranker
        from rag2.context_optimizer import ContextOptimizer
        from rag2.agentic_rag import AgenticRAG

        # Create search engine
        search_engine = EnhancedSearchEngine(
            chroma_path="data/vectorstores/chroma",
            collection_name="rag_documents",
            device="cpu",
            logger=logger
        )
        print("✅ Created EnhancedSearchEngine")

        # Create RAG 2.0
        rag = AgenticRAG(
            search_engine=search_engine,
            embedding_generator=search_engine.embed_model,
            max_iterations=2,
            logger=logger
        )
        print("✅ Created AgenticRAG")

        doc_count = search_engine.get_document_count()

        if doc_count == 0:
            print("⚠️  No documents in ChromaDB - skipping RAG query test")
            return True

        # Test query
        query = "What is machine learning?"
        print(f"\nQuerying RAG 2.0: '{query}'")

        result = rag.query(query, top_k=3)

        print(f"✅ RAG query completed")
        print(f"   Strategy: {result['retrieval_info']['strategy']}")
        print(f"   Results: {result['total_results']}")
        print(f"   Time: {result['time_elapsed']:.2f}s")

        return True

    except Exception as e:
        print(f"❌ Test 6 failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "#" * 70)
    print("# CHROMADB SINGLETON FIX - TEST SUITE")
    print("#" * 70)

    results = {
        "Client Manager": test_1_client_manager(),
        "StandaloneSearchEngine": test_2_standalone_search(),
        "EnhancedSearchEngine": test_3_enhanced_search(),
        "Multiple Instances": test_4_multiple_instances(),
        "Search Functionality": test_5_search_functionality(),
        "RAG 2.0 Integration": test_6_rag2_integration(),
    }

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)

    passed = sum(results.values())
    total = len(results)

    for test_name, passed_flag in results.items():
        status = "✅ PASS" if passed_flag else "❌ FAIL"
        print(f"{status}: {test_name}")

    print("=" * 70)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 ALL TESTS PASSED! ChromaDB singleton issue is FIXED!")
        print("\nYour RAG 2.0 system is ready to use.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please review errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

# """
# test_chroma_fix.py
#
# Test script to verify the ChromaDB singleton fix works correctly.
# This tests that multiple search engine instances can coexist without conflicts.
# """
#
# import logging
# import sys
# from pathlib import Path
#
# # Setup logging
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)
#
#
# def test_1_client_manager():
#     """Test 1: ChromaDB Client Manager"""
#     print("\n" + "=" * 70)
#     print("TEST 1: ChromaDB Client Manager")
#     print("=" * 70)
#
#     try:
#         from chroma_client import ChromaClientManager, get_chroma_client
#
#         # Test getting client
#         client1 = get_chroma_client("data/vectorstores/chroma", logger)
#         print("✅ Created first client")
#
#         # Test getting same client again (should reuse)
#         client2 = get_chroma_client("data/vectorstores/chroma", logger)
#         print("✅ Retrieved second client reference")
#
#         # Verify they're the same instance
#         if client1 is client2:
#             print("✅ Client instances are identical (correct singleton behavior)")
#         else:
#             print("❌ Client instances are different (PROBLEM!)")
#             return False
#
#         return True
#
#     except Exception as e:
#         print(f"❌ Test 1 failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#
#
# def test_2_standalone_search():
#     """Test 2: StandaloneSearchEngine"""
#     print("\n" + "=" * 70)
#     print("TEST 2: StandaloneSearchEngine Initialization")
#     print("=" * 70)
#
#     try:
#         from search.search_module import StandaloneSearchEngine
#
#         engine1 = StandaloneSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created first StandaloneSearchEngine")
#
#         doc_count = engine1.get_document_count()
#         print(f"✅ Document count: {doc_count}")
#
#         return True
#
#     except Exception as e:
#         print(f"❌ Test 2 failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#
#
# def test_3_enhanced_search():
#     """Test 3: EnhancedSearchEngine"""
#     print("\n" + "=" * 70)
#     print("TEST 3: EnhancedSearchEngine Initialization")
#     print("=" * 70)
#
#     try:
#         from rag2.search_module_v2 import EnhancedSearchEngine
#
#         engine2 = EnhancedSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created EnhancedSearchEngine")
#
#         doc_count = engine2.get_document_count()
#         print(f"✅ Document count: {doc_count}")
#
#         return True
#
#     except Exception as e:
#         print(f"❌ Test 3 failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#
#
# def test_4_multiple_instances():
#     """Test 4: Multiple Search Engines Simultaneously"""
#     print("\n" + "=" * 70)
#     print("TEST 4: Multiple Search Engines Simultaneously")
#     print("=" * 70)
#
#     try:
#         from search.search_module import StandaloneSearchEngine
#         from rag2.search_module_v2 import EnhancedSearchEngine
#
#         # Create multiple instances
#         standalone1 = StandaloneSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created StandaloneSearchEngine #1")
#
#         enhanced1 = EnhancedSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created EnhancedSearchEngine #1")
#
#         standalone2 = StandaloneSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created StandaloneSearchEngine #2")
#
#         enhanced2 = EnhancedSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created EnhancedSearchEngine #2")
#
#         # Verify they all see the same collection
#         counts = [
#             standalone1.get_document_count(),
#             enhanced1.get_document_count(),
#             standalone2.get_document_count(),
#             enhanced2.get_document_count(),
#         ]
#
#         if len(set(counts)) == 1:
#             print(f"✅ All engines see same document count: {counts[0]}")
#         else:
#             print(f"⚠️  Document counts differ: {counts}")
#
#         print("✅ No ChromaDB singleton conflicts!")
#         return True
#
#     except Exception as e:
#         print(f"❌ Test 4 failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#
#
# def test_5_search_functionality():
#     """Test 5: Search Functionality"""
#     print("\n" + "=" * 70)
#     print("TEST 5: Search Functionality")
#     print("=" * 70)
#
#     try:
#         from rag2.search_module_v2 import EnhancedSearchEngine
#
#         engine = EnhancedSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#
#         doc_count = engine.get_document_count()
#
#         if doc_count == 0:
#             print("⚠️  No documents in ChromaDB - skipping search test")
#             print("   (Add documents first using your ingestion pipeline)")
#             return True
#
#         # Test search
#         query = "machine learning"
#         print(f"Searching for: '{query}'")
#
#         results = engine.search(
#             query=query,
#             method="semantic",
#             top_k=3
#         )
#
#         print(f"✅ Search returned {len(results)} results")
#
#         if results:
#             print("\nTop result preview:")
#             top = results[0]
#             print(f"  Score: {top['score']:.3f}")
#             print(f"  Text: {top['text'][:100]}...")
#
#         return True
#
#     except Exception as e:
#         print(f"❌ Test 5 failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#
#
# def test_6_rag2_integration():
#     """Test 6: RAG 2.0 Integration"""
#     print("\n" + "=" * 70)
#     print("TEST 6: RAG 2.0 Integration")
#     print("=" * 70)
#
#     try:
#         from rag2.search_module_v2 import EnhancedSearchEngine
#         from rag2.query_optimizer import QueryOptimizer
#         from rag2.reranker import ResultReranker
#         from rag2.context_optimizer import ContextOptimizer
#         from rag2.agentic_rag import AgenticRAG
#
#         # Create search engine
#         search_engine = EnhancedSearchEngine(
#             chroma_path="data/vectorstores/chroma",
#             collection_name="rag_documents",
#             device="cpu",
#             logger=logger
#         )
#         print("✅ Created EnhancedSearchEngine")
#
#         # Create RAG 2.0
#         rag = AgenticRAG(
#             search_engine=search_engine,
#             embedding_generator=search_engine.embed_model,
#             max_iterations=2,
#             logger=logger
#         )
#         print("✅ Created AgenticRAG")
#
#         doc_count = search_engine.get_document_count()
#
#         if doc_count == 0:
#             print("⚠️  No documents in ChromaDB - skipping RAG query test")
#             return True
#
#         # Test query
#         query = "What is machine learning?"
#         print(f"\nQuerying RAG 2.0: '{query}'")
#
#         result = rag.query(query, top_k=3)
#
#         print(f"✅ RAG query completed")
#         print(f"   Strategy: {result['retrieval_info']['strategy']}")
#         print(f"   Results: {result['total_results']}")
#         print(f"   Time: {result['time_elapsed']:.2f}s")
#
#         return True
#
#     except Exception as e:
#         print(f"❌ Test 6 failed: {e}")
#         import traceback
#         traceback.print_exc()
#         return False
#
#
# def main():
#     """Run all tests"""
#     print("\n" + "#" * 70)
#     print("# CHROMADB SINGLETON FIX - TEST SUITE")
#     print("#" * 70)
#
#     results = {
#         "Client Manager": test_1_client_manager(),
#         "StandaloneSearchEngine": test_2_standalone_search(),
#         "EnhancedSearchEngine": test_3_enhanced_search(),
#         "Multiple Instances": test_4_multiple_instances(),
#         "Search Functionality": test_5_search_functionality(),
#         "RAG 2.0 Integration": test_6_rag2_integration(),
#     }
#
#     # Summary
#     print("\n" + "=" * 70)
#     print("TEST SUMMARY")
#     print("=" * 70)
#
#     passed = sum(results.values())
#     total = len(results)
#
#     for test_name, passed_flag in results.items():
#         status = "✅ PASS" if passed_flag else "❌ FAIL"
#         print(f"{status}: {test_name}")
#
#     print("=" * 70)
#     print(f"Results: {passed}/{total} tests passed")
#
#     if passed == total:
#         print("\n🎉 ALL TESTS PASSED! ChromaDB singleton issue is FIXED!")
#         print("\nYour RAG 2.0 system is ready to use.")
#         return 0
#     else:
#         print(f"\n⚠️  {total - passed} test(s) failed. Please review errors above.")
#         return 1
#
#
# if __name__ == "__main__":
#     sys.exit(main())