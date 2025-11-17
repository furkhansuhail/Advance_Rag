import torch
print("torch:", torch.__version__)
print("cuda in build:", torch.version.cuda)   # should NOT be None
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))


# In Python console
try:
    from rag2 import AgenticRAG
    print("✅ IT WORKS!")
except ImportError as e:
    print(f"❌ Not yet: {e}")


# Basic Usage

# from agentic_rag import AgenticRAG
# from search_module_v2 import EnhancedSearchEngine
#
# # Initialize
# search_engine = EnhancedSearchEngine(
#     chroma_path="data/vectorstores/chroma",
#     device="cuda"  # or "cpu"
# )
#
# rag = AgenticRAG(
#     search_engine=search_engine,
#     embedding_generator=search_engine.embed_model
# )
#
# # Query with auto strategy selection
# result = rag.query(
#     query="What are the differences between BERT and GPT?",
#     top_k=5
# )
#
# # Access results
# print(f"Strategy: {result['retrieval_info']['strategy']}")
# print(f"Results: {result['total_results']}")
# print(f"Time: {result['time_elapsed']:.2f}s")
#
# for r in result['results']:
#     print(f"{r['citation']}: {r['text'][:200]}...")