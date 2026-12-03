import os
import sys
import time
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.document_loader import load_document_file, load_all_documents
from src.text_splitter import split_documents
from src.embeddings import get_embedding_model
from src.vector_store import VectorStoreManager
from src.bm25_retriever import BM25Retriever
from src.reranker import CrossEncoderReranker
from src.terminology_extractor import TerminologyExtractor
from src.query_analyzer import QueryAnalyzer
from src.query_router import QueryRouter
from src.rag_pipeline import LangChainRAGPipeline
from src.document_manager import DocumentManager

def run_all_tests():
    print("=" * 70)
    print("🧪 MULTI-MODE RAG SYSTEM COMPREHENSIVE TEST SUITE")
    print("=" * 70)

    # 1. Component Initialization
    print("\n--- [Step 1] Initializing Components ---")
    embedder = get_embedding_model(model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    test_db_dir = CURRENT_DIR / "data" / "test_chroma_db"
    vector_store = VectorStoreManager(persist_directory=str(test_db_dir), collection_name="test_rag")
    bm25 = BM25Retriever()
    reranker = CrossEncoderReranker()
    extractor = TerminologyExtractor()
    analyzer = QueryAnalyzer(terminology_extractor=extractor)
    router = QueryRouter(vector_store=vector_store, bm25_retriever=bm25, reranker=reranker, query_analyzer=analyzer)
    rag = LangChainRAGPipeline()

    upload_dir = CURRENT_DIR / "data" / "uploads"
    doc_manager = DocumentManager(
        upload_dir=upload_dir,
        vector_store=vector_store,
        bm25_retriever=bm25,
        terminology_extractor=extractor,
        embedding_model=embedder
    )

    # 2. Document Ingestion Test
    print("\n--- [Step 2] Testing Document Ingestion & Indexing ---")
    sample_file = upload_dir / "class10_science_sample.txt"
    docs = load_document_file(sample_file)
    assert len(docs) > 0, "Failed to load sample document!"
    print(f"  ✓ Loaded sample document: {len(docs)} sections")

    chunks = split_documents(docs, chunk_size=800, chunk_overlap=150)
    assert len(chunks) > 0, "Chunking produced 0 chunks!"
    print(f"  ✓ Split into {len(chunks)} chunks with deterministic chunk IDs")

    # Check chunk IDs and metadata
    for c in chunks:
        assert "chunk_id" in c.metadata, "chunk_id missing in metadata!"
        assert "source_name" in c.metadata, "source_name missing in metadata!"
    print("  ✓ Chunk metadata verified")

    vector_store.build_from_chunks(chunks, embedding_model=embedder, reset=True)
    assert vector_store.count() == len(chunks), f"Vector store count mismatch: {vector_store.count()} != {len(chunks)}"
    print(f"  ✓ Ingested {vector_store.count()} chunks into ChromaDB")

    bm25.index_documents(vector_store.get_all_chunks())
    assert bm25.count() == len(chunks), f"BM25 count mismatch: {bm25.count()} != {len(chunks)}"
    print(f"  ✓ Indexed {bm25.count()} chunks into BM25")

    extractor.extract_from_chunks(chunks)
    print(f"  ✓ Extracted concepts: {len(extractor.known_terms)} terms, {len(extractor.known_activities)} activities")

    # 3. FAST Mode Test
    print("\n--- [Step 3] FAST Mode Verification ---")
    fast_query = "Define photosynthesis."
    fast_res = router.retrieve(fast_query, mode="fast", top_k=2)
    assert fast_res["mode_used"] == "fast", "Expected mode 'fast'!"
    assert len(fast_res["chunks"]) > 0, "FAST mode returned 0 chunks!"
    print(f"  Query: '{fast_query}'")
    print(f"  Mode Used: {fast_res['mode_used']}")
    print(f"  Reason: {fast_res['reason']}")
    print(f"  Top Chunk Retrieved: {fast_res['chunks'][0]['text'][:120]}...")
    print("  ✓ FAST mode retrieval PASSED")

    # 4. HEAVY Mode Test
    print("\n--- [Step 4] HEAVY Mode Verification ---")
    heavy_query = "Explain Joseph Priestley's experiment, including the observations and conclusion."
    heavy_res = router.retrieve(heavy_query, mode="heavy", top_k=2)
    assert heavy_res["mode_used"] == "heavy", "Expected mode 'heavy'!"
    assert len(heavy_res["chunks"]) > 0, "HEAVY mode returned 0 chunks!"
    assert "rerank_score" in heavy_res["chunks"][0], "Expected Cross-Encoder rerank_score in Heavy chunk!"
    print(f"  Query: '{heavy_query}'")
    print(f"  Mode Used: {heavy_res['mode_used']}")
    print(f"  Rerank Score of Top Chunk: {heavy_res['chunks'][0]['rerank_score']}")
    print(f"  Top Passage Snippet: {heavy_res['chunks'][0]['text'][:140]}...")
    print("  ✓ HEAVY mode hybrid retrieval & Cross-Encoder reranking PASSED")

    # 5. AUTO Mode Test 1 (Simple Concept -> Fast)
    print("\n--- [Step 5] AUTO Mode Test 1: Simple Question ---")
    auto_q1 = "Define electric current."
    auto_res1 = router.retrieve(auto_q1, mode="auto", top_k=2)
    print(f"  Query: '{auto_q1}'")
    print(f"  Complexity Score: {auto_res1['analysis']['complexity_score']}")
    print(f"  Mode Selected: {auto_res1['mode_used']}")
    print(f"  Reason: {auto_res1['reason']}")
    assert auto_res1["mode_used"] == "fast", f"Expected Fast for '{auto_q1}', got {auto_res1['mode_used']}"
    assert auto_res1["escalated"] is False, "Did not expect escalation for simple question"
    print("  ✓ AUTO Test 1 PASSED (selected Fast)")

    # 6. AUTO Mode Test 2 (Comparison & Multi-concept -> Heavy)
    print("\n--- [Step 6] AUTO Mode Test 2: Comparison & Multiple Concepts ---")
    auto_q2 = "Compare electric motors and electric generators, explaining their working principles."
    auto_res2 = router.retrieve(auto_q2, mode="auto", top_k=2)
    print(f"  Query: '{auto_q2}'")
    print(f"  Complexity Score: {auto_res2['analysis']['complexity_score']}")
    print(f"  Factors: {auto_res2['analysis']['factors']}")
    print(f"  Mode Selected: {auto_res2['mode_used']}")
    print(f"  Reason: {auto_res2['reason']}")
    assert auto_res2["mode_used"] == "heavy", f"Expected Heavy for '{auto_q2}', got {auto_res2['mode_used']}"
    print("  ✓ AUTO Test 2 PASSED (selected Heavy)")

    # 7. AUTO Mode Test 3 (Exact Reference & Escalation)
    print("\n--- [Step 7] AUTO Mode Test 3: Activity 6.2 Reference ---")
    auto_q3 = "What was the exact observation in Activity 6.2?"
    auto_res3 = router.retrieve(auto_q3, mode="auto", top_k=2)
    print(f"  Query: '{auto_q3}'")
    print(f"  Complexity Score: {auto_res3['analysis']['complexity_score']}")
    print(f"  Mode Used: {auto_res3['mode_used']}")
    print(f"  Reason: {auto_res3['reason']}")
    print(f"  Escalated: {auto_res3['escalated']}")
    assert auto_res3["mode_used"] == "heavy", "Expected Heavy mode execution (either direct or via escalation)!"
    print("  ✓ AUTO Test 3 PASSED")

    # 8. Document Deletion & BM25 Synchronization Test
    print("\n--- [Step 8] Document Deletion & Synchronization Test ---")
    initial_chunks = vector_store.count()
    # Delete a file
    vector_store.delete_document("class10_science_sample.txt")
    after_del_chunks = vector_store.count()
    assert after_del_chunks == 0, f"Expected 0 chunks after deleting sample doc, found {after_del_chunks}"
    bm25.index_documents(vector_store.get_all_chunks())
    assert bm25.count() == 0, f"Expected 0 BM25 chunks after sync, found {bm25.count()}"
    print("  ✓ Document deletion cleanly removed ChromaDB chunks and synced BM25")

    # 9. Clean up test DB
    try:
        vector_store.clear()
        import shutil
        if test_db_dir.exists():
            shutil.rmtree(test_db_dir, ignore_errors=True)
    except Exception:
        pass

    print("\n" + "=" * 70)
    print("🎉 ALL RETRIEVAL & AUTO ROUTING TESTS PASSED PERFECTLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_all_tests()

