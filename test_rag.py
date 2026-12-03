import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure project root is in sys.path so 'src' resolves to techX ps5/src
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.document_loader import load_all_documents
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

def run_test():
    load_dotenv()
    print("=" * 65)
    print("🚀 TechX PS5 — Multi-Mode RAG Pipeline Verification")
    print("=" * 65)

    print("\n=== Step 1: Initializing Components ===")
    embedder = get_embedding_model(model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    vector_store = VectorStoreManager(persist_directory=str(CURRENT_DIR / "data" / "chroma_db"), collection_name="langchain_rag")
    vector_store.load_existing(embedder)
    
    bm25 = BM25Retriever()
    reranker = CrossEncoderReranker()
    extractor = TerminologyExtractor()
    doc_manager = DocumentManager(
        upload_dir=CURRENT_DIR / "data" / "uploads",
        vector_store=vector_store,
        bm25_retriever=bm25,
        terminology_extractor=extractor,
        embedding_model=embedder
    )
    analyzer = QueryAnalyzer(terminology_extractor=extractor)
    router = QueryRouter(vector_store=vector_store, bm25_retriever=bm25, reranker=reranker, query_analyzer=analyzer)
    rag = LangChainRAGPipeline()

    print(f"Chunks currently in Vector DB: {vector_store.count()}")
    print(f"Chunks currently in BM25: {bm25.count()}")

    test_questions = [
        ("FAST", "Define electric current.", "fast"),
        ("HEAVY", "Compare electric motors and electric generators, explaining their working principles.", "heavy"),
        ("AUTO", "What was the exact observation in Activity 6.2?", "auto")
    ]

    for label, query, mode in test_questions:
        print("\n" + "-" * 60)
        print(f"Testing Mode: {label} | Query: '{query}'")
        print("-" * 60)

        retrieval_res = router.retrieve(query, mode=mode, top_k=2)
        answer = rag.generate_answer(query, retrieval_res["chunks"])

        print(f"Requested Mode : {retrieval_res['requested_mode']}")
        print(f"Mode Used      : {retrieval_res['mode_used']}")
        print(f"Escalated      : {retrieval_res['escalated']}")
        print(f"Decision Reason: {retrieval_res['reason']}")
        print(f"Passages Found : {len(retrieval_res['chunks'])}")
        
        for i, chunk in enumerate(retrieval_res["chunks"][:2], start=1):
            src = chunk.get("metadata", {}).get("source_name", "Doc")
            page = chunk.get("metadata", {}).get("page", 1)
            print(f"  [Chunk {i}] {src} (p.{page}): {chunk.get('text', '')[:100]}...")

        print("\nAnswer Generation:")
        print(answer[:250] + ("..." if len(answer) > 250 else ""))

    print("\n" + "=" * 65)
    print("✅ Multi-Mode Pipeline Test Complete!")
    print("=" * 65)

if __name__ == "__main__":
    run_test()
