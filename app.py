import os
import time
import shutil
import sys
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

# Ensure project root is in sys.path so 'src' resolves reliably
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.document_loader import load_all_documents, load_document_file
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

load_dotenv()

# Setup directories
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
STATIC_DIR = BASE_DIR / "static"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# 1. Initialize Embeddings & Vector Store
print("[App] Initializing Multi-Mode RAG components...")
embedder = get_embedding_model(model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
vector_store = VectorStoreManager(persist_directory=str(CHROMA_DIR), collection_name="langchain_rag")
vector_store.load_existing(embedder)

# 2. Initialize BM25, Reranker, & Terminology Extractor
bm25_retriever = BM25Retriever()
reranker = CrossEncoderReranker(model_name=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
terminology_extractor = TerminologyExtractor(model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))

# 3. Document Manager (synchronizes existing ChromaDB chunks with BM25 on startup)
document_manager = DocumentManager(
    upload_dir=UPLOAD_DIR,
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
    terminology_extractor=terminology_extractor,
    embedding_model=embedder
)

# 4. Query Analyzer & Multi-Mode Router
query_analyzer = QueryAnalyzer(terminology_extractor=terminology_extractor)
query_router = QueryRouter(
    vector_store=vector_store,
    bm25_retriever=bm25_retriever,
    reranker=reranker,
    query_analyzer=query_analyzer
)

# 5. RAG Answer Generation Pipeline (ChatGroq)
rag_pipeline = LangChainRAGPipeline(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
)

app = FastAPI(
    title="Multi-Mode RAG System — Fast, Heavy & Auto",
    description="A multi-mode Retrieval-Augmented Generation system with dense semantic search, BM25 sparse retrieval, RRF fusion, Cross-Encoder reranking, and dynamic query routing.",
    version="2.0.0"
)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=10)
    mode: str = Field(default="fast", description="Retrieval mode: 'fast', 'heavy', or 'auto'")

class IndexRequest(BaseModel):
    chunk_size: int = Field(default=1000, ge=200, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)

@app.get("/")
def serve_home():
    """Serves the main minimal academic UI."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Multi-Mode RAG API is operational."}

@app.get("/api/status")
def get_system_status():
    """Returns the operational status, document counts, and configuration."""
    docs = document_manager.list_documents()
    groq_configured = bool(os.getenv("GROQ_API_KEY", "").strip())
    
    return {
        "status": "online",
        "indexed_chunks": vector_store.count(),
        "bm25_indexed_chunks": bm25_retriever.count(),
        "uploaded_files_count": len(docs),
        "files": [d["name"] for d in docs],
        "embedding_model": os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        "reranker_model": os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        "llm_model": rag_pipeline.model_name,
        "groq_configured": groq_configured
    }

@app.get("/api/documents")
def list_uploaded_documents():
    """Lists all uploaded documents with size and file type."""
    return {"documents": document_manager.list_documents()}

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Handles PDF and TXT file uploads."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename missing.")

    filename = Path(file.filename).name
    ext = Path(filename).suffix.lower()
    if ext not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Please upload .pdf or .txt.")

    try:
        saved_path = document_manager.save_upload(filename, file.file)
        return {
            "success": True,
            "filename": filename,
            "message": f"Uploaded '{filename}' successfully. Click 'Index Documents' to build retrieval indices."
        }
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {err}")

@app.post("/api/delete_document")
def delete_document(filename: str = Form(...)):
    """Deletes a document from disk and synchronizes ChromaDB and BM25 indices."""
    if not filename.strip():
        raise HTTPException(status_code=400, detail="Filename cannot be empty.")

    clean_name = Path(filename).name
    success = document_manager.delete_document(clean_name)
    if success:
        return {
            "success": True,
            "message": f"Deleted '{clean_name}' and updated retrieval indices.",
            "remaining_chunks": vector_store.count()
        }
    raise HTTPException(status_code=404, detail=f"File '{clean_name}' not found.")

@app.post("/api/index")
def index_documents(req: IndexRequest = IndexRequest()):
    """Indexes all uploaded documents: chunking, vector embedding, BM25 indexing, and terminology extraction."""
    start_time = time.time()
    try:
        result = document_manager.index_all(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap)
        total_time = round(time.time() - start_time, 2)
        result["time_seconds"] = total_time
        return result
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {err}")

@app.post("/api/clear")
def clear_vector_database():
    """Clears all stored chunks from ChromaDB and resets BM25 and Terminology indices."""
    document_manager.clear_all()
    return {"success": True, "message": "Vector database and BM25 index cleared successfully."}

@app.post("/api/query")
def query_rag(req: QueryRequest):
    """
    Executes a Multi-Mode RAG query (Fast, Heavy, or Auto).
    Validates mode, retrieves relevant chunks, generates grounded answer,
    and returns transparent audit metadata.
    """
    clean_query = req.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    mode = req.mode.strip().lower()
    if mode not in ["fast", "heavy", "auto"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid retrieval mode '{req.mode}'. Supported modes are 'fast', 'heavy', and 'auto'."
        )

    start_time = time.time()

    # 1. Execute Retrieval via Router
    try:
        retrieval_res = query_router.retrieve(
            query=clean_query,
            mode=mode,
            top_k=req.top_k
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {err}")

    chunks = retrieval_res["chunks"]

    # 2. Generate Grounded Answer via Groq LLM
    answer = rag_pipeline.generate_answer(query=clean_query, chunks=chunks)
    elapsed_time = round(time.time() - start_time, 2)

    return {
        "query": clean_query,
        "answer": answer,
        "sources": chunks,
        "requested_mode": retrieval_res["requested_mode"],
        "mode_used": retrieval_res["mode_used"],
        "escalated": retrieval_res["escalated"],
        "reason": retrieval_res["reason"],
        "response_time": elapsed_time,
        "model_used": rag_pipeline.model_name,
        "analysis": retrieval_res.get("analysis")
    }

if __name__ == "__main__":
    import uvicorn
    import socket

    def get_available_port(preferred_port=8000):
        for port in [preferred_port, 8080, 8001, 8002]:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        return preferred_port

    target_port = int(os.getenv("PORT", get_available_port(8000)))
    print(f"\n🚀 Multi-Mode RAG Server starting on: http://127.0.0.1:{target_port}\n")
    uvicorn.run(app, host="127.0.0.1", port=target_port)
