import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document

from src.document_loader import load_document_file, load_all_documents
from src.text_splitter import split_documents
from src.vector_store import VectorStoreManager
from src.bm25_retriever import BM25Retriever
from src.terminology_extractor import TerminologyExtractor

class DocumentManager:
    """
    Coordinates document storage, chunking, dense vector indexing (ChromaDB),
    sparse keyword indexing (BM25), and terminology extraction.
    Ensures state synchronization across backend restarts and document modifications.
    """
    def __init__(
        self,
        upload_dir: Path,
        vector_store: VectorStoreManager,
        bm25_retriever: BM25Retriever,
        terminology_extractor: TerminologyExtractor,
        embedding_model
    ):
        self.upload_dir = upload_dir
        self.vector_store = vector_store
        self.bm25 = bm25_retriever
        self.extractor = terminology_extractor
        self.embedding_model = embedding_model

        os.makedirs(self.upload_dir, exist_ok=True)
        self.sync_on_startup()

    def sync_on_startup(self):
        """
        Synchronizes BM25 and Terminology indices with existing ChromaDB chunks upon backend startup.
        """
        existing_chunks = self.vector_store.get_all_chunks()
        if existing_chunks:
            print(f"[DocumentManager] Synchronizing BM25 with {len(existing_chunks)} existing chunks in ChromaDB...")
            self.bm25.index_documents(existing_chunks)
            if not self.extractor.known_terms:
                print(f"[DocumentManager] Extracting initial terminology from {min(len(existing_chunks), 25)} chunks...")
                self.extractor.extract_from_chunks(existing_chunks[:25])
            print(f"[DocumentManager] Startup synchronization complete.")
        else:
            print("[DocumentManager] Vector store is currently empty.")

    def list_documents(self) -> List[Dict[str, Any]]:
        """Lists all files in the uploads folder with file sizes and types."""
        docs_list = []
        if self.upload_dir.exists():
            for f in sorted(self.upload_dir.glob("*")):
                if f.is_file():
                    docs_list.append({
                        "name": f.name,
                        "size_kb": round(f.stat().st_size / 1024, 1),
                        "type": f.suffix.lower().replace(".", "")
                    })
        return docs_list

    def save_upload(self, filename: str, file_obj) -> Path:
        """Saves an uploaded file to disk."""
        target_path = self.upload_dir / Path(filename).name
        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(file_obj, buffer)
        return target_path

    def delete_document(self, filename: str) -> bool:
        """
        Deletes a document from disk, removes its chunks from ChromaDB,
        and synchronizes the BM25 index.
        """
        target_path = self.upload_dir / Path(filename).name
        deleted = False

        if target_path.exists() and target_path.is_file():
            os.remove(target_path)
            deleted = True
            print(f"[DocumentManager] Removed file from disk: {filename}")

        # Remove from ChromaDB
        self.vector_store.delete_document(filename)

        # Re-sync BM25 with remaining chunks
        remaining_chunks = self.vector_store.get_all_chunks()
        self.bm25.index_documents(remaining_chunks)

        return deleted

    def index_all(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> Dict[str, Any]:
        """
        Loads all documents in upload_dir, chunks them, and builds ChromaDB and BM25 indices.
        """
        docs = load_all_documents(str(self.upload_dir))
        if not docs:
            return {
                "success": False,
                "message": "No documents found in uploads folder to index.",
                "chunks_indexed": 0
            }

        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        # Ingest into ChromaDB (resets collection to cleanly rebuild entire index)
        self.vector_store.build_from_chunks(chunks, embedding_model=self.embedding_model, reset=True)

        # Retrieve stored chunks to ensure BM25 index matches ChromaDB exact records
        stored_chunks = self.vector_store.get_all_chunks()
        self.bm25.index_documents(stored_chunks)

        # Extract terminology
        term_summary = self.extractor.extract_from_chunks(chunks)

        return {
            "success": True,
            "message": f"Successfully indexed {len(stored_chunks)} chunks from {len(docs)} document pages.",
            "documents_loaded": len(docs),
            "chunks_indexed": len(stored_chunks),
            "terminology_extracted": term_summary
        }

    def clear_all(self):
        """Clears all vector records and BM25 indexes."""
        self.vector_store.clear()
        self.bm25.clear()
        print("[DocumentManager] Cleared all document and vector indices.")

