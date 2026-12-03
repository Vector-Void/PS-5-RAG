import os
import warnings
from typing import List, Dict, Any, Optional

warnings.filterwarnings("ignore")

import chromadb
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

class VectorStoreManager:
    """
    Manages dense vector storage and retrieval using ChromaDB and LangChain.
    Supports incremental document addition, document-level deletion,
    full corpus retrieval for BM25 synchronization, and persistent storage.
    """
    def __init__(self, persist_directory="data/chroma_db", collection_name="langchain_rag"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.vector_db: Optional[Chroma] = None
        self.embedding_model = None

    def _sanitize_metadata(self, metadata: dict) -> dict:
        """Ensure ChromaDB metadata values are scalar primitives."""
        cleaned = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                cleaned[k] = v
            else:
                cleaned[k] = str(v)
        return cleaned

    def build_from_chunks(self, chunks: List[Document], embedding_model, reset: bool = False):
        """
        Ingests document chunks into ChromaDB.
        If reset is True, clears the existing collection first.
        """
        if not chunks:
            print("[VectorStore] No chunks provided.")
            return self.vector_db

        self.embedding_model = embedding_model

        if reset:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass

        valid_chunks: List[Document] = []
        chunk_ids: List[str] = []

        for i, chunk in enumerate(chunks):
            if not chunk.page_content or not chunk.page_content.strip():
                continue
            chunk.metadata = self._sanitize_metadata(chunk.metadata)
            cid = str(chunk.metadata.get("chunk_id", f"chunk_{i}"))
            chunk.metadata["chunk_id"] = cid
            valid_chunks.append(chunk)
            chunk_ids.append(cid)

        print(f"[VectorStore] Ingesting {len(valid_chunks)} chunks into ChromaDB collection '{self.collection_name}'...")

        self.vector_db = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embedding_model
        )

        # Batch addition with explicit IDs
        batch_size = 100
        for i in range(0, len(valid_chunks), batch_size):
            batch_docs = valid_chunks[i:i + batch_size]
            batch_ids = chunk_ids[i:i + batch_size]
            self.vector_db.add_documents(documents=batch_docs, ids=batch_ids)

        print(f"[VectorStore] Successfully stored {self.count()} total chunks in ChromaDB.")
        return self.vector_db

    def add_chunks(self, chunks: List[Document], embedding_model):
        """Incrementally adds chunks without deleting the existing collection."""
        return self.build_from_chunks(chunks, embedding_model=embedding_model, reset=False)

    def load_existing(self, embedding_model):
        """Loads the existing Chroma collection from disk."""
        self.embedding_model = embedding_model
        try:
            self.vector_db = Chroma(
                client=self.client,
                collection_name=self.collection_name,
                embedding_function=self.embedding_model
            )
            print(f"[VectorStore] Loaded existing collection '{self.collection_name}' with {self.count()} chunks.")
            return self.vector_db
        except Exception as err:
            print(f"[VectorStore] Could not load existing Chroma database: {err}")
            self.vector_db = None
            return None

    def search_similar(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Performs semantic similarity search in ChromaDB.
        Returns candidate chunks sorted by relevance score.
        """
        if not self.vector_db or self.count() == 0:
            return []

        search_k = min(top_k, self.count())
        try:
            results = self.vector_db.similarity_search_with_relevance_scores(query, k=search_k)
        except Exception:
            results = [(doc, 1.0) for doc in self.vector_db.similarity_search(query, k=search_k)]

        retrieved = []
        for i, (doc, score) in enumerate(results):
            score_val = round(float(score), 4) if score is not None else 1.0
            retrieved.append({
                "chunk_id": doc.metadata.get("chunk_id", f"retrieved_{i}"),
                "text": doc.page_content,
                "metadata": doc.metadata,
                "similarity": score_val,
                "rank": i + 1
            })
        return retrieved

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """
        Retrieves all documents stored in the ChromaDB collection.
        Useful for building/synchronizing the BM25 sparse index.
        """
        if self.count() == 0:
            return []

        try:
            col = self.client.get_collection(self.collection_name)
            data = col.get(include=["documents", "metadatas"])
            chunks = []
            documents = data.get("documents", [])
            metadatas = data.get("metadatas", [])
            ids = data.get("ids", [])

            for cid, doc, meta in zip(ids, documents, metadatas):
                chunks.append({
                    "chunk_id": cid,
                    "text": doc,
                    "metadata": meta or {}
                })
            return chunks
        except Exception as err:
            print(f"[VectorStore] Error retrieving all chunks: {err}")
            return []

    def delete_document(self, filename: str) -> int:
        """
        Deletes all chunks associated with a specific file from ChromaDB.
        Returns the number of remaining chunks.
        """
        try:
            col = self.client.get_collection(self.collection_name)
            col.delete(where={"source_name": filename})
            print(f"[VectorStore] Deleted chunks for '{filename}' from ChromaDB.")
        except Exception as err:
            print(f"[VectorStore] Failed deleting chunks for '{filename}': {err}")

        return self.count()

    def count(self) -> int:
        """Returns the total number of chunks currently stored in ChromaDB."""
        if self.vector_db:
            try:
                return self.vector_db._collection.count()
            except Exception:
                pass
        try:
            col = self.client.get_collection(self.collection_name)
            return col.count()
        except Exception:
            return 0

    def clear(self):
        """Completely clears the collection in ChromaDB."""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.vector_db = None
        print("[VectorStore] Database cleared.")
