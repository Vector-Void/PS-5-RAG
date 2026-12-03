import re
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi

class BM25Retriever:
    """
    Sparse keyword-based retriever using rank-bm25 (BM25Okapi).
    Maintains an in-memory index synchronized with document chunks in ChromaDB.
    Specialized for matching exact terminology, activity references (e.g., 'Activity 6.2'),
    formulae, chapter references, and named entities.
    """
    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """
        Tokenize text for BM25.
        Normalizes to lowercase while preserving alphanumeric terms and dot-separated
        identifiers such as '6.2' in 'Activity 6.2' or 'CO2'.
        """
        if not text:
            return []
        cleaned = text.lower()
        # Match words, numbers, and dotted numbers like 6.2, 10.1
        tokens = re.findall(r"\b[a-z0-9]+(?:\.[a-z0-9]+)*\b", cleaned)
        return tokens

    def index_documents(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Builds the BM25 index from a list of chunk dictionaries.
        Each dictionary should contain 'text', 'metadata', and optionally 'chunk_id'.
        """
        self.chunks = []
        self.tokenized_corpus = []

        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "")
            if not text.strip():
                continue
            tokens = self.tokenize(text)
            self.tokenized_corpus.append(tokens)
            
            chunk_copy = dict(chunk)
            if "chunk_id" not in chunk_copy:
                chunk_copy["chunk_id"] = chunk.get("metadata", {}).get("chunk_id", f"chunk_{i}")
            self.chunks.append(chunk_copy)

        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
            print(f"[BM25] Indexed {len(self.chunks)} chunks successfully.")
        else:
            self.bm25 = None
            print("[BM25] No valid chunks provided for indexing.")

        return len(self.chunks)

    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Searches the BM25 index for the top-k most relevant chunks.
        Returns a list of dicts with text, metadata, bm25_score, and rank.
        """
        if not self.bm25 or not self.chunks:
            return []

        tokenized_query = self.tokenize(query)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)
        
        # Rank candidate indices by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)
        
        results = []
        for rank, idx in enumerate(ranked_indices[:top_k], start=1):
            score = float(scores[idx])
            chunk = self.chunks[idx]
            results.append({
                "chunk_id": chunk.get("chunk_id", f"chunk_{idx}"),
                "text": chunk.get("text", ""),
                "metadata": chunk.get("metadata", {}),
                "bm25_score": round(score, 4),
                "rank": rank
            })

        return results

    def count(self) -> int:
        """Returns the number of indexed chunks."""
        return len(self.chunks)

    def clear(self):
        """Clears the BM25 index and stored chunks."""
        self.bm25 = None
        self.chunks = []
        self.tokenized_corpus = []
        print("[BM25] Index cleared.")

