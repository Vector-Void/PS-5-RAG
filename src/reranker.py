import os
from typing import List, Dict, Any, Optional

class CrossEncoderReranker:
    """
    Reranks candidate document passages against a query using a local Cross-Encoder model:
    'cross-encoder/ms-marco-MiniLM-L-6-v2'.
    Unlike bi-encoders (which encode query and document separately), cross-encoders
    perform full cross-attention over (query, document) pairs, yielding superior precision.
    """
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self._model = None

    @property
    def model(self):
        """Lazy load the CrossEncoder model upon first invocation."""
        if self._model is None:
            print(f"[Reranker] Loading CrossEncoder model: {self.model_name}...")
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
            print("[Reranker] CrossEncoder ready.")
        return self._model

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Reranks a list of candidate chunk dicts using Cross-Encoder scores.
        Each candidate chunk should contain at least 'text' and 'metadata'.
        Returns the top_k chunks ordered by rerank_score descending.
        """
        if not candidates:
            return []

        if not query.strip():
            return candidates[:top_k]

        try:
            # Prepare (query, passage) pairs
            pairs = [[query, chunk.get("text", "")] for chunk in candidates]
            scores = self.model.predict(pairs)

            reranked = []
            for i, chunk in enumerate(candidates):
                item = dict(chunk)
                item["rerank_score"] = round(float(scores[i]), 4)
                reranked.append(item)

            # Sort descending by cross-encoder score
            reranked.sort(key=lambda x: x["rerank_score"], reverse=True)

            for new_rank, item in enumerate(reranked, start=1):
                item["final_rank"] = new_rank

            print(f"[Reranker] Reranked {len(candidates)} candidates down to top {min(top_k, len(reranked))}.")
            return reranked[:top_k]

        except Exception as err:
            print(f"[Reranker] Warning: Reranking failed ({err}). Falling back to candidate order.")
            return candidates[:top_k]

