from typing import Dict, Any, List, Optional
from src.vector_store import VectorStoreManager
from src.bm25_retriever import BM25Retriever
from src.reranker import CrossEncoderReranker
from src.query_analyzer import QueryAnalyzer

class QueryRouter:
    """
    Coordinates Multi-Mode RAG retrieval:
      1. FAST: Pure dense semantic search via ChromaDB.
      2. HEAVY: Hybrid (Dense + BM25) retrieval, Reciprocal Rank Fusion (RRF),
               and Sentence Transformers Cross-Encoder reranking.
      3. AUTO: Algorithmic complexity scoring routing to Fast or Heavy,
               with quality evaluation and transparent single-step escalation.
    """
    def __init__(
        self,
        vector_store: VectorStoreManager,
        bm25_retriever: BM25Retriever,
        reranker: CrossEncoderReranker,
        query_analyzer: Optional[QueryAnalyzer] = None,
        rrf_k: int = 60,
        candidate_pool_size: int = 10
    ):
        self.vector_store = vector_store
        self.bm25 = bm25_retriever
        self.reranker = reranker
        self.analyzer = query_analyzer or QueryAnalyzer()
        self.rrf_k = rrf_k
        self.candidate_pool_size = candidate_pool_size

    def retrieve_fast(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Fast Mode: Directly queries ChromaDB using dense semantic embeddings."""
        return self.vector_store.search_similar(query, top_k=top_k)

    def retrieve_heavy(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Heavy Mode:
          Step 1: Dense semantic retrieval from ChromaDB.
          Step 2: Sparse keyword retrieval from rank-bm25.
          Step 3: Reciprocal Rank Fusion (RRF) to merge candidate lists without score scaling conflicts.
          Step 4: Cross-Encoder reranking using cross-encoder/ms-marco-MiniLM-L-6-v2.
        """
        pool_size = max(self.candidate_pool_size, top_k * 2)

        # 1. Dense retrieval
        dense_results = self.vector_store.search_similar(query, top_k=pool_size)

        # 2. Sparse BM25 retrieval
        sparse_results = self.bm25.search(query, top_k=pool_size)

        # 3. Reciprocal Rank Fusion (RRF)
        fused_candidates = self._reciprocal_rank_fusion(dense_results, sparse_results, k=self.rrf_k)

        # 4. Cross-Encoder reranking
        final_chunks = self.reranker.rerank(query, fused_candidates, top_k=top_k)

        return final_chunks

    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion formula:
            RRF(d) = SUM(1 / (k + rank(d)))
        """
        scores: Dict[str, float] = {}
        chunks_map: Dict[str, Dict[str, Any]] = {}
        dense_ranks: Dict[str, int] = {}
        sparse_ranks: Dict[str, int] = {}

        # Process dense results
        for item in dense_results:
            cid = item.get("chunk_id") or item.get("text")[:60]
            rank = item.get("rank", 1)
            dense_ranks[cid] = rank
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))
            chunks_map[cid] = item

        # Process sparse BM25 results
        for item in sparse_results:
            cid = item.get("chunk_id") or item.get("text")[:60]
            rank = item.get("rank", 1)
            sparse_ranks[cid] = rank
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (k + rank))
            if cid not in chunks_map:
                chunks_map[cid] = item

        # Rank candidates by combined RRF score descending
        sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)

        fused_list = []
        for rank, cid in enumerate(sorted_ids, start=1):
            chunk_data = dict(chunks_map[cid])
            chunk_data["rrf_score"] = round(scores[cid], 6)
            chunk_data["rrf_rank"] = rank
            chunk_data["dense_rank"] = dense_ranks.get(cid, None)
            chunk_data["sparse_rank"] = sparse_ranks.get(cid, None)
            fused_list.append(chunk_data)

        return fused_list

    def retrieve(self, query: str, mode: str = "fast", top_k: int = 3) -> Dict[str, Any]:
        """
        Executes retrieval according to requested mode ('fast', 'heavy', 'auto').
        Returns retrieved chunks, execution metadata, and Auto transparency details.
        """
        mode = (mode or "fast").strip().lower()
        if mode not in ["fast", "heavy", "auto"]:
            mode = "fast"

        if mode == "fast":
            chunks = self.retrieve_fast(query, top_k=top_k)
            return {
                "chunks": chunks,
                "requested_mode": "fast",
                "mode_used": "fast",
                "escalated": False,
                "reason": "Fast mode — Direct semantic vector search.",
                "analysis": None
            }

        elif mode == "heavy":
            chunks = self.retrieve_heavy(query, top_k=top_k)
            return {
                "chunks": chunks,
                "requested_mode": "heavy",
                "mode_used": "heavy",
                "escalated": False,
                "reason": "Heavy mode — Hybrid Dense + BM25 retrieval, RRF fusion, and Cross-Encoder reranking.",
                "analysis": None
            }

        else:  # AUTO MODE
            analysis = self.analyzer.analyze(query)
            selected = analysis["selected_mode"]

            if selected == "heavy":
                chunks = self.retrieve_heavy(query, top_k=top_k)
                return {
                    "chunks": chunks,
                    "requested_mode": "auto",
                    "mode_used": "heavy",
                    "escalated": False,
                    "reason": analysis["reason"],
                    "analysis": analysis
                }
            else:
                # Initial Fast retrieval
                chunks = self.retrieve_fast(query, top_k=top_k)

                # Quality evaluation for escalation
                is_sufficient, eval_reason = self.analyzer.evaluate_retrieval_quality(
                    query=query,
                    retrieved_chunks=chunks,
                    exact_references=analysis["exact_references"]
                )

                if not is_sufficient:
                    # ESCALATION TO HEAVY (occurs once)
                    print(f"[Router] Auto escalation triggered: {eval_reason}")
                    heavy_chunks = self.retrieve_heavy(query, top_k=top_k)
                    return {
                        "chunks": heavy_chunks,
                        "requested_mode": "auto",
                        "mode_used": "heavy",
                        "escalated": True,
                        "reason": f"Escalated to Heavy — {eval_reason}",
                        "analysis": analysis
                    }
                else:
                    return {
                        "chunks": chunks,
                        "requested_mode": "auto",
                        "mode_used": "fast",
                        "escalated": False,
                        "reason": analysis["reason"],
                        "analysis": analysis
                    }

