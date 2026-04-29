"""
HybridRetriever - FAISS dense search + BM25 sparse search with RRF fusion
This is the core differentiator: hybrid search outperforms either method alone.
"""

import numpy as np
from typing import List, Optional
import time


class HybridRetriever:
    """
    Hybrid retrieval combining:
    - FAISS (dense vector search) — semantic similarity
    - BM25 (sparse keyword search) — exact/rare term matching
    - Reciprocal Rank Fusion (RRF) — combines ranked lists optimally
    - MMR (Maximal Marginal Relevance) — reduces redundancy in results

    Why hybrid?
    - Dense-only: misses exact matches, rare terms, proper nouns
    - Sparse-only: misses paraphrase/semantic matches
    - Hybrid: best of both worlds, +15-25% recall in benchmarks
    """

    def __init__(self, use_hybrid: bool = True, rrf_k: int = 60, alpha: float = 0.7):
        """
        Args:
            use_hybrid: Enable BM25 + FAISS fusion (vs FAISS-only)
            rrf_k: RRF parameter (higher = smoother ranking)
            alpha: Weight for dense results (1-alpha for sparse)
        """
        self.use_hybrid = use_hybrid
        self.rrf_k = rrf_k
        self.alpha = alpha  # 0.7 = 70% semantic, 30% keyword
        self._chunks: List[dict] = []
        self._faiss_index = None
        self._bm25_index = None
        self._embeddings: Optional[np.ndarray] = None

    def build_index(self, chunks: List[dict], embeddings: List[np.ndarray]) -> None:
        """Build both FAISS and BM25 indexes."""
        import faiss

        self._chunks = chunks
        self._embeddings = np.array(embeddings, dtype=np.float32)

        # Normalize for cosine similarity
        faiss.normalize_L2(self._embeddings)

        # FAISS index — using IVF for scale, flat for small corpora
        dim = self._embeddings.shape[1]
        n = len(chunks)

        if n > 1000:
            # IVF index for large corpora — much faster search
            nlist = min(int(np.sqrt(n)), 256)
            quantizer = faiss.IndexFlatIP(dim)
            self._faiss_index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            self._faiss_index.train(self._embeddings)
            self._faiss_index.nprobe = 16  # Search 16 cells — balance speed/recall
        else:
            # Flat index for small corpora — exact search
            self._faiss_index = faiss.IndexFlatIP(dim)

        self._faiss_index.add(self._embeddings)

        # BM25 index
        if self.use_hybrid:
            self._build_bm25(chunks)

    def _build_bm25(self, chunks: List[dict]) -> None:
        """Build BM25 index from chunk texts."""
        try:
            from rank_bm25 import BM25Okapi
            tokenized = [self._tokenize(c["text"]) for c in chunks]
            self._bm25_index = BM25Okapi(tokenized)
        except ImportError:
            self._bm25_index = None

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace + lowercase tokenizer."""
        return text.lower().split()

    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int = 5,
        use_mmr: bool = True,
        mmr_lambda: float = 0.7,
    ) -> List[dict]:
        """
        Hybrid search: FAISS + BM25 → RRF fusion → MMR reranking
        Returns chunks sorted by relevance with scores attached.
        """
        if self._faiss_index is None or len(self._chunks) == 0:
            return []

        fetch_k = min(top_k * 3, len(self._chunks))

        # --- Dense retrieval (FAISS) ---
        q_emb = query_embedding.astype(np.float32).reshape(1, -1)
        import faiss as _faiss
        _faiss.normalize_L2(q_emb)

        distances, indices = self._faiss_index.search(q_emb, fetch_k)
        dense_results = {
            int(indices[0][i]): (i, float(distances[0][i]))
            for i in range(len(indices[0]))
            if indices[0][i] >= 0
        }

        if not self.use_hybrid or self._bm25_index is None:
            # Dense-only: just return top_k
            ranked = sorted(dense_results.items(), key=lambda x: x[1][0])
            chunks = []
            for idx, (rank, score) in ranked[:top_k]:
                chunk = dict(self._chunks[idx])
                chunk["score"] = score
                chunk["retrieval_method"] = "dense"
                chunks.append(chunk)
            return chunks

        # --- Sparse retrieval (BM25) ---
        tokenized_query = self._tokenize(query)
        bm25_scores = self._bm25_index.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:fetch_k]
        sparse_results = {
            int(idx): (rank, float(bm25_scores[idx]))
            for rank, idx in enumerate(bm25_top_indices)
        }

        # --- Reciprocal Rank Fusion ---
        rrf_scores = {}
        all_indices = set(dense_results.keys()) | set(sparse_results.keys())

        for idx in all_indices:
            score = 0.0
            if idx in dense_results:
                dense_rank = dense_results[idx][0]
                score += self.alpha * (1.0 / (self.rrf_k + dense_rank + 1))
            if idx in sparse_results:
                sparse_rank = sparse_results[idx][0]
                score += (1 - self.alpha) * (1.0 / (self.rrf_k + sparse_rank + 1))
            rrf_scores[idx] = score

        # Sort by RRF score
        sorted_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # --- MMR Reranking (reduce redundancy) ---
        if use_mmr and len(sorted_indices) > top_k:
            selected = self._mmr_rerank(
                sorted_indices[:fetch_k],
                query_embedding,
                top_k=top_k,
                lambda_=mmr_lambda
            )
        else:
            selected = [idx for idx, _ in sorted_indices[:top_k]]

        # Build result list
        result_chunks = []
        for idx in selected:
            chunk = dict(self._chunks[idx])
            chunk["score"] = rrf_scores.get(idx, 0.0)
            chunk["retrieval_method"] = "hybrid_rrf"
            result_chunks.append(chunk)

        return result_chunks

    def _mmr_rerank(
        self,
        candidates: list,
        query_embedding: np.ndarray,
        top_k: int,
        lambda_: float = 0.7,
    ) -> List[int]:
        """
        Maximal Marginal Relevance:
        Balances relevance to query vs diversity from already-selected docs.
        Prevents returning 5 near-identical chunks.
        """
        selected = []
        candidate_indices = [idx for idx, _ in candidates]
        relevance_scores = {idx: score for idx, score in candidates}

        while len(selected) < top_k and candidate_indices:
            best_idx = None
            best_score = -float("inf")

            for idx in candidate_indices:
                rel_score = relevance_scores[idx]

                if not selected:
                    mmr_score = rel_score
                else:
                    # Max similarity to already-selected
                    if self._embeddings is not None and idx < len(self._embeddings):
                        emb = self._embeddings[idx]
                        sim_to_selected = max(
                            float(np.dot(emb, self._embeddings[s]))
                            for s in selected
                            if s < len(self._embeddings)
                        )
                    else:
                        sim_to_selected = 0.0
                    mmr_score = lambda_ * rel_score - (1 - lambda_) * sim_to_selected

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx is not None:
                selected.append(best_idx)
                candidate_indices.remove(best_idx)

        return selected
