"""
SemanticCache - Two-level cache for RAG responses
L1: Exact match (hash-based, Redis, ~1ms)
L2: Semantic match (embedding similarity, Redis + numpy, ~40ms)

Why this matters:
- Identical queries: sub-millisecond from L1
- Paraphrased queries: ~40ms from L2
- vs 500-2000ms for full LLM pipeline
"""

import hashlib
import json
import time
import numpy as np
from typing import Optional


class SemanticCache:
    """
    Two-level cache:
    - L1: Exact hash cache (Redis or in-memory dict)
    - L2: Semantic cache (embedding similarity threshold)
    """

    def __init__(
        self,
        embedder,
        redis_url: str = "redis://localhost:6379",
        semantic_threshold: float = 0.92,
        ttl_seconds: int = 3600,
        max_memory_entries: int = 1000,
    ):
        self.embedder = embedder
        self.semantic_threshold = semantic_threshold
        self.ttl_seconds = ttl_seconds
        self.max_memory_entries = max_memory_entries

        # In-memory fallback (always available)
        self._l1_memory: dict = {}        # hash → response
        self._l2_memory: list = []         # [(embedding, response), ...]

        # Try Redis connection
        self._redis = None
        self._try_connect_redis(redis_url)

    def _try_connect_redis(self, url: str):
        try:
            import redis
            r = redis.from_url(url, socket_connect_timeout=1, socket_timeout=1)
            r.ping()
            self._redis = r
        except Exception:
            self._redis = None  # Graceful fallback to memory

    def _hash_query(self, query: str) -> str:
        return hashlib.sha256(query.strip().lower().encode()).hexdigest()

    async def get_exact(self, query: str) -> Optional[dict]:
        """L1: Exact string match lookup."""
        key = f"hyperrag:l1:{self._hash_query(query)}"

        # Try Redis
        if self._redis:
            try:
                data = self._redis.get(key)
                if data:
                    return json.loads(data)
            except Exception:
                pass

        # Fallback: memory
        return self._l1_memory.get(key)

    async def get_semantic(self, query: str, threshold: Optional[float] = None) -> Optional[dict]:
        """L2: Semantic similarity lookup."""
        t = threshold or self.semantic_threshold

        query_emb = self.embedder.embed(query)
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)

        # Check Redis L2 (stored as serialized entries)
        if self._redis:
            try:
                keys = self._redis.keys("hyperrag:l2:*")
                best_score = -1
                best_response = None

                for k in keys[:100]:  # Limit scan for performance
                    entry = self._redis.get(k)
                    if entry:
                        obj = json.loads(entry)
                        cached_emb = np.array(obj["embedding"], dtype=np.float32)
                        c_norm = cached_emb / (np.linalg.norm(cached_emb) + 1e-10)
                        score = float(np.dot(q_norm, c_norm))
                        if score > best_score:
                            best_score = score
                            best_response = obj["response"]

                if best_score >= t:
                    return best_response
            except Exception:
                pass

        # Fallback: in-memory L2
        best_score = -1
        best_response = None

        for cached_emb, response in self._l2_memory:
            c_norm = cached_emb / (np.linalg.norm(cached_emb) + 1e-10)
            score = float(np.dot(q_norm, c_norm))
            if score > best_score:
                best_score = score
                best_response = response

        if best_score >= t:
            return best_response

        return None

    async def set(self, query: str, query_embedding: np.ndarray, response: dict):
        """Store in both L1 (exact) and L2 (semantic) caches."""
        l1_key = f"hyperrag:l1:{self._hash_query(query)}"

        # Serialize response (remove non-serializable fields)
        safe_response = {
            k: v for k, v in response.items()
            if k not in ("react_trace",)  # Skip heavy trace data
        }
        safe_response["react_trace"] = []  # Keep key but empty for cached responses

        # Store L1
        if self._redis:
            try:
                self._redis.setex(l1_key, self.ttl_seconds, json.dumps(safe_response))
            except Exception:
                pass
        self._l1_memory[l1_key] = safe_response

        # Store L2
        emb_list = query_embedding.tolist()
        l2_key = f"hyperrag:l2:{self._hash_query(query)}"

        if self._redis:
            try:
                self._redis.setex(l2_key, self.ttl_seconds, json.dumps({
                    "embedding": emb_list,
                    "response": safe_response
                }))
            except Exception:
                pass

        # Memory L2
        if len(self._l2_memory) >= self.max_memory_entries:
            self._l2_memory.pop(0)
        self._l2_memory.append((query_embedding, safe_response))

    def clear(self):
        """Clear all cache entries."""
        self._l1_memory.clear()
        self._l2_memory.clear()
        if self._redis:
            try:
                for key in self._redis.keys("hyperrag:*"):
                    self._redis.delete(key)
            except Exception:
                pass

    @property
    def backend(self) -> str:
        return "redis" if self._redis else "memory"
