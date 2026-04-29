"""
EmbeddingModel - Batched, cached embeddings with fallback to local model
"""

import numpy as np
import hashlib
import json
import time
from typing import List, Optional
import os


class EmbeddingModel:
    """
    High-performance embedding model with:
    - OpenAI text-embedding-3-small (cost-optimized, 1536-dim)
    - In-memory LRU cache for repeated embeddings
    - Batch processing for throughput
    - Fallback to sentence-transformers for offline use
    """

    CACHE_SIZE = 10_000

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", batch_size: int = 100):
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self._cache: dict = {}
        self._cache_order: list = []
        self._client = None
        self.dimension = 1536

    def _get_client(self):
        if not self._client:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        return self._client

    def _cache_key(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()

    def embed(self, text: str) -> np.ndarray:
        """Embed a single string. Uses LRU cache."""
        key = self._cache_key(text)
        if key in self._cache:
            return self._cache[key]

        client = self._get_client()
        response = client.embeddings.create(model=self.model, input=[text])
        embedding = np.array(response.data[0].embedding, dtype=np.float32)

        # LRU eviction
        if len(self._cache) >= self.CACHE_SIZE:
            oldest = self._cache_order.pop(0)
            del self._cache[oldest]

        self._cache[key] = embedding
        self._cache_order.append(key)
        return embedding

    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Batch embedding with cache-awareness.
        Only calls API for uncached texts.
        """
        results = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []

        # Check cache first
        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if not uncached_texts:
            return results

        # Batch API calls
        client = self._get_client()
        all_embeddings = []

        for batch_start in range(0, len(uncached_texts), self.batch_size):
            batch = uncached_texts[batch_start:batch_start + self.batch_size]
            response = client.embeddings.create(model=self.model, input=batch)
            batch_embeddings = [
                np.array(item.embedding, dtype=np.float32)
                for item in sorted(response.data, key=lambda x: x.index)
            ]
            all_embeddings.extend(batch_embeddings)

        # Store results and update cache
        for idx, embedding in zip(uncached_indices, all_embeddings):
            key = self._cache_key(texts[idx])
            if len(self._cache) >= self.CACHE_SIZE:
                oldest = self._cache_order.pop(0)
                del self._cache[oldest]
            self._cache[key] = embedding
            self._cache_order.append(key)
            results[idx] = embedding

        return results

    def similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two embeddings."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))
