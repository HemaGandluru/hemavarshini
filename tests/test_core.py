"""
HyperRAG Test Suite
Tests for all core components: chunker, retriever, cache, query rewriter.
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --- Chunker Tests ---

class TestSmartChunker:
    def setup_method(self):
        from utils.chunker import SmartChunker
        self.text = (
            "Artificial intelligence is transforming industries worldwide. "
            "Machine learning models can now outperform humans at specific tasks. "
            "Deep learning has revolutionized computer vision and natural language processing.\n\n"
            "The development of large language models marked a turning point. "
            "Systems like GPT-4 demonstrate emergent capabilities across diverse domains. "
            "Researchers continue to push the boundaries of what AI systems can accomplish.\n\n"
            "Ethical considerations around AI deployment are increasingly important. "
            "Bias in training data can lead to discriminatory outcomes. "
            "Transparency and explainability remain active research areas."
        ) * 5  # Make it long enough to test chunking

    def test_fixed_split_chunk_size(self):
        from utils.chunker import SmartChunker
        chunker = SmartChunker(strategy="fixed", chunk_size=200, overlap=20)
        chunks = chunker.split(self.text)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk["text"]) <= 250  # Allow some tolerance for word boundaries

    def test_recursive_split_produces_chunks(self):
        from utils.chunker import SmartChunker
        chunker = SmartChunker(strategy="recursive", chunk_size=300, overlap=30)
        chunks = chunker.split(self.text, metadata={"source": "test.txt", "filename": "test.txt"})
        assert len(chunks) > 0
        for chunk in chunks:
            assert "text" in chunk
            assert "chunk_id" in chunk
            assert "source" in chunk
            assert chunk["word_count"] > 0

    def test_semantic_split_paragraph_boundaries(self):
        from utils.chunker import SmartChunker
        chunker = SmartChunker(strategy="semantic", chunk_size=400, overlap=50)
        chunks = chunker.split(self.text)
        assert len(chunks) > 1
        assert all("text" in c for c in chunks)

    def test_sentence_split_preserves_meaning(self):
        from utils.chunker import SmartChunker
        simple_text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        chunker = SmartChunker(strategy="sentence", chunk_size=50, overlap=0)
        chunks = chunker.split(simple_text)
        assert len(chunks) > 1
        # Reconstructed text should contain all content
        all_text = " ".join(c["text"] for c in chunks)
        assert "First sentence" in all_text
        assert "Fifth sentence" in all_text

    def test_metadata_propagation(self):
        from utils.chunker import SmartChunker
        chunker = SmartChunker(chunk_size=200, overlap=20)
        meta = {"source": "report.pdf", "filename": "report.pdf", "page": 1}
        chunks = chunker.split(self.text, metadata=meta)
        for chunk in chunks:
            assert chunk["source"] == "report.pdf"
            assert chunk["filename"] == "report.pdf"

    def test_empty_text_returns_empty(self):
        from utils.chunker import SmartChunker
        chunker = SmartChunker()
        chunks = chunker.split("")
        assert chunks == []

    def test_short_text_single_chunk(self):
        from utils.chunker import SmartChunker
        chunker = SmartChunker(chunk_size=1000)
        chunks = chunker.split("This is a short text.")
        assert len(chunks) == 1
        assert chunks[0]["text"] == "This is a short text."


# --- Hybrid Retriever Tests ---

class TestHybridRetriever:
    def setup_method(self):
        """Build a small test index."""
        self.chunks = [
            {"text": "Python is a high-level programming language known for readability.", "source": "doc1"},
            {"text": "Machine learning uses statistical methods to enable computers to learn.", "source": "doc2"},
            {"text": "Neural networks are inspired by the structure of biological brains.", "source": "doc3"},
            {"text": "FastAPI is a modern web framework for building APIs with Python.", "source": "doc4"},
            {"text": "Redis is an in-memory data structure store used as a database and cache.", "source": "doc5"},
        ]
        # Create random embeddings for testing (skip OpenAI)
        np.random.seed(42)
        self.embeddings = [np.random.rand(1536).astype(np.float32) for _ in self.chunks]

    def test_build_index(self):
        try:
            from models.retriever import HybridRetriever
            retriever = HybridRetriever(use_hybrid=False)
            retriever.build_index(self.chunks, self.embeddings)
            assert retriever._faiss_index is not None
            assert len(retriever._chunks) == len(self.chunks)
        except ImportError as e:
            pytest.skip(f"FAISS not available: {e}")

    def test_dense_search_returns_results(self):
        try:
            from models.retriever import HybridRetriever
            retriever = HybridRetriever(use_hybrid=False)
            retriever.build_index(self.chunks, self.embeddings)
            query_emb = np.random.rand(1536).astype(np.float32)
            results = retriever.search("python programming", query_emb, top_k=3)
            assert len(results) <= 3
            assert all("text" in r for r in results)
            assert all("score" in r for r in results)
        except ImportError as e:
            pytest.skip(f"FAISS not available: {e}")

    def test_hybrid_search_with_bm25(self):
        try:
            from models.retriever import HybridRetriever
            retriever = HybridRetriever(use_hybrid=True)
            retriever.build_index(self.chunks, self.embeddings)
            query_emb = np.random.rand(1536).astype(np.float32)
            results = retriever.search("Redis cache database", query_emb, top_k=3)
            assert len(results) > 0
            # Hybrid should return results with method annotation
            assert any(r.get("retrieval_method") == "hybrid_rrf" for r in results)
        except ImportError as e:
            pytest.skip(f"FAISS or rank_bm25 not available: {e}")

    def test_search_respects_top_k(self):
        try:
            from models.retriever import HybridRetriever
            retriever = HybridRetriever(use_hybrid=False)
            retriever.build_index(self.chunks, self.embeddings)
            query_emb = np.random.rand(1536).astype(np.float32)
            for k in [1, 2, 3]:
                results = retriever.search("test", query_emb, top_k=k)
                assert len(results) <= k
        except ImportError as e:
            pytest.skip(f"FAISS not available: {e}")

    def test_empty_index_returns_empty(self):
        from models.retriever import HybridRetriever
        retriever = HybridRetriever()
        query_emb = np.random.rand(1536).astype(np.float32)
        results = retriever.search("anything", query_emb, top_k=5)
        assert results == []


# --- Semantic Cache Tests ---

class TestSemanticCache:
    def setup_method(self):
        """Use a mock embedder for cache tests."""
        class MockEmbedder:
            def embed(self, text):
                # Deterministic pseudo-embedding based on text length
                np.random.seed(len(text))
                return np.random.rand(1536).astype(np.float32)

        from utils.cache import SemanticCache
        self.cache = SemanticCache(
            embedder=MockEmbedder(),
            redis_url="redis://localhost:9999",  # Intentionally wrong — forces memory fallback
        )

    @pytest.mark.asyncio
    async def test_l1_exact_cache_miss(self):
        result = await self.cache.get_exact("nonexistent query xyz")
        assert result is None

    @pytest.mark.asyncio
    async def test_l1_store_and_retrieve(self):
        import numpy as np
        query = "test query for l1 cache"
        emb = np.random.rand(1536).astype(np.float32)
        response = {"role": "assistant", "content": "test answer", "sources": []}

        await self.cache.set(query, emb, response)
        result = await self.cache.get_exact(query)
        assert result is not None
        assert result["content"] == "test answer"

    @pytest.mark.asyncio
    async def test_cache_uses_memory_fallback(self):
        """Cache should work even without Redis."""
        assert self.cache.backend == "memory"

    @pytest.mark.asyncio
    async def test_clear_cache(self):
        import numpy as np
        query = "query to be cleared"
        emb = np.random.rand(1536).astype(np.float32)
        await self.cache.set(query, emb, {"content": "answer"})

        self.cache.clear()
        result = await self.cache.get_exact(query)
        assert result is None


# --- Query Rewriter Tests (offline / mock) ---

class TestQueryRewriter:
    def test_rewriter_has_cache(self):
        """QueryRewriter should have an internal cache dict."""
        from utils.query_rewriter import QueryRewriter
        rewriter = QueryRewriter(api_key="fake-key-for-structure-test")
        assert hasattr(rewriter, "_cache")
        assert isinstance(rewriter._cache, dict)


# --- Integration: Chunker → Retriever Pipeline ---

class TestIngestionPipeline:
    def test_chunker_to_retriever_pipeline(self):
        try:
            from utils.chunker import SmartChunker
            from models.retriever import HybridRetriever

            text = (
                "The quick brown fox jumps over the lazy dog. "
                "This sentence is used for testing purposes in natural language processing. "
                "Text chunking divides documents into smaller, manageable pieces. "
            ) * 20

            chunker = SmartChunker(strategy="recursive", chunk_size=200, overlap=20)
            chunks = chunker.split(text, metadata={"source": "test.txt", "filename": "test.txt"})

            assert len(chunks) > 0

            # Fake embeddings
            np.random.seed(1)
            embeddings = [np.random.rand(1536).astype(np.float32) for _ in chunks]

            retriever = HybridRetriever(use_hybrid=False)
            retriever.build_index(chunks, embeddings)

            query_emb = np.random.rand(1536).astype(np.float32)
            results = retriever.search("natural language processing", query_emb, top_k=3)

            assert len(results) > 0
            assert all("text" in r for r in results)
            assert all("source" in r for r in results)

        except ImportError as e:
            pytest.skip(f"Required library not available: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
