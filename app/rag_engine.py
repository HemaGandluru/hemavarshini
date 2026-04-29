"""
HyperRAG Engine - Production-Grade RAG with Hybrid Search + ReAct Agent
"""

import time
from typing import AsyncGenerator
import os

class HyperRAGEngine:
    """
    Production RAG Engine featuring:
    - Hybrid BM25 + FAISS search with Reciprocal Rank Fusion
    - ReAct agent for multi-hop reasoning
    - Redis semantic cache (L1 + L2)
    - Query rewriting
    - Streaming SSE responses
    """

    def __init__(
        self,
        openai_api_key: str,
        use_react: bool = True,
        use_hybrid: bool = True,
        use_cache: bool = True,
        cache_url: str = "redis://localhost:6379",
    ):
        self.openai_api_key = openai_api_key
        self.use_react = use_react
        self.use_hybrid = use_hybrid
        self.use_cache = use_cache

        os.environ["OPENAI_API_KEY"] = openai_api_key

        self._init_components()

    def _init_components(self):
        """Lazy-load components to minimize startup time."""
        from models.embedder import EmbeddingModel
        from models.retriever import HybridRetriever
        from models.react_agent import ReActAgent
        from utils.cache import SemanticCache
        from utils.query_rewriter import QueryRewriter

        self.embedder = EmbeddingModel(api_key=self.openai_api_key)
        self.retriever = HybridRetriever(use_hybrid=self.use_hybrid)
        self.react_agent = ReActAgent(api_key=self.openai_api_key) if self.use_react else None
        self.cache = SemanticCache(embedder=self.embedder) if self.use_cache else None
        self.rewriter = QueryRewriter(api_key=self.openai_api_key)

    def ingest(self, documents: list[dict], chunk_strategy: str = "semantic",
               chunk_size: int = 512, chunk_overlap: int = 64) -> dict:
        """
        Ingest and index documents.
        Returns stats: num_chunks, index_size_mb, time_ms
        """
        from utils.chunker import SmartChunker

        t0 = time.time()
        chunker = SmartChunker(strategy=chunk_strategy, chunk_size=chunk_size, overlap=chunk_overlap)

        all_chunks = []
        for doc in documents:
            chunks = chunker.split(doc["content"], metadata=doc.get("metadata", {}))
            all_chunks.extend(chunks)

        embeddings = self.embedder.embed_batch([c["text"] for c in all_chunks])
        self.retriever.build_index(all_chunks, embeddings)

        elapsed = (time.time() - t0) * 1000
        return {
            "num_chunks": len(all_chunks),
            "num_docs": len(documents),
            "time_ms": elapsed,
        }

    async def aquery(self, query: str, top_k: int = 5) -> dict:
        """
        Async query pipeline:
        1. Check cache
        2. Rewrite query
        3. Retrieve (hybrid)
        4. ReAct reasoning (if enabled)
        5. Generate answer
        6. Cache result
        """
        t0 = time.time()

        # L1: Exact cache
        if self.cache:
            cached = await self.cache.get_exact(query)
            if cached:
                return {
                    **cached,
                    "cached": True,
                    "latency_ms": (time.time() - t0) * 1000,
                }
        
        # L2: Semantic cache
        if self.cache:
            cached = await self.cache.get_semantic(query, threshold=0.92)
            if cached:
                return {
                    **cached,
                    "cached": True,
                    "latency_ms": (time.time() - t0) * 1000,
                }

        # Query rewriting
        rewritten_query = query
        if self.rewriter:
            rewritten_query = await self.rewriter.rewrite(query)

        # Hybrid retrieval
        query_embedding = self.embedder.embed(rewritten_query)
        chunks = self.retriever.search(rewritten_query, query_embedding, top_k=top_k)

        # ReAct agent or direct generation
        if self.react_agent and self.use_react:
            result = await self.react_agent.run(
                original_query=query,
                rewritten_query=rewritten_query,
                initial_context=chunks,
                retriever=self.retriever,
                embedder=self.embedder,
            )
        else:
            result = await self._direct_generate(query, chunks)

        latency_ms = (time.time() - t0) * 1000
        response = {
            "role": "assistant",
            "content": result["answer"],
            "react_trace": result.get("trace", []),
            "sources": [c.get("source", "unknown") for c in result.get("used_chunks", chunks[:3])],
            "latency_ms": latency_ms,
            "cached": False,
        }

        # Store in cache
        if self.cache:
            await self.cache.set(query, query_embedding, response)

        return response

    async def astream(self, query: str, top_k: int = 5) -> AsyncGenerator[str, None]:
        """Stream response tokens via SSE."""
        from openai import AsyncOpenAI

        rewritten = await self.rewriter.rewrite(query) if self.rewriter else query
        q_emb = self.embedder.embed(rewritten)
        chunks = self.retriever.search(rewritten, q_emb, top_k=top_k)
        context = "\n\n".join([f"[Source: {c.get('source','doc')}]\n{c['text']}" for c in chunks])

        client = AsyncOpenAI(api_key=self.openai_api_key)
        system_prompt = (
            "You are a precise document QA assistant. Answer ONLY from the provided context. "
            "Cite sources. If context is insufficient, say so clearly."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

        async with client.chat.completions.stream(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=800,
            temperature=0.1,
        ) as stream:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

    async def _direct_generate(self, query: str, chunks: list) -> dict:
        """Direct LLM generation without ReAct loop."""
        from openai import AsyncOpenAI

        context = "\n\n".join([
            f"[Source: {c.get('source', 'doc')} | Score: {c.get('score', 0):.2f}]\n{c['text']}"
            for c in chunks
        ])

        client = AsyncOpenAI(api_key=self.openai_api_key)
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise document QA assistant. "
                        "Answer concisely and accurately from context only. Cite sources."
                    )
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}"
                }
            ],
            max_tokens=600,
            temperature=0.1,
        )
        return {
            "answer": response.choices[0].message.content,
            "used_chunks": chunks,
            "trace": [],
        }
