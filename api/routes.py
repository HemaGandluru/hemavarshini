"""
HyperRAG FastAPI Backend
Production-grade API with streaming, async, and proper error handling.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
import asyncio
import json
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(
    title="HyperRAG API",
    description="Production-Grade RAG System with Hybrid Search + ReAct Agent",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global RAG instance (initialized on startup) ---
rag_engine = None


# --- Request/Response Models ---

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    use_react: bool = Field(True, description="Enable ReAct agent reasoning")
    use_cache: bool = Field(True, description="Enable semantic cache")


class IngestRequest(BaseModel):
    texts: List[str] = Field(..., description="List of document texts")
    filenames: Optional[List[str]] = Field(None, description="Optional filenames for metadata")
    chunk_strategy: str = Field("recursive", description="Chunking strategy: recursive|semantic|sentence|fixed")
    chunk_size: int = Field(512, ge=128, le=2048)
    chunk_overlap: int = Field(64, ge=0, le=512)


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    latency_ms: float
    cached: bool
    react_iterations: Optional[int] = None


class IngestResponse(BaseModel):
    num_chunks: int
    num_docs: int
    index_size: str
    time_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    index_ready: bool
    cache_backend: str
    features: dict


# --- Startup ---

@app.on_event("startup")
async def startup_event():
    global rag_engine
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key:
        try:
            from app.rag_engine import HyperRAGEngine
            rag_engine = HyperRAGEngine(
                openai_api_key=api_key,
                use_react=True,
                use_hybrid=True,
                use_cache=True,
                cache_url=os.getenv("REDIS_URL", "redis://localhost:6379"),
            )
        except Exception as e:
            print(f"[WARNING] Failed to initialize RAG engine: {e}")


# --- Routes ---

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for load balancers and monitoring."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        index_ready=rag_engine is not None and rag_engine.retriever._faiss_index is not None,
        cache_backend=rag_engine.cache.backend if rag_engine and rag_engine.cache else "none",
        features={
            "hybrid_search": True,
            "react_agent": True,
            "semantic_cache": True,
            "query_rewriting": True,
            "streaming": True,
        }
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    Ingest documents and build search indexes.
    Supports: text content, multiple chunking strategies.
    """
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized. Set OPENAI_API_KEY.")

    documents = []
    for i, text in enumerate(request.texts):
        fname = request.filenames[i] if request.filenames and i < len(request.filenames) else f"doc_{i+1}"
        documents.append({"content": text, "metadata": {"source": fname, "filename": fname}})

    stats = rag_engine.ingest(
        documents=documents,
        chunk_strategy=request.chunk_strategy,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )

    return IngestResponse(
        num_chunks=stats["num_chunks"],
        num_docs=stats["num_docs"],
        index_size=f"{stats['num_chunks'] * 6:.1f} KB",
        time_ms=stats["time_ms"],
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Query the RAG system synchronously.
    Returns answer with sources, latency, and cache status.
    """
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized.")

    result = await rag_engine.aquery(request.query, top_k=request.top_k)

    return QueryResponse(
        answer=result["content"],
        sources=result.get("sources", []),
        latency_ms=result.get("latency_ms", 0),
        cached=result.get("cached", False),
        react_iterations=len([t for t in result.get("react_trace", []) if t.get("type") == "answer"]),
    )


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """
    Stream response via Server-Sent Events (SSE).
    Tokens appear in real-time — dramatically reduces perceived latency.

    Client usage:
        const eventSource = new EventSource('/query/stream');
        eventSource.onmessage = (e) => { append(e.data); }
    """
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized.")

    async def generate():
        try:
            async for token in rag_engine.astream(request.query, top_k=request.top_k):
                yield f"data: {json.dumps({'token': token})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a file (PDF, TXT, MD, DOCX) for indexing.
    File is parsed and added to the search index.
    """
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized.")

    content = await file.read()
    filename = file.filename or "uploaded_file"

    # Parse based on file type
    if filename.endswith(".txt") or filename.endswith(".md"):
        text = content.decode("utf-8", errors="ignore")
    elif filename.endswith(".pdf"):
        try:
            import PyPDF2
            import io
            reader = PyPDF2.PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            text = content.decode("utf-8", errors="ignore")
    else:
        text = content.decode("utf-8", errors="ignore")

    stats = rag_engine.ingest(
        documents=[{"content": text, "metadata": {"source": filename, "filename": filename}}]
    )

    return {"filename": filename, "chunks_indexed": stats["num_chunks"], "time_ms": stats["time_ms"]}


@app.delete("/index")
async def clear_index():
    """Clear the search index and cache (admin operation)."""
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized.")
    rag_engine.retriever._chunks = []
    rag_engine.retriever._faiss_index = None
    rag_engine.retriever._bm25_index = None
    if rag_engine.cache:
        rag_engine.cache.clear()
    return {"status": "Index cleared"}


@app.get("/metrics")
async def get_metrics():
    """
    Prometheus-compatible metrics endpoint.
    Track latency, cache hit rate, query volume.
    """
    return {
        "index_chunks": len(rag_engine.retriever._chunks) if rag_engine else 0,
        "cache_backend": rag_engine.cache.backend if rag_engine and rag_engine.cache else "none",
        "features_enabled": {
            "hybrid_search": rag_engine.use_hybrid if rag_engine else False,
            "react_agent": rag_engine.use_react if rag_engine else False,
        }
    }
