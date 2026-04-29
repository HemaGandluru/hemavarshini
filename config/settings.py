"""
HyperRAG Configuration
All settings with environment variable overrides and sensible defaults.
"""

import os
from dataclasses import dataclass, field


@dataclass
class RAGConfig:
    # LLM
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    llm_model: str = "gpt-4o-mini"          # Cost-optimized, 128k context
    embedding_model: str = "text-embedding-3-small"  # 1536-dim, fast + cheap
    max_tokens: int = 800
    temperature: float = 0.1               # Low temp for factual QA

    # Retrieval
    default_top_k: int = 5
    hybrid_alpha: float = 0.7              # 70% semantic, 30% keyword
    rrf_k: int = 60                        # RRF smoothing parameter
    mmr_lambda: float = 0.7               # MMR diversity vs relevance tradeoff
    use_hybrid: bool = True
    use_mmr: bool = True

    # Chunking
    chunk_strategy: str = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Cache
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379"))
    cache_ttl_seconds: int = 3600
    semantic_cache_threshold: float = 0.92
    use_cache: bool = True

    # ReAct
    use_react: bool = True
    react_max_iterations: int = 5

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4


# Global config instance
config = RAGConfig()
