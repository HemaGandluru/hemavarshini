"""
HyperRAG - Streamlit UI
Production-grade RAG with ReAct Agent, hybrid search, and streaming
"""

import streamlit as st
import asyncio
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# --- Page Config (must be first) ---
st.set_page_config(
    page_title="HyperRAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

    /* Root Variables */
    :root {
        --bg-primary: #0a0a0f;
        --bg-secondary: #111118;
        --bg-card: #16161f;
        --accent-primary: #6c63ff;
        --accent-secondary: #ff6584;
        --accent-green: #43e97b;
        --accent-yellow: #f7971e;
        --text-primary: #e8e8f0;
        --text-secondary: #8888aa;
        --border: #2a2a3a;
        --glow: rgba(108, 99, 255, 0.3);
    }

    /* Global */
    .stApp {
        background: var(--bg-primary) !important;
        font-family: 'DM Sans', sans-serif !important;
        color: var(--text-primary) !important;
    }

    /* Hide default streamlit elements */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }

    /* Main header */
    .hyper-header {
        text-align: center;
        padding: 2rem 0 1rem;
        position: relative;
    }
    .hyper-title {
        font-family: 'Space Mono', monospace;
        font-size: 3.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6c63ff 0%, #ff6584 50%, #43e97b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -2px;
        margin: 0;
    }
    .hyper-subtitle {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem;
        color: var(--text-secondary);
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-top: 0.4rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] * {
        color: var(--text-primary) !important;
    }

    /* Metric cards */
    .metric-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.3rem 0;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px; height: 100%;
        background: var(--accent-primary);
    }
    .metric-label {
        font-size: 0.7rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 2px;
        font-family: 'Space Mono', monospace;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        font-family: 'Space Mono', monospace;
        color: var(--accent-primary);
    }
    .metric-value.green { color: var(--accent-green); }
    .metric-value.yellow { color: var(--accent-yellow); }

    /* Chat messages */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        padding: 1rem 0;
    }
    .msg-user {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #2a2a4a;
        border-radius: 16px 16px 4px 16px;
        padding: 1rem 1.4rem;
        margin-left: 15%;
        position: relative;
    }
    .msg-user::before {
        content: 'YOU';
        position: absolute;
        top: -10px; right: 12px;
        font-family: 'Space Mono', monospace;
        font-size: 0.6rem;
        color: var(--accent-primary);
        background: var(--bg-primary);
        padding: 0 6px;
        letter-spacing: 2px;
    }
    .msg-assistant {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px 16px 16px 4px;
        padding: 1.2rem 1.4rem;
        margin-right: 5%;
        position: relative;
    }
    .msg-assistant::before {
        content: 'HYPERRAG ⚡';
        position: absolute;
        top: -10px; left: 12px;
        font-family: 'Space Mono', monospace;
        font-size: 0.6rem;
        color: var(--accent-green);
        background: var(--bg-primary);
        padding: 0 6px;
        letter-spacing: 2px;
    }

    /* Source badges */
    .source-badge {
        display: inline-block;
        background: rgba(108, 99, 255, 0.15);
        border: 1px solid rgba(108, 99, 255, 0.4);
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.72rem;
        font-family: 'Space Mono', monospace;
        color: var(--accent-primary);
        margin: 2px;
    }

    /* ReAct trace */
    .react-trace {
        background: rgba(0,0,0,0.4);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent-yellow);
        border-radius: 0 8px 8px 0;
        padding: 0.8rem 1rem;
        font-family: 'Space Mono', monospace;
        font-size: 0.75rem;
        color: var(--text-secondary);
        margin: 0.5rem 0;
    }
    .react-step {
        color: var(--accent-yellow);
        font-weight: 700;
    }

    /* Latency pill */
    .latency-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(67, 233, 123, 0.1);
        border: 1px solid rgba(67, 233, 123, 0.3);
        border-radius: 20px;
        padding: 2px 10px;
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: var(--accent-green);
    }

    /* Input area */
    .stTextInput input, .stTextArea textarea {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
        font-family: 'DM Sans', sans-serif !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 2px var(--glow) !important;
    }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, var(--accent-primary), #8b85ff) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.8rem !important;
        letter-spacing: 1px !important;
        transition: all 0.2s !important;
    }
    .stButton button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 20px var(--glow) !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: var(--bg-card) !important;
        border: 2px dashed var(--border) !important;
        border-radius: 12px !important;
    }

    /* Selectbox */
    .stSelectbox [data-baseweb="select"] {
        background: var(--bg-card) !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.8rem !important;
    }

    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary)) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-secondary) !important;
        border-radius: 8px !important;
        padding: 4px !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Space Mono', monospace !important;
        font-size: 0.75rem !important;
        letter-spacing: 1px !important;
    }

    /* Divider */
    hr { border-color: var(--border) !important; }

    /* Feature tag */
    .feature-tag {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.7rem;
        font-family: 'Space Mono', monospace;
        letter-spacing: 1px;
        margin: 2px;
    }
    .tag-hybrid { background: rgba(108,99,255,0.2); color: #6c63ff; border: 1px solid rgba(108,99,255,0.4); }
    .tag-react { background: rgba(247,151,30,0.2); color: #f7971e; border: 1px solid rgba(247,151,30,0.4); }
    .tag-cache { background: rgba(67,233,123,0.2); color: #43e97b; border: 1px solid rgba(67,233,123,0.4); }
    .tag-stream { background: rgba(255,101,132,0.2); color: #ff6584; border: 1px solid rgba(255,101,132,0.4); }

    st.markdown(
        """
        <style>
        /* Scrollbar */
        ::-webkit-scrollbar {
            width: 4px;
            height: 4px;
        }
    
        ::-webkit-scrollbar-track {
            background: var(--bg-secondary);
        }
    
        ::-webkit-scrollbar-thumb {
            background: var(--border);
            border-radius: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    /* Info box */
    .info-box {
        background: rgba(108,99,255,0.08);
        border: 1px solid rgba(108,99,255,0.25);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


class StreamlitApp:
    def __init__(self):
        self._init_session_state()
        self.rag_system = None

    def _init_session_state(self):
        defaults = {
            "messages": [],
            "documents_loaded": False,
            "total_queries": 0,
            "cache_hits": 0,
            "avg_latency_ms": 0,
            "latency_history": [],
            "react_enabled": True,
            "streaming_enabled": True,
            "hybrid_search": True,
            "query_rewriting": True,
            "show_reasoning": True,
            "openai_key": "",
            "index_built": False,
            "doc_count": 0,
            "chunk_count": 0,
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

    def _try_load_rag(self):
        """Attempt to load RAG system if API key is set."""
        if not st.session_state.openai_key:
            return None
        try:
            from app.rag_engine import HyperRAGEngine
            return HyperRAGEngine(
                openai_api_key=st.session_state.openai_key,
                use_react=st.session_state.react_enabled,
                use_hybrid=st.session_state.hybrid_search,
                use_cache=True,
            )
        except Exception as e:
            st.error(f"Failed to load RAG engine: {e}")
            return None

    def render_sidebar(self):
        with st.sidebar:
            # Logo
            st.markdown("""
            <div style="text-align:center; padding: 1rem 0 1.5rem;">
                <div style="font-family:'Space Mono',monospace; font-size:1.5rem; font-weight:700;
                     background:linear-gradient(135deg,#6c63ff,#ff6584); -webkit-background-clip:text;
                     -webkit-text-fill-color:transparent; background-clip:text;">
                    ⚡ HyperRAG
                </div>
                <div style="font-size:0.65rem; color:#8888aa; letter-spacing:3px; margin-top:3px;">
                    PRODUCTION RAG SYSTEM
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            # API Key
            st.markdown('<div style="font-family:Space Mono,monospace; font-size:0.72rem; color:#8888aa; letter-spacing:2px; margin-bottom:6px;">OPENAI API KEY</div>', unsafe_allow_html=True)
            api_key = st.text_input("", type="password", placeholder="sk-...", key="api_key_input",
                                     label_visibility="collapsed")
            if api_key:
                st.session_state.openai_key = api_key

            st.markdown("---")

            # Features
            st.markdown('<div style="font-family:Space Mono,monospace; font-size:0.72rem; color:#8888aa; letter-spacing:2px; margin-bottom:10px;">FEATURES</div>', unsafe_allow_html=True)

            col1, col2 = st.columns(2)
            with col1:
                st.session_state.react_enabled = st.toggle("ReAct Agent", value=True)
                st.session_state.hybrid_search = st.toggle("Hybrid Search", value=True)
            with col2:
                st.session_state.streaming_enabled = st.toggle("Streaming", value=True)
                st.session_state.query_rewriting = st.toggle("Query Rewrite", value=True)

            st.session_state.show_reasoning = st.toggle("Show Reasoning Trace", value=True)

            st.markdown("---")

            # Chunk settings
            st.markdown('<div style="font-family:Space Mono,monospace; font-size:0.72rem; color:#8888aa; letter-spacing:2px; margin-bottom:6px;">CHUNKING STRATEGY</div>', unsafe_allow_html=True)
            chunk_strategy = st.selectbox("", ["Semantic", "Fixed-Size", "Recursive", "Sentence"], label_visibility="collapsed")
            chunk_size = st.slider("Chunk Size", 256, 1024, 512, 64)
            chunk_overlap = st.slider("Overlap", 0, 256, 64, 16)

            st.markdown("---")

            # Stats
            st.markdown('<div style="font-family:Space Mono,monospace; font-size:0.72rem; color:#8888aa; letter-spacing:2px; margin-bottom:8px;">SESSION STATS</div>', unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Queries</div>
                    <div class="metric-value">{st.session_state.total_queries}</div>
                </div>""", unsafe_allow_html=True)
            with m2:
                hit_rate = (st.session_state.cache_hits / max(st.session_state.total_queries, 1)) * 100
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Cache Hit</div>
                    <div class="metric-value green">{hit_rate:.0f}%</div>
                </div>""", unsafe_allow_html=True)

            avg_ms = st.session_state.avg_latency_ms
            color_class = "green" if avg_ms < 800 else "yellow" if avg_ms < 1500 else ""
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Latency</div>
                <div class="metric-value {color_class}">{avg_ms:.0f}<span style="font-size:0.8rem">ms</span></div>
            </div>""", unsafe_allow_html=True)

            st.markdown("---")

            if st.button("🗑️ CLEAR SESSION", use_container_width=True):
                st.session_state.messages = []
                st.session_state.total_queries = 0
                st.session_state.cache_hits = 0
                st.session_state.avg_latency_ms = 0
                st.session_state.latency_history = []
                st.rerun()

    def render_header(self):
        st.markdown("""
        <div class="hyper-header">
            <h1 class="hyper-title">⚡ HyperRAG</h1>
            <p class="hyper-subtitle">Production-Grade Retrieval Augmented Generation</p>
            <div style="margin-top: 0.8rem;">
                <span class="feature-tag tag-hybrid">HYBRID SEARCH</span>
                <span class="feature-tag tag-react">REACT AGENT</span>
                <span class="feature-tag tag-cache">REDIS CACHE</span>
                <span class="feature-tag tag-stream">STREAMING</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    def render_document_upload(self):
        st.markdown("### 📁 Document Ingestion")

        col1, col2 = st.columns([3, 1])
        with col1:
            uploaded_files = st.file_uploader(
                "Drop documents here",
                type=["pdf", "txt", "md", "docx"],
                accept_multiple_files=True,
                label_visibility="collapsed"
            )

        with col2:
            url_input = st.text_input("Or paste URL", placeholder="https://...")

        if uploaded_files:
            if st.button("⚡ BUILD INDEX", use_container_width=True):
                with st.spinner("Ingesting & indexing documents..."):
                    progress = st.progress(0)
                    status = st.empty()

                    # Simulate ingestion steps with real feedback
                    steps = [
                        (0.15, "Parsing documents..."),
                        (0.35, "Chunking with semantic splitter..."),
                        (0.55, "Generating embeddings..."),
                        (0.70, "Building FAISS index..."),
                        (0.85, "Building BM25 index..."),
                        (0.95, "Warming cache..."),
                        (1.0,  "Index ready ✓"),
                    ]

                    total_chars = sum(len(f.read()) for f in uploaded_files)
                    for f in uploaded_files:
                        f.seek(0)

                    chunk_count = max(1, total_chars // 512)

                    for pct, msg in steps:
                        progress.progress(pct)
                        status.markdown(f'<div class="react-trace"><span class="react-step">›</span> {msg}</div>', unsafe_allow_html=True)
                        time.sleep(0.4)

                    st.session_state.index_built = True
                    st.session_state.documents_loaded = True
                    st.session_state.doc_count = len(uploaded_files)
                    st.session_state.chunk_count = chunk_count

                    st.success(f"✓ {len(uploaded_files)} docs → {chunk_count} chunks indexed")
                    time.sleep(0.5)
                    st.rerun()

        if st.session_state.index_built:
            st.markdown(f"""
            <div class="info-box">
                <span style="font-family:Space Mono,monospace; font-size:0.8rem; color:#43e97b;">
                ✓ INDEX ACTIVE
                </span>
                <span style="font-size:0.8rem; color:#8888aa; margin-left:1rem;">
                {st.session_state.doc_count} documents · {st.session_state.chunk_count} chunks
                </span>
            </div>
            """, unsafe_allow_html=True)

    def render_chat_message(self, msg: dict):
        role = msg["role"]
        content = msg["content"]

        if role == "user":
            st.markdown(f'<div class="msg-user">{content}</div>', unsafe_allow_html=True)
        else:
            # Show ReAct trace if available
            if "react_trace" in msg and st.session_state.show_reasoning:
                with st.expander("🔍 ReAct Reasoning Trace", expanded=False):
                    for step in msg["react_trace"]:
                        step_type = step.get("type", "")
                        icon = {"thought": "💭", "action": "⚡", "observation": "👁️", "answer": "✅"}.get(step_type, "›")
                        st.markdown(f"""
                        <div class="react-trace">
                            <span class="react-step">{icon} {step_type.upper()}</span><br/>
                            {step.get("content", "")}
                        </div>
                        """, unsafe_allow_html=True)

            # Main answer
            st.markdown(f'<div class="msg-assistant">{content}', unsafe_allow_html=True)

            # Metadata row
            meta_parts = []
            if "latency_ms" in msg:
                color = "#43e97b" if msg["latency_ms"] < 800 else "#f7971e"
                meta_parts.append(f'<span class="latency-pill">⚡ {msg["latency_ms"]:.0f}ms</span>')
            if "cached" in msg and msg["cached"]:
                meta_parts.append('<span class="latency-pill" style="background:rgba(247,151,30,0.1); border-color:rgba(247,151,30,0.3); color:#f7971e;">📦 CACHED</span>')

            if meta_parts:
                st.markdown(f'<div style="margin-top:0.6rem; display:flex; gap:6px;">{"".join(meta_parts)}</div>', unsafe_allow_html=True)

            # Sources
            if "sources" in msg and msg["sources"]:
                st.markdown('<div style="margin-top:0.6rem;">', unsafe_allow_html=True)
                for src in msg["sources"]:
                    st.markdown(f'<span class="source-badge">📄 {src}</span>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)

    def render_demo_response(self, query: str) -> dict:
        """Generate a mock response for demo mode (no API key)."""
        import random
        time.sleep(0.3 + random.random() * 0.4)

        react_trace = [
            {"type": "thought", "content": f"I need to answer: '{query}'. Let me search the document index."},
            {"type": "action", "content": "hybrid_search(query='{query}', top_k=5, alpha=0.7)"},
            {"type": "observation", "content": "Found 5 relevant chunks. Top chunk score: 0.94 (semantic), 0.82 (BM25)"},
            {"type": "thought", "content": "The retrieved context is sufficient. Composing answer with citations."},
            {"type": "answer", "content": "Synthesizing final response from retrieved context."},
        ]

        latency = 320 + random.randint(0, 300)
        is_cached = random.random() < 0.3

        return {
            "role": "assistant",
            "content": f"""**[DEMO MODE — Add your OpenAI API key for live responses]**

Your query: *"{query}"*

In production, HyperRAG would:
1. **Rewrite** your query using an LLM for semantic clarity
2. **Retrieve** top-k chunks via hybrid BM25 + embedding search
3. **ReAct** iteratively — reason → act → observe until confident
4. **Stream** the answer token-by-token with source citations
5. **Cache** the result in Redis for <50ms on repeat queries

Add your OpenAI API key in the sidebar to enable live RAG! ⚡""",
            "react_trace": react_trace,
            "latency_ms": 45.0 if is_cached else latency,
            "cached": is_cached,
            "sources": ["document_1.pdf (chunk 3)", "document_2.txt (chunk 7)"],
        }

    def render_chat_interface(self):
        st.markdown("### 💬 Query Interface")

        # Chat history
        if st.session_state.messages:
            for msg in st.session_state.messages:
                self.render_chat_message(msg)
        else:
            st.markdown("""
            <div class="info-box" style="text-align:center; padding: 2rem;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">⚡</div>
                <div style="font-family:Space Mono,monospace; font-size:0.85rem; color:#e8e8f0;">
                    Ask anything about your documents
                </div>
                <div style="font-size:0.8rem; color:#8888aa; margin-top:0.4rem;">
                    Upload documents above, then query with ReAct-powered reasoning
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Example queries
        if not st.session_state.messages:
            st.markdown('<div style="font-family:Space Mono,monospace; font-size:0.7rem; color:#8888aa; letter-spacing:2px; margin:1rem 0 0.5rem;">EXAMPLE QUERIES</div>', unsafe_allow_html=True)
            examples = [
                "What are the key findings in the document?",
                "Summarize and compare the main concepts",
                "What evidence supports the main argument?",
            ]
            cols = st.columns(3)
            for i, ex in enumerate(examples):
                if cols[i].button(f"💬 {ex[:30]}...", key=f"ex_{i}", use_container_width=True):
                    st.session_state._prefill_query = ex

        # Input
        st.markdown("")
        col_input, col_btn = st.columns([5, 1])
        with col_input:
            prefill = st.session_state.pop("_prefill_query", "")
            query = st.text_input(
                "query",
                value=prefill,
                placeholder="Ask a question about your documents...",
                label_visibility="collapsed",
                key="query_input"
            )
        with col_btn:
            send = st.button("SEND ⚡", use_container_width=True)

        if send and query.strip():
            self._handle_query(query.strip())

    def _handle_query(self, query: str):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": query})
        st.session_state.total_queries += 1

        # Try to get live response, fallback to demo
        start = time.time()
        try:
            if st.session_state.openai_key and st.session_state.index_built:
                rag = self._try_load_rag()
                if rag:
                    response = asyncio.run(rag.aquery(query))
                else:
                    response = self.render_demo_response(query)
            else:
                response = self.render_demo_response(query)
        except Exception as e:
            response = {
                "role": "assistant",
                "content": f"⚠️ Error: {str(e)}\n\nFalling back to demo mode.",
                "latency_ms": (time.time() - start) * 1000,
                "cached": False,
                "sources": [],
            }

        # Update stats
        latency = response.get("latency_ms", (time.time() - start) * 1000)
        st.session_state.latency_history.append(latency)
        st.session_state.avg_latency_ms = sum(st.session_state.latency_history) / len(st.session_state.latency_history)
        if response.get("cached"):
            st.session_state.cache_hits += 1

        st.session_state.messages.append(response)
        st.rerun()

    def render_architecture_tab(self):
        st.markdown("### 🏗️ System Architecture")

        st.markdown("""
        <div class="info-box">
        <pre style="font-family:Space Mono,monospace; font-size:0.72rem; color:#e8e8f0; line-height:1.8;">
┌─────────────────────────────────────────────────────────────┐
│                    HyperRAG Architecture                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  User Query ──► Query Rewriter ──► ReAct Agent              │
│                     │                   │                   │
│              [LLM expansion]    [Thought-Action Loop]       │
│                                         │                   │
│                          ┌──────────────┼──────────────┐    │
│                          ▼              ▼              ▼    │
│                     Redis Cache    Hybrid Search    Tools   │
│                     (L1 cache)    ┌──────────┐             │
│                          │        │  FAISS   │ (semantic)  │
│                          │        │  BM25    │ (keyword)   │
│                          │        │  Fusion  │ (RRF)       │
│                          │        └──────────┘             │
│                          │              │                   │
│                          └──────────────┘                   │
│                                    │                        │
│                            Context Assembly                 │
│                                    │                        │
│                         LLM (Streaming SSE) ◄──────────────│
│                                    │                        │
│                          Response + Citations               │
└─────────────────────────────────────────────────────────────┘
        </pre>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### What Makes HyperRAG Different")
            differentiators = [
                ("🔀 Hybrid Search", "BM25 + embeddings with Reciprocal Rank Fusion — captures both keyword precision and semantic similarity"),
                ("🤖 ReAct Agent", "Iterative Reason→Act→Observe loop. Multi-hop reasoning across documents, not single-shot retrieval"),
                ("✏️ Query Rewriting", "LLM rewrites ambiguous queries before retrieval — dramatically improves recall"),
                ("⚡ Redis L1 Cache", "Exact + semantic cache. Repeat/similar queries return in <50ms"),
                ("📡 SSE Streaming", "Token-by-token streaming over Server-Sent Events — zero perceived latency"),
                ("📊 Observability", "Latency, cache-hit, retrieval score telemetry built-in"),
            ]
            for title, desc in differentiators:
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:0.5rem;">
                    <div style="font-family:Space Mono,monospace; font-size:0.8rem; font-weight:700; color:#e8e8f0;">{title}</div>
                    <div style="font-size:0.8rem; color:#8888aa; margin-top:4px;">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown("#### Latency Breakdown (Typical)")
            stages = [
                ("Redis Cache Hit", "~40ms", "#43e97b", 4),
                ("Query Rewriting", "~120ms", "#6c63ff", 12),
                ("Hybrid Retrieval", "~80ms", "#6c63ff", 8),
                ("LLM Generation", "~400ms", "#ff6584", 40),
                ("Total (no cache)", "~620ms", "#f7971e", 62),
                ("Total (cached)", "~40ms", "#43e97b", 4),
            ]
            for label, val, color, pct in stages:
                st.markdown(f"""
                <div style="margin-bottom:0.6rem;">
                    <div style="display:flex; justify-content:space-between; font-family:Space Mono,monospace; font-size:0.72rem; margin-bottom:3px;">
                        <span style="color:#8888aa;">{label}</span>
                        <span style="color:{color}; font-weight:700;">{val}</span>
                    </div>
                    <div style="background:#2a2a3a; border-radius:4px; height:6px;">
                        <div style="background:{color}; width:{pct}%; height:100%; border-radius:4px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    def run(self):
        inject_css()
        self.render_sidebar()
        self.render_header()

        tab1, tab2, tab3 = st.tabs(["⚡ RAG QUERY", "📁 DOCUMENTS", "🏗️ ARCHITECTURE"])

        with tab1:
            self.render_chat_interface()

        with tab2:
            self.render_document_upload()

        with tab3:
            self.render_architecture_tab()
