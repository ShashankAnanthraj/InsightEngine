import streamlit as st
import requests
import json
import time
import uuid
import numpy as np
import pandas as pd
from datetime import datetime

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(page_title="Insight Engine", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1a1a2e; text-align: center; }
    .sub-header { font-size: 1.1rem; color: #666; text-align: center; margin-bottom: 1.5rem; }
    .citation-box { background: #f0f4ff; padding: 10px; border-radius: 8px; border-left: 4px solid #3498db; margin: 5px 0; }
    .tool-badge { background: #e8f5e9; padding: 4px 10px; border-radius: 12px; font-size: 0.85rem; display: inline-block; margin: 2px; }
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 15px; border-radius: 10px; color: white; text-align: center; }
</style>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:12]

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 Insight Engine")
    st.caption("Enterprise AI Knowledge Platform")
    st.divider()
    
    page = st.radio("Navigation", ["💬 Chat", "📊 Dashboard", "🔧 Tools", "ℹ️ About"], label_visibility="collapsed")
    
    st.divider()
    st.markdown("### Settings")
    top_k = st.slider("Retrieved chunks", 3, 10, 5)
    show_citations = st.checkbox("Show citations", value=True)
    show_tools = st.checkbox("Show tool calls", value=True)
    
    st.divider()
    st.markdown("### RAG Pipelines")
    pipeline = st.selectbox("Active pipeline", 
        ["Knowledge Assistant", "SQL & Metadata", "Pipeline Docs", "Incident Search"])
    
    st.divider()
    if st.button("🗑️ Clear History"):
        st.session_state.messages = []
        st.rerun()
    
    st.caption(f"Session: {st.session_state.session_id}")

# ── Simulated Agent Backend ──────────────────────────────────
def agent_query(query, pipeline_name="knowledge"):
    """Simulate agent query (replace with actual endpoint call in production)."""
    time.sleep(0.5)  # Simulate latency
    
    tools_used = []
    citations = []
    
    query_lower = query.lower()
    if any(w in query_lower for w in ["schema", "column", "table"]):
        tools_used.append("sql_query")
        citations.append({"title": "Table Metadata", "source": "metadata", "score": 0.89})
    if any(w in query_lower for w in ["doc", "pipeline", "how"]):
        tools_used.append("doc_retrieval")
        citations.append({"title": "Pipeline Documentation", "source": "confluence", "score": 0.85})
    if any(w in query_lower for w in ["sla", "owner", "schedule"]):
        tools_used.append("metadata_lookup")
        citations.append({"title": "Pipeline Metadata", "source": "metadata", "score": 0.82})
    if any(w in query_lower for w in ["error", "incident", "fail"]):
        tools_used.append("log_retrieval")
        citations.append({"title": "Incident Logs", "source": "jira/slack", "score": 0.78})
    
    if not tools_used:
        tools_used = ["doc_retrieval"]
        citations = [{"title": "General Documentation", "source": "confluence", "score": 0.75}]
    
    answer = f"Based on the enterprise knowledge base, here is what I found regarding your query:\n\n"
    answer += f"Your question about *{query[:80]}* has been analyzed using the following tools: "
    answer += ", ".join([f"**{t}**" for t in tools_used]) + ".\n\n"
    answer += "The relevant information from our documentation and metadata systems indicates "
    answer += "that this relates to the company's data infrastructure. "
    answer += "Please check the cited sources below for detailed information.\n\n"
    answer += "**Note:** Connect this app to the actual model serving endpoint for production answers."
    
    return {
        "answer": answer,
        "tools_used": tools_used,
        "citations": citations,
        "latency_ms": round(np.random.uniform(200, 800), 1),
    }

# ── Chat Page ────────────────────────────────────────────────
if "Chat" in page:
    st.markdown('<div class="main-header">🧠 Insight Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Enterprise AI Knowledge Intelligence Platform</div>', unsafe_allow_html=True)
    
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "metadata" in msg:
                meta = msg["metadata"]
                if show_tools and meta.get("tools_used"):
                    tools_html = " ".join([f'<span class="tool-badge">🔧 {t}</span>' for t in meta["tools_used"]])
                    st.markdown(f"**Tools:** {tools_html}", unsafe_allow_html=True)
                if show_citations and meta.get("citations"):
                    st.markdown("**Sources:**")
                    for c in meta["citations"]:
                        st.markdown(f'<div class="citation-box">📄 <b>{c["title"]}</b> ({c["source"]}) — relevance: {c["score"]:.2f}</div>', unsafe_allow_html=True)
                if meta.get("latency_ms"):
                    st.caption(f"⏱️ {meta['latency_ms']}ms")
    
    # Chat input
    if prompt := st.chat_input("Ask about your data infrastructure..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = agent_query(prompt, pipeline)
            
            st.markdown(result["answer"])
            
            if show_tools and result.get("tools_used"):
                tools_html = " ".join([f'<span class="tool-badge">🔧 {t}</span>' for t in result["tools_used"]])
                st.markdown(f"**Tools:** {tools_html}", unsafe_allow_html=True)
            if show_citations and result.get("citations"):
                st.markdown("**Sources:**")
                for c in result["citations"]:
                    st.markdown(f'<div class="citation-box">📄 <b>{c["title"]}</b> ({c["source"]}) — relevance: {c["score"]:.2f}</div>', unsafe_allow_html=True)
            st.caption(f"⏱️ {result['latency_ms']}ms")
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "metadata": result,
        })
    
    # Suggested queries
    if not st.session_state.messages:
        st.markdown("### 💡 Try asking:")
        cols = st.columns(2)
        suggestions = [
            "Where is the documentation for the payments pipeline?",
            "Show the schema for analytics.gold.driver_earnings",
            "What is the SLA for the ride events pipeline?",
            "Recent incidents with data quality",
        ]
        for i, s in enumerate(suggestions):
            with cols[i % 2]:
                if st.button(s, key=f"sug_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": s})
                    st.rerun()

# ── Dashboard Page ───────────────────────────────────────────
elif "Dashboard" in page:
    st.markdown("### 📊 Platform Dashboard")
    
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Documents Indexed", "856", "+23")
    k2.metric("Avg Latency", "342ms", "-15ms")
    k3.metric("Query Success", "96.7%", "+0.3%")
    k4.metric("Active Users", "47", "+5")
    
    st.divider()
    
    import plotly.express as px
    import plotly.graph_objects as go
    
    # Latency over time
    dates = pd.date_range(end=datetime.now(), periods=30, freq="D")
    latency_data = pd.DataFrame({
        "Date": dates,
        "Retrieval": 120 + np.random.normal(0, 15, 30),
        "Generation": 650 + np.random.normal(0, 50, 30),
        "Total": 800 + np.random.normal(0, 60, 30),
    })
    
    fig = px.line(latency_data, x="Date", y=["Retrieval", "Generation", "Total"],
                 title="RAG Pipeline Latency Trend (ms)")
    st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        tool_data = pd.DataFrame({
            "Tool": ["doc_retrieval", "sql_query", "metadata_lookup", "log_retrieval", "lineage"],
            "Usage": [450, 280, 190, 120, 65],
        })
        fig = px.bar(tool_data, x="Tool", y="Usage", title="Tool Usage Distribution",
                    color="Tool", color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        pipeline_data = pd.DataFrame({
            "Pipeline": ["Knowledge", "SQL/Metadata", "Pipeline Docs", "Incident"],
            "Queries": [520, 310, 180, 95],
        })
        fig = px.pie(pipeline_data, values="Queries", names="Pipeline",
                    title="Queries by RAG Pipeline")
        st.plotly_chart(fig, use_container_width=True)

# ── Tools Page ───────────────────────────────────────────────
elif "Tools" in page:
    st.markdown("### 🔧 Agent Tools")
    
    tools_info = {
        "sql_query": {"desc": "Query table schemas, column definitions, and metadata", "icon": "🗃️"},
        "doc_retrieval": {"desc": "Retrieve documentation via vector search", "icon": "📄"},
        "metadata_lookup": {"desc": "Look up pipeline/job metadata, SLAs, owners", "icon": "🔍"},
        "log_retrieval": {"desc": "Search Slack & Jira for incidents and errors", "icon": "📋"},
        "lineage": {"desc": "Trace data lineage and dependencies", "icon": "🔗"},
    }
    
    for name, info in tools_info.items():
        with st.expander(f"{info['icon']} {name}", expanded=False):
            st.markdown(f"**{info['desc']}**")
            st.code(f"# Tool: {name}\n# Triggered when query matches intent patterns\n# Returns structured results from enterprise data")

# ── About Page ───────────────────────────────────────────────
elif "About" in page:
    st.markdown("### ℹ️ About Insight Engine")
    st.markdown("""
    **Insight Engine** is a production-grade Enterprise AI Knowledge Intelligence Platform
    built on the Databricks Lakehouse.
    
    #### Architecture
    - **Data Layer**: Delta Lake Medallion Architecture (Bronze → Silver → Gold)
    - **Ingestion**: Auto Loader + Structured Streaming + Batch
    - **Embeddings**: Foundation Model API (BGE-Large)
    - **Vector Search**: Databricks Vector Search + FAISS
    - **RAG**: 4 specialized retrieval pipelines
    - **Agent**: MCP-based tool orchestration with 5 tools
    - **ML**: Intent classification, document classification, reranking
    - **Monitoring**: Latency, drift, quality metrics
    
    #### Data Sources
    Confluence docs, Slack messages, GitHub repos, Jira tickets, Pipeline metadata
    """)
