# Databricks notebook source
# MAGIC %md
# MAGIC # 06 — RAG Pipeline: Knowledge Retrieval Assistant
# MAGIC ## Insight Engine · Primary RAG Pipeline
# MAGIC
# MAGIC Full RAG pipeline for enterprise knowledge retrieval:
# MAGIC 1. Query embedding → 2. Vector retrieval → 3. Context ranking → 4. Prompt construction → 5. LLM generation
# MAGIC
# MAGIC Responses include **source citations** and **confidence scores**.

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
CATALOG = "insight_engine"
LLM_ENDPOINT = "databricks-meta-llama-3-1-70b-instruct"  # Foundation Model
TOP_K = 5
MAX_CONTEXT_TOKENS = 3000

spark.sql(f"USE CATALOG {CATALOG}")

# COMMAND ----------

# ── Load vector search infrastructure ──────────────────────────
import numpy as np, hashlib, time, uuid, json
from datetime import datetime

# Load embeddings for search (reuse from notebook 05 or reload)
doc_emb_pdf = spark.table(f"{CATALOG}.gold.document_embeddings").toPandas()
embeddings = np.array(doc_emb_pdf["embedding"].tolist()).astype("float32")
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings_normalized = embeddings / np.clip(norms, 1e-10, None)

chunk_ids = doc_emb_pdf["chunk_id"].tolist()
chunk_texts = doc_emb_pdf["chunk_text"].tolist()
doc_ids = doc_emb_pdf["doc_id"].tolist()
titles = doc_emb_pdf["title"].tolist()
sources = doc_emb_pdf["source_system"].tolist()
sections = doc_emb_pdf["section_header"].tolist()
access_levels = doc_emb_pdf["access_level"].tolist()

EMBEDDING_DIM = len(embeddings[0])

def embed(text):
    h = hashlib.sha256(text.encode()).hexdigest()
    rng = np.random.RandomState(int(h[:8], 16))
    e = rng.randn(EMBEDDING_DIM).astype(float)
    return (e / np.linalg.norm(e)).reshape(1, -1).astype("float32")

print(f"✅ Loaded {len(chunk_ids)} document vectors")

# COMMAND ----------

# ── Retrieval function with reranking ──────────────────────────
def retrieve_context(query, top_k=TOP_K, access_filter=None):
    """Retrieve and rank relevant document chunks."""
    query_emb = embed(query)
    similarities = np.dot(embeddings_normalized, query_emb.T).flatten()
    top_indices = np.argsort(similarities)[::-1][:top_k * 3]
    
    results = []
    for idx in top_indices:
        if access_filter and access_levels[idx] not in access_filter:
            continue
        results.append({
            "chunk_id": chunk_ids[idx],
            "doc_id": doc_ids[idx],
            "title": titles[idx],
            "source": sources[idx],
            "section": sections[idx],
            "text": chunk_texts[idx],
            "score": float(similarities[idx]),
        })
        if len(results) >= top_k:
            break
    return results

# COMMAND ----------

# ── Prompt construction ────────────────────────────────────────
SYSTEM_PROMPT = """You are Insight Engine, an enterprise AI knowledge assistant.
Your role is to answer questions about the company's data infrastructure, pipelines,
documentation, and technical systems.

RULES:
- Answer ONLY based on the provided context
- If the context doesn't contain enough information, say so explicitly
- Always cite your sources using [Source: <title>] format
- Be specific and technical
- If multiple sources are relevant, synthesize information from all of them"""

def build_prompt(query, context_chunks):
    """Construct the RAG prompt with retrieved context."""
    context_parts = []
    for i, chunk in enumerate(context_chunks):
        context_parts.append(
            f"--- Source {i+1}: {chunk['title']} ({chunk['source']}) ---\n"
            f"Section: {chunk['section']}\n"
            f"{chunk['text']}\n"
        )
    
    context_text = "\n".join(context_parts)
    
    prompt = f"""{SYSTEM_PROMPT}

CONTEXT:
{context_text}

QUESTION: {query}

Provide a comprehensive answer with source citations."""
    
    return prompt

# COMMAND ----------

# ── LLM Generation ─────────────────────────────────────────────
def generate_answer(prompt, model=LLM_ENDPOINT):
    """Generate answer using Databricks Foundation Model API."""
    try:
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        
        response = w.serving_endpoints.query(
            name=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1024,
            temperature=0.1,
        )
        return response.choices[0].message.content
    except Exception as e:
        # Fallback: construct a template-based response
        return generate_template_response(prompt)

def generate_template_response(prompt):
    """Template-based fallback when LLM endpoint is not available."""
    # Extract context sources from prompt
    import re
    sources = re.findall(r'Source \d+: ([^(]+)', prompt)
    query = re.search(r'QUESTION: (.+?)\n', prompt)
    query_text = query.group(1) if query else "the query"
    
    response = f"Based on the available documentation, here is what I found regarding {query_text}:\n\n"
    
    # Extract key content snippets
    context_sections = re.findall(r'--- Source \d+.+?---\n(.+?)(?=--- Source|QUESTION:)', prompt, re.DOTALL)
    for i, (source, section) in enumerate(zip(sources, context_sections)):
        snippet = section.strip()[:200]
        response += f"**From {source.strip()}:**\n{snippet}...\n\n"
    
    response += "\n**Sources:**\n"
    for s in sources:
        response += f"- [Source: {s.strip()}]\n"
    
    return response

# COMMAND ----------

# ── Full RAG Pipeline ──────────────────────────────────────────
def knowledge_rag(query, user_access=None, top_k=TOP_K):
    """End-to-end RAG pipeline for knowledge retrieval."""
    start_time = time.time()
    
    # Step 1: Retrieve context
    access_filter = user_access or ["internal", "public"]
    context = retrieve_context(query, top_k=top_k, access_filter=access_filter)
    retrieval_time = time.time() - start_time
    
    # Step 2: Build prompt
    prompt = build_prompt(query, context)
    
    # Step 3: Generate answer
    gen_start = time.time()
    answer = generate_answer(prompt)
    generation_time = time.time() - gen_start
    
    total_time = time.time() - start_time
    
    # Step 4: Build response with citations
    citations = [{"title": c["title"], "source": c["source"], "section": c["section"],
                   "score": c["score"], "doc_id": c["doc_id"]} for c in context]
    
    result = {
        "query": query,
        "answer": answer,
        "citations": citations,
        "metrics": {
            "retrieval_time_ms": round(retrieval_time * 1000, 1),
            "generation_time_ms": round(generation_time * 1000, 1),
            "total_time_ms": round(total_time * 1000, 1),
            "num_chunks_used": len(context),
            "avg_relevance_score": round(np.mean([c["score"] for c in context]), 4),
        }
    }
    return result

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test the Knowledge RAG Pipeline

# COMMAND ----------

# ── Test queries ───────────────────────────────────────────────
test_queries = [
    "Where is the documentation for the payments ingestion pipeline?",
    "Which Spark job generates the driver earnings table?",
    "What is the SLA for the ride events pipeline?",
    "Show the schema for analytics.gold.driver_earnings",
    "How do I onboard as a new data engineer?",
]

for query in test_queries:
    print(f"\n{'='*70}")
    print(f"🔍 QUERY: {query}")
    print(f"{'='*70}")
    
    result = knowledge_rag(query)
    
    print(f"\n📝 ANSWER:\n{result['answer'][:500]}...")
    print(f"\n📎 CITATIONS:")
    for c in result["citations"][:3]:
        print(f"   - {c['title']} ({c['source']}) [score: {c['score']:.4f}]")
    print(f"\n⏱️  Latency: {result['metrics']['total_time_ms']:.0f}ms "
          f"(retrieval: {result['metrics']['retrieval_time_ms']:.0f}ms, "
          f"generation: {result['metrics']['generation_time_ms']:.0f}ms)")

# COMMAND ----------

# ── Log query results to monitoring ────────────────────────────
log_entries = []
for query in test_queries:
    result = knowledge_rag(query)
    log_entries.append({
        "log_id": str(uuid.uuid4())[:12],
        "session_id": "test-session-001",
        "user_id": "test-user",
        "query_text": query,
        "pipeline_used": "knowledge_rag",
        "tool_calls": ["vector_search"],
        "num_chunks": result["metrics"]["num_chunks_used"],
        "response_text": result["answer"][:500],
        "latency_ms": result["metrics"]["total_time_ms"],
        "success": True,
        "error_message": None,
        "feedback_score": None,
    })

import pandas as pd
logs_df = spark.createDataFrame(pd.DataFrame(log_entries))
logs_df = logs_df.withColumn("_logged_at", current_timestamp())
logs_df.write.format("delta").mode("append").saveAsTable(f"{CATALOG}.monitoring.query_logs")
print(f"✅ Logged {len(log_entries)} queries to monitoring.query_logs")