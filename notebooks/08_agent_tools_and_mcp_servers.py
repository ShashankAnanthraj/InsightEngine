# Databricks notebook source
# MAGIC %md
# MAGIC # 08 — AI Agent Layer & MCP Tools
# MAGIC ## Insight Engine · Agent Orchestration
# MAGIC
# MAGIC Implements an AI Agent that dynamically selects tools based on user queries:
# MAGIC
# MAGIC | Tool | Trigger | Purpose |
# MAGIC |------|---------|---------|
# MAGIC | `sql_query_tool` | Table/schema questions | Query metadata and schemas |
# MAGIC | `doc_retrieval_tool` | Documentation questions | Retrieve Confluence/runbook docs |
# MAGIC | `metadata_lookup_tool` | Pipeline/job questions | Look up pipeline metadata |
# MAGIC | `log_retrieval_tool` | Incident/error questions | Search Slack/Jira for incidents |
# MAGIC | `lineage_tool` | Dependency questions | Trace data lineage |

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import json, time, uuid, re
import numpy as np, hashlib
from datetime import datetime
import pandas as pd
from pyspark.sql.functions import *

CATALOG = "insight_engine"
spark.sql(f"USE CATALOG {CATALOG}")

# Pre-load data for tools
doc_emb_pdf = spark.table(f"{CATALOG}.gold.document_embeddings").toPandas()
meta_pdf = spark.table(f"{CATALOG}.silver.enriched_metadata").toPandas()
raw_meta = spark.table(f"{CATALOG}.bronze.raw_metadata").toPandas()
jira_pdf = spark.table(f"{CATALOG}.bronze.raw_jira_tickets").toPandas()
slack_pdf = spark.table(f"{CATALOG}.bronze.raw_slack_messages").toPandas()
kg_pdf = spark.table(f"{CATALOG}.gold.knowledge_graph").toPandas()

EMBEDDING_DIM = len(doc_emb_pdf["embedding"].iloc[0])
embeddings = np.array(doc_emb_pdf["embedding"].tolist()).astype("float32")
emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
emb_normalized = embeddings / np.clip(emb_norms, 1e-10, None)

def embed(text):
    h = hashlib.sha256(text.encode()).hexdigest()
    rng = np.random.RandomState(int(h[:8], 16))
    e = rng.randn(EMBEDDING_DIM).astype(float)
    return (e / np.linalg.norm(e)).reshape(1, -1).astype("float32")

print("✅ Agent data loaded")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Tool Definitions

# COMMAND ----------

# ── Tool 1: SQL Query Tool ──────────────────────────────────────
def sql_query_tool(query: str) -> dict:
    """Look up table schemas, column definitions, and metadata."""
    start = time.time()
    
    # Search metadata for matching entities
    query_lower = query.lower()
    matches = raw_meta[
        raw_meta["entity_name"].str.lower().str.contains(
            "|".join(query_lower.split()[:3]), na=False, regex=True
        ) | raw_meta["description"].str.lower().str.contains(
            "|".join(query_lower.split()[:3]), na=False, regex=True
        )
    ].head(5)
    
    results = []
    for _, row in matches.iterrows():
        schema = None
        if row.get("schema_json"):
            try: schema = json.loads(row["schema_json"])
            except: pass
        results.append({
            "entity": row["entity_name"],
            "type": row["source_type"],
            "description": row.get("description", ""),
            "schema": schema,
            "owner": row.get("owner", ""),
            "sla_minutes": row.get("sla_minutes"),
        })
    
    return {"tool": "sql_query", "results": results, "latency_ms": round((time.time()-start)*1000, 1)}


# ── Tool 2: Document Retrieval Tool ───────────────────────────
def doc_retrieval_tool(query: str) -> dict:
    """Retrieve relevant documentation chunks using vector search."""
    start = time.time()
    query_emb = embed(query)
    sims = np.dot(emb_normalized, query_emb.T).flatten()
    top_idx = np.argsort(sims)[::-1][:5]
    
    results = []
    for idx in top_idx:
        row = doc_emb_pdf.iloc[idx]
        results.append({
            "title": row["title"],
            "source": row["source_system"],
            "text": row["chunk_text"][:400],
            "score": float(sims[idx]),
        })
    
    return {"tool": "doc_retrieval", "results": results, "latency_ms": round((time.time()-start)*1000, 1)}


# ── Tool 3: Metadata Lookup Tool ──────────────────────────────
def metadata_lookup_tool(query: str) -> dict:
    """Look up pipeline/job metadata including schedules and SLAs."""
    start = time.time()
    
    matches = meta_pdf[
        meta_pdf["entity_name"].str.lower().str.contains(
            "|".join(query.lower().split()[:3]), na=False, regex=True
        )
    ].head(5)
    
    results = []
    for _, row in matches.iterrows():
        results.append({
            "entity": row["entity_name"],
            "type": row["source_type"],
            "owner": row.get("owner", ""),
            "sla_minutes": row.get("sla_minutes"),
            "health": row.get("health_status", ""),
            "freshness_hours": round(row.get("freshness_hours", 0), 1),
            "lineage": row.get("lineage_summary", ""),
        })
    
    return {"tool": "metadata_lookup", "results": results, "latency_ms": round((time.time()-start)*1000, 1)}


# ── Tool 4: Log Retrieval Tool ────────────────────────────────
def log_retrieval_tool(query: str) -> dict:
    """Search Slack messages and Jira tickets for incident/error context."""
    start = time.time()
    query_terms = query.lower().split()
    
    # Search Slack
    slack_matches = slack_pdf[
        slack_pdf["content"].str.lower().str.contains(
            "|".join(query_terms[:3]), na=False, regex=True
        )
    ].head(5)
    
    # Search Jira
    jira_matches = jira_pdf[
        jira_pdf["description"].str.lower().str.contains(
            "|".join(query_terms[:3]), na=False, regex=True
        ) | jira_pdf["summary"].str.lower().str.contains(
            "|".join(query_terms[:3]), na=False, regex=True
        )
    ].head(5)
    
    results = {
        "slack_messages": [{"channel": r["channel_name"], "user": r["user_name"],
                            "content": r["content"][:200]} for _, r in slack_matches.iterrows()],
        "jira_tickets": [{"ticket": r["ticket_id"], "summary": r["summary"],
                          "status": r["status"], "priority": r.get("priority","")} 
                         for _, r in jira_matches.iterrows()],
    }
    
    return {"tool": "log_retrieval", "results": results, "latency_ms": round((time.time()-start)*1000, 1)}


# ── Tool 5: Pipeline Lineage Tool ─────────────────────────────
def lineage_tool(query: str) -> dict:
    """Trace data lineage for a table or pipeline."""
    start = time.time()
    query_lower = query.lower()
    
    # Search knowledge graph
    matches = kg_pdf[
        kg_pdf["source_entity"].str.lower().str.contains("|".join(query_lower.split()[:3]), na=False, regex=True) |
        kg_pdf["target_entity"].str.lower().str.contains("|".join(query_lower.split()[:3]), na=False, regex=True)
    ].head(10)
    
    edges = [{"from": r["source_entity"], "to": r["target_entity"],
              "relationship": r["relationship"], "confidence": r.get("confidence", 0)}
             for _, r in matches.iterrows()]
    
    return {"tool": "lineage", "results": edges, "latency_ms": round((time.time()-start)*1000, 1)}

TOOLS = {
    "sql_query": sql_query_tool,
    "doc_retrieval": doc_retrieval_tool,
    "metadata_lookup": metadata_lookup_tool,
    "log_retrieval": log_retrieval_tool,
    "lineage": lineage_tool,
}

print("✅ 5 agent tools registered")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Intent Classification & Tool Router

# COMMAND ----------

# ── Intent classifier (rule-based + keyword) ──────────────────
def classify_intent(query: str) -> list:
    """Classify query intent to select appropriate tools."""
    query_lower = query.lower()
    tools_to_use = []
    
    # Schema / table questions → sql_query
    if any(w in query_lower for w in ["schema", "column", "table", "type", "definition"]):
        tools_to_use.append("sql_query")
    
    # Documentation questions → doc_retrieval
    if any(w in query_lower for w in ["documentation", "doc", "how to", "guide", "runbook", "onboarding"]):
        tools_to_use.append("doc_retrieval")
    
    # Pipeline / job / SLA questions → metadata_lookup
    if any(w in query_lower for w in ["pipeline", "job", "sla", "schedule", "owner", "health"]):
        tools_to_use.append("metadata_lookup")
    
    # Incident / error questions → log_retrieval
    if any(w in query_lower for w in ["incident", "error", "fail", "issue", "alert", "outage"]):
        tools_to_use.append("log_retrieval")
    
    # Lineage questions → lineage
    if any(w in query_lower for w in ["lineage", "depend", "upstream", "downstream", "generates"]):
        tools_to_use.append("lineage")
    
    # Default: try doc_retrieval
    if not tools_to_use:
        tools_to_use.append("doc_retrieval")
    
    return tools_to_use

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Agent Orchestrator

# COMMAND ----------

# ── Agent orchestrator ─────────────────────────────────────────
def agent_execute(query: str, session_id: str = None) -> dict:
    """Execute the AI agent: classify → route → execute tools → synthesize."""
    start = time.time()
    session_id = session_id or str(uuid.uuid4())[:12]
    
    # Step 1: Classify intent
    selected_tools = classify_intent(query)
    
    # Step 2: Execute tools
    tool_results = {}
    tool_usage_logs = []
    
    for tool_name in selected_tools:
        tool_start = time.time()
        tool_fn = TOOLS[tool_name]
        result = tool_fn(query)
        tool_time = (time.time() - tool_start) * 1000
        
        tool_results[tool_name] = result
        tool_usage_logs.append({
            "usage_id": str(uuid.uuid4())[:12],
            "session_id": session_id,
            "tool_name": tool_name,
            "input_summary": query[:100],
            "output_summary": json.dumps(result.get("results", []))[:200],
            "execution_ms": round(tool_time, 1),
            "success": True,
        })
    
    # Step 3: Synthesize response
    response = synthesize_response(query, tool_results)
    
    total_ms = (time.time() - start) * 1000
    
    # Log tool usage
    if tool_usage_logs:
        usage_df = spark.createDataFrame(pd.DataFrame(tool_usage_logs))
        usage_df = usage_df.withColumn("_logged_at", current_timestamp())
        usage_df.write.format("delta").mode("append").saveAsTable(f"{CATALOG}.monitoring.agent_tool_usage")
    
    return {
        "query": query,
        "response": response,
        "tools_used": selected_tools,
        "tool_results": {k: v.get("results") for k, v in tool_results.items()},
        "session_id": session_id,
        "total_ms": round(total_ms, 1),
    }


def synthesize_response(query, tool_results):
    """Synthesize a unified response from multiple tool outputs."""
    parts = [f"**Query:** {query}\n"]
    
    for tool_name, result in tool_results.items():
        data = result.get("results", [])
        
        if tool_name == "sql_query" and data:
            parts.append("**Schema Information:**")
            for entity in data[:3]:
                parts.append(f"\n*{entity['entity']}* ({entity['type']})")
                if entity.get("schema"):
                    for col in entity["schema"].get("columns", [])[:8]:
                        parts.append(f"  - `{col['name']}`: {col['type']}")
        
        elif tool_name == "doc_retrieval" and data:
            parts.append("\n**Relevant Documentation:**")
            for doc in data[:3]:
                parts.append(f"\n*[{doc['title']}]* (score: {doc['score']:.3f})")
                parts.append(f"  {doc['text'][:200]}...")
        
        elif tool_name == "metadata_lookup" and data:
            parts.append("\n**Metadata:**")
            for meta in data[:3]:
                parts.append(f"\n*{meta['entity']}* — Owner: {meta['owner']}, "
                           f"SLA: {meta.get('sla_minutes','N/A')}min, Health: {meta.get('health','')}")
        
        elif tool_name == "log_retrieval" and isinstance(data, dict):
            if data.get("slack_messages"):
                parts.append("\n**Related Slack Messages:**")
                for msg in data["slack_messages"][:3]:
                    parts.append(f"  #{msg['channel']} @{msg['user']}: {msg['content'][:100]}")
            if data.get("jira_tickets"):
                parts.append("\n**Related Jira Tickets:**")
                for t in data["jira_tickets"][:3]:
                    parts.append(f"  [{t['ticket']}] {t['summary']} ({t['status']})")
        
        elif tool_name == "lineage" and data:
            parts.append("\n**Lineage:**")
            for edge in data[:5]:
                parts.append(f"  {edge['from']} →({edge['relationship']})→ {edge['to']}")
    
    return "\n".join(parts)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Test Agent

# COMMAND ----------

# ── Test agent with various queries ────────────────────────────
test_queries = [
    "Show the schema for analytics.gold.driver_earnings",
    "Where is the documentation for the payments ingestion pipeline?",
    "What is the SLA for the ride events pipeline?",
    "Were there any recent incidents with the payments pipeline?",
    "What are the upstream dependencies of the driver_earnings table?",
]

for q in test_queries:
    print(f"\n{'='*70}")
    result = agent_execute(q)
    print(f"🤖 Tools: {result['tools_used']}")
    print(f"📝 Response:\n{result['response'][:500]}")
    print(f"⏱️  {result['total_ms']:.0f}ms")