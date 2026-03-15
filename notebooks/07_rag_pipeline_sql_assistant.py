# Databricks notebook source
# MAGIC %md
# MAGIC # 07 — RAG Pipeline: SQL & Metadata Assistant
# MAGIC ## Insight Engine · Specialized RAG for Data Infrastructure
# MAGIC
# MAGIC A specialized RAG pipeline that answers questions about:
# MAGIC * Table schemas and column definitions
# MAGIC * Pipeline lineage and dependencies
# MAGIC * Job schedules and SLAs
# MAGIC * Data quality and health status

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import numpy as np, hashlib, json, time, uuid
from datetime import datetime
import pandas as pd
from pyspark.sql.functions import *

CATALOG = "insight_engine"
spark.sql(f"USE CATALOG {CATALOG}")

# Load metadata embeddings
meta_pdf = spark.table(f"{CATALOG}.gold.metadata_embeddings").toPandas()
meta_embs = np.array(meta_pdf["embedding"].tolist()).astype("float32")
meta_norms = np.linalg.norm(meta_embs, axis=1, keepdims=True)
meta_embs_norm = meta_embs / np.clip(meta_norms, 1e-10, None)

# Load enriched metadata for detailed answers
enriched = spark.table(f"{CATALOG}.silver.enriched_metadata").toPandas()
raw_meta = spark.table(f"{CATALOG}.bronze.raw_metadata").toPandas()

EMBEDDING_DIM = len(meta_embs[0])
def embed(text):
    h = hashlib.sha256(text.encode()).hexdigest()
    rng = np.random.RandomState(int(h[:8], 16))
    e = rng.randn(EMBEDDING_DIM).astype(float)
    return (e / np.linalg.norm(e)).reshape(1, -1).astype("float32")

print(f"✅ Loaded {len(meta_pdf)} metadata entities")

# COMMAND ----------

# ── SQL/Metadata retrieval function ────────────────────────────
def retrieve_metadata(query, top_k=5):
    """Retrieve relevant metadata entities."""
    query_emb = embed(query)
    sims = np.dot(meta_embs_norm, query_emb.T).flatten()
    top_idx = np.argsort(sims)[::-1][:top_k]
    
    results = []
    for idx in top_idx:
        entity = meta_pdf.iloc[idx]
        # Enrich with full metadata
        full_meta = raw_meta[raw_meta["metadata_id"] == entity["metadata_id"]]
        schema_info = None
        if len(full_meta) > 0:
            schema_json = full_meta.iloc[0].get("schema_json")
            if schema_json:
                try:
                    schema_info = json.loads(schema_json)
                except:
                    pass
        
        results.append({
            "entity_name": entity["entity_name"],
            "source_type": entity["source_type"],
            "description": entity["description_text"],
            "schema": schema_info,
            "score": float(sims[idx]),
            "metadata_id": entity["metadata_id"],
        })
    return results

def sql_metadata_rag(query, top_k=5):
    """RAG pipeline specialized for SQL/metadata questions."""
    start = time.time()
    
    # Retrieve relevant metadata
    context = retrieve_metadata(query, top_k)
    
    # Build structured response
    context_parts = []
    for i, meta in enumerate(context):
        part = f"Entity: {meta['entity_name']} (type: {meta['source_type']})\n"
        part += f"Description: {meta['description']}\n"
        if meta["schema"]:
            part += "Schema:\n"
            for col in meta["schema"].get("columns", [])[:10]:
                part += f"  - {col['name']}: {col['type']}\n"
        context_parts.append(part)
    
    context_text = "\n---\n".join(context_parts)
    
    # Generate answer (template-based fallback)
    answer = f"Based on the metadata search for '{query}':\n\n"
    for meta in context[:3]:
        answer += f"**{meta['entity_name']}** ({meta['source_type']})\n"
        answer += f"{meta['description'][:200]}\n"
        if meta["schema"]:
            answer += "\nSchema columns:\n"
            for col in meta["schema"].get("columns", [])[:8]:
                answer += f"  | `{col['name']}` | {col['type']} |\n"
        answer += "\n"
    
    answer += "\n**Sources:** " + ", ".join([f"[{m['entity_name']}]" for m in context[:3]])
    
    total_ms = (time.time() - start) * 1000
    
    return {
        "query": query,
        "answer": answer,
        "entities": context,
        "metrics": {"total_time_ms": round(total_ms, 1), "num_entities": len(context)},
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test SQL/Metadata Assistant

# COMMAND ----------

# ── Test queries ───────────────────────────────────────────────
sql_queries = [
    "Show the schema for analytics.gold.driver_earnings",
    "What is the SLA for the ride events pipeline?",
    "Which tables does the payments pipeline write to?",
    "What Spark job generates ride_metrics?",
    "What are the demand features used for ML?",
]

for q in sql_queries:
    print(f"\n{'='*60}")
    print(f"🔍 {q}")
    print(f"{'='*60}")
    result = sql_metadata_rag(q)
    print(result["answer"][:400])
    print(f"⏱️  {result['metrics']['total_time_ms']:.0f}ms | {result['metrics']['num_entities']} entities")