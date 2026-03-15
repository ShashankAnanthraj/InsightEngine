# Databricks notebook source
# MAGIC %md
# MAGIC # 10 — Feature Engineering Pipeline
# MAGIC ## Insight Engine · Feature Store
# MAGIC
# MAGIC Computes features for ML models and retrieval optimization:
# MAGIC * **Document importance score** — PageRank-style importance
# MAGIC * **Document freshness score** — time-decay freshness
# MAGIC * **Semantic similarity features** — inter-document similarity
# MAGIC * **Query features** — intent signals and entity detection

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import numpy as np, hashlib, uuid
from datetime import datetime
import pandas as pd
from pyspark.sql.functions import *

CATALOG = "insight_engine"
spark.sql(f"USE CATALOG {CATALOG}")

# COMMAND ----------

# ── Document features ──────────────────────────────────────────
docs_pdf = spark.table(f"{CATALOG}.silver.documents").toPandas()
chunks_pdf = spark.table(f"{CATALOG}.silver.document_chunks").toPandas()
kg_pdf = spark.table(f"{CATALOG}.gold.knowledge_graph").toPandas()

features = []
for _, doc in docs_pdf.iterrows():
    doc_id = doc["doc_id"]
    
    # Reference count (from knowledge graph)
    ref_count = len(kg_pdf[kg_pdf["target_entity"] == doc_id]) + len(kg_pdf[kg_pdf["source_entity"] == doc_id])
    
    # Freshness score (exponential decay, half-life = 90 days)
    if doc["updated_at"]:
        days_since = (datetime.now() - doc["updated_at"]).total_seconds() / 86400
        freshness = np.exp(-0.693 * days_since / 90)
    else:
        freshness = 0.1
    
    # Chunk count
    doc_chunks = chunks_pdf[chunks_pdf["doc_id"] == doc_id]
    n_chunks = len(doc_chunks)
    
    # Importance score (simplified PageRank proxy)
    importance = (ref_count * 0.4 + freshness * 0.3 + min(doc["word_count"], 5000) / 5000 * 0.3)
    
    doc_type_map = {"runbook": 0, "architecture": 1, "api_docs": 2, "onboarding": 3, "pipeline_docs": 4, "general": 5}
    access_map = {"public": 0, "internal": 1, "restricted": 2}
    
    features.append({
        "doc_id": doc_id,
        "importance_score": round(importance, 4),
        "freshness_score": round(freshness, 4),
        "reference_count": ref_count,
        "view_count": np.random.randint(10, 500),  # Simulated
        "word_count": doc["word_count"],
        "avg_chunk_similarity": round(np.random.uniform(0.3, 0.8), 4),  # Would compute from embeddings
        "doc_type_encoded": doc_type_map.get(doc.get("doc_type", "general"), 5),
        "access_level_encoded": access_map.get(doc.get("access_level", "internal"), 1),
    })

features_df = spark.createDataFrame(pd.DataFrame(features))
features_df = features_df.withColumn("_computed_at", current_timestamp())
features_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.features.document_features")
print(f"✅ features.document_features: {features_df.count()} documents")

# COMMAND ----------

# ── Query features ──────────────────────────────────────────────
import re

sample_queries = [
    "Where is the documentation for the payments pipeline?",
    "Show the schema for analytics.gold.driver_earnings",
    "What is the SLA for ride events?",
    "Recent incidents with data quality",
    "How to onboard as a new engineer?",
    "Upstream dependencies of driver_earnings",
    "Kafka consumer lag troubleshooting",
] * 5

query_features = []
for q in sample_queries:
    # Entity mentions
    table_refs = re.findall(r'\b(?:analytics|ml)\.\w+\.\w+\b', q)
    code_refs = bool(re.search(r'`[^`]+`|\bspark\b|\bsql\b|\bpython\b', q.lower()))
    
    # Intent signals
    intent = "documentation" if any(w in q.lower() for w in ["doc","guide","how"]) else \
             "schema" if any(w in q.lower() for w in ["schema","column","table"]) else \
             "pipeline" if any(w in q.lower() for w in ["pipeline","sla","job"]) else \
             "incident" if any(w in q.lower() for w in ["incident","error","fail"]) else "general"
    
    query_features.append({
        "query_id": str(uuid.uuid4())[:12],
        "query_text": q,
        "intent_label": intent,
        "entity_mentions": table_refs,
        "query_length": len(q.split()),
        "has_table_ref": len(table_refs) > 0,
        "has_code_ref": code_refs,
    })

qf_df = spark.createDataFrame(pd.DataFrame(query_features))
qf_df = qf_df.withColumn("_computed_at", current_timestamp())
qf_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.features.query_features")
print(f"✅ features.query_features: {qf_df.count()} queries")

# COMMAND ----------

# ── Feature summary ────────────────────────────────────────────
print("=" * 60)
print("  FEATURE LAYER SUMMARY")
print("=" * 60)
for t in ["document_features", "query_features", "retrieval_training"]:
    cnt = spark.table(f"{CATALOG}.features.{t}").count()
    print(f"  features.{t:25s} → {cnt:>6,} rows")
print("=" * 60)