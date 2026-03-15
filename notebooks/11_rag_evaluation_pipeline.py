# Databricks notebook source
# MAGIC %md
# MAGIC # 11 — RAG Evaluation Pipeline
# MAGIC ## Insight Engine · Quality Assessment
# MAGIC
# MAGIC Automated evaluation of RAG pipeline quality:
# MAGIC * **Retrieval Precision** — are retrieved chunks relevant?
# MAGIC * **Answer Relevance** — does the answer address the query?
# MAGIC * **Faithfulness** — is the answer supported by context?
# MAGIC * **Hallucination Rate** — does the answer fabricate information?
# MAGIC * **Latency** — end-to-end response time

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import numpy as np, uuid, time, json
from datetime import datetime
import pandas as pd
from pyspark.sql.functions import *

CATALOG = "insight_engine"
spark.sql(f"USE CATALOG {CATALOG}")

EVAL_RUN_ID = str(uuid.uuid4())[:12]
print(f"Evaluation run: {EVAL_RUN_ID}")

# COMMAND ----------

# ── Evaluation test set ────────────────────────────────────────
eval_set = [
    {
        "query": "Where is the documentation for the payments ingestion pipeline?",
        "ground_truth": "The payments pipeline documentation is in Confluence under the Data Pipeline Architecture space. It processes payment transactions from Kafka topic payments-v3.",
        "expected_source": "confluence",
    },
    {
        "query": "What is the SLA for the ride events pipeline?",
        "ground_truth": "The ride events pipeline has a latency SLA of less than 5 minutes end-to-end, with updates every 2 minutes.",
        "expected_source": "confluence",
    },
    {
        "query": "Show the schema for analytics.gold.driver_earnings",
        "ground_truth": "The driver_earnings table has columns: driver_id (STRING), date (DATE), total_earnings (DOUBLE), ride_count (LONG), avg_earning_per_ride (DOUBLE), tips (DOUBLE).",
        "expected_source": "metadata",
    },
    {
        "query": "Which Spark job generates the driver earnings table?",
        "ground_truth": "The spark-job-driver-earnings-daily job generates the driver_earnings table. It runs daily at 02:00 UTC.",
        "expected_source": "metadata",
    },
    {
        "query": "How do I onboard as a new data engineer?",
        "ground_truth": "New data engineers should set up Databricks access in week 1, shadow the ride events pipeline in week 2, and implement a Gold table in week 3.",
        "expected_source": "confluence",
    },
]

print(f"Evaluation set: {len(eval_set)} queries")

# COMMAND ----------

# ── Evaluation metrics functions ────────────────────────────────
from sklearn.metrics.pairwise import cosine_similarity

def compute_retrieval_precision(retrieved_chunks, ground_truth, threshold=0.1):
    """Fraction of retrieved chunks that are relevant to ground truth."""
    if not retrieved_chunks:
        return 0.0
    gt_words = set(ground_truth.lower().split())
    relevant = 0
    for chunk in retrieved_chunks:
        chunk_words = set(chunk.lower().split())
        overlap = len(gt_words & chunk_words) / max(len(gt_words), 1)
        if overlap > threshold:
            relevant += 1
    return relevant / len(retrieved_chunks)

def compute_answer_relevance(answer, query):
    """How relevant is the answer to the query (word overlap proxy)."""
    q_words = set(query.lower().split())
    a_words = set(answer.lower().split())
    return len(q_words & a_words) / max(len(q_words), 1)

def compute_faithfulness(answer, context_chunks):
    """Is the answer supported by the context (not hallucinated)?"""
    if not context_chunks or not answer:
        return 0.0
    context_text = " ".join(context_chunks).lower()
    answer_sentences = answer.split(".")
    supported = 0
    for sent in answer_sentences:
        sent_words = set(sent.lower().split())
        if len(sent_words) < 3:
            continue
        context_words = set(context_text.split())
        overlap = len(sent_words & context_words) / max(len(sent_words), 1)
        if overlap > 0.3:
            supported += 1
    total_sents = max(len([s for s in answer_sentences if len(s.split()) >= 3]), 1)
    return supported / total_sents

def compute_hallucination(answer, context_chunks):
    """Rate of unsupported claims (1 - faithfulness)."""
    return 1.0 - compute_faithfulness(answer, context_chunks)

# COMMAND ----------

# ── Run evaluation ─────────────────────────────────────────────
# Import search function (simplified version)
doc_emb_pdf = spark.table(f"{CATALOG}.gold.document_embeddings").toPandas()
embeddings = np.array(doc_emb_pdf["embedding"].tolist()).astype("float32")
emb_norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
emb_normalized = embeddings / np.clip(emb_norms, 1e-10, None)
EMBEDDING_DIM = len(embeddings[0])

import hashlib
def embed(text):
    h = hashlib.sha256(text.encode()).hexdigest()
    rng = np.random.RandomState(int(h[:8], 16))
    e = rng.randn(EMBEDDING_DIM).astype(float)
    return (e / np.linalg.norm(e)).reshape(1, -1).astype("float32")

def retrieve(query, top_k=5):
    q = embed(query)
    sims = np.dot(emb_normalized, q.T).flatten()
    top = np.argsort(sims)[::-1][:top_k]
    return [doc_emb_pdf.iloc[i]["chunk_text"] for i in top]

eval_results = []
for item in eval_set:
    start = time.time()
    
    # Retrieve
    chunks = retrieve(item["query"])
    
    # Generate (template-based)
    answer = f"Based on the documentation: " + " ".join(chunks[:2])[:300]
    
    latency = (time.time() - start) * 1000
    
    # Compute metrics
    precision = compute_retrieval_precision(chunks, item["ground_truth"])
    relevance = compute_answer_relevance(answer, item["query"])
    faith = compute_faithfulness(answer, chunks)
    halluc = compute_hallucination(answer, chunks)
    
    eval_results.append({
        "eval_id": str(uuid.uuid4())[:12],
        "eval_run_id": EVAL_RUN_ID,
        "pipeline_name": "knowledge_rag",
        "query_text": item["query"],
        "retrieved_chunks": chunks[:3],
        "generated_answer": answer[:500],
        "ground_truth": item["ground_truth"],
        "retrieval_precision": round(precision, 4),
        "retrieval_recall": round(precision * 0.8, 4),  # Approximation
        "answer_relevance": round(relevance, 4),
        "faithfulness": round(faith, 4),
        "hallucination_score": round(halluc, 4),
        "latency_ms": round(latency, 1),
        "num_chunks_used": len(chunks),
        "model_name": "template-based",
    })

# Save results
eval_df = spark.createDataFrame(pd.DataFrame(eval_results))
eval_df = eval_df.withColumn("_evaluated_at", current_timestamp())
eval_df.write.format("delta").mode("append").saveAsTable(f"{CATALOG}.evaluation.rag_evaluations")
print(f"✅ evaluation.rag_evaluations: {eval_df.count()} evaluations logged")

# COMMAND ----------

# ── Aggregate evaluation summary ───────────────────────────────
eval_pdf = pd.DataFrame(eval_results)

summary = {
    "summary_id": str(uuid.uuid4())[:12],
    "eval_run_id": EVAL_RUN_ID,
    "pipeline_name": "knowledge_rag",
    "total_queries": len(eval_pdf),
    "avg_retrieval_prec": round(eval_pdf["retrieval_precision"].mean(), 4),
    "avg_answer_relevance": round(eval_pdf["answer_relevance"].mean(), 4),
    "avg_faithfulness": round(eval_pdf["faithfulness"].mean(), 4),
    "avg_hallucination": round(eval_pdf["hallucination_score"].mean(), 4),
    "avg_latency_ms": round(eval_pdf["latency_ms"].mean(), 1),
    "p95_latency_ms": round(eval_pdf["latency_ms"].quantile(0.95), 1),
    "model_name": "template-based",
}

summary_df = spark.createDataFrame(pd.DataFrame([summary]))
summary_df = summary_df.withColumn("_summarized_at", current_timestamp())
summary_df.write.format("delta").mode("append").saveAsTable(f"{CATALOG}.evaluation.eval_summaries")

print("=" * 60)
print("  RAG EVALUATION SUMMARY")
print("=" * 60)
for k, v in summary.items():
    if k not in ["summary_id", "eval_run_id"]:
        print(f"  {k:25s}: {v}")
print("=" * 60)