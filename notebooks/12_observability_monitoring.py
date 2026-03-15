# Databricks notebook source
# MAGIC %md
# MAGIC # 12 — Observability & Monitoring
# MAGIC ## Insight Engine · Production Monitoring
# MAGIC
# MAGIC Monitors platform health across all components:
# MAGIC * RAG latency & throughput
# MAGIC * Vector search performance
# MAGIC * Agent tool usage analytics
# MAGIC * Query success/failure rates
# MAGIC * Error log analysis

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import numpy as np, uuid
from datetime import datetime, timedelta
import pandas as pd
import matplotlib.pyplot as plt
from pyspark.sql.functions import *

CATALOG = "insight_engine"
spark.sql(f"USE CATALOG {CATALOG}")

# COMMAND ----------

# ── Generate simulated system metrics ──────────────────────────
np.random.seed(42)
N = 2000

metrics = []
components = ["retrieval", "generation", "agent", "embedding", "vector_search"]
metric_names = {
    "retrieval": ["rag_latency_ms", "retrieval_precision", "chunks_retrieved"],
    "generation": ["generation_latency_ms", "token_count", "prompt_length"],
    "agent": ["tool_selection_ms", "total_agent_ms"],
    "embedding": ["embedding_latency_ms", "batch_size"],
    "vector_search": ["search_latency_ms", "index_size", "recall_at_k"],
}

for _ in range(N):
    comp = np.random.choice(components)
    metric = np.random.choice(metric_names[comp])
    
    base_val = {"rag_latency_ms": 250, "retrieval_precision": 0.7, "chunks_retrieved": 5,
                "generation_latency_ms": 800, "token_count": 500, "prompt_length": 2000,
                "tool_selection_ms": 15, "total_agent_ms": 1200, "embedding_latency_ms": 50,
                "batch_size": 32, "search_latency_ms": 30, "index_size": 5000, "recall_at_k": 0.85}
    
    value = base_val.get(metric, 100) * (1 + np.random.normal(0, 0.2))
    
    metrics.append({
        "metric_id": str(uuid.uuid4())[:12],
        "metric_name": metric,
        "metric_value": round(max(0, value), 2),
        "pipeline_name": np.random.choice(["knowledge_rag", "sql_rag", "pipeline_rag", "incident_rag"]),
        "component": comp,
        "_recorded_at": datetime.now() - timedelta(hours=np.random.randint(0, 168)),
    })

metrics_df = spark.createDataFrame(pd.DataFrame(metrics))
metrics_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.monitoring.system_metrics")
print(f"✅ monitoring.system_metrics: {metrics_df.count()} records")

# COMMAND ----------

# ── Dashboard 1: Latency Distribution ──────────────────────────
m_pdf = pd.DataFrame(metrics)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

latency_metrics = ["rag_latency_ms", "generation_latency_ms", "search_latency_ms",
                   "embedding_latency_ms", "tool_selection_ms", "total_agent_ms"]

for ax, metric in zip(axes.flat, latency_metrics):
    data = m_pdf[m_pdf["metric_name"] == metric]["metric_value"]
    if len(data) > 0:
        ax.hist(data, bins=30, color="#3498db", edgecolor="black", alpha=0.7)
        ax.axvline(x=data.median(), color="red", linestyle="--", label=f"p50: {data.median():.0f}")
        ax.axvline(x=data.quantile(0.95), color="orange", linestyle="--", label=f"p95: {data.quantile(0.95):.0f}")
        ax.set_title(metric)
        ax.legend(fontsize=8)

plt.suptitle("Insight Engine — Latency Distributions", fontsize=14)
plt.tight_layout()
plt.savefig("/tmp/ie_latency_dist.png", dpi=150, bbox_inches="tight")
plt.show()

# COMMAND ----------

# ── Dashboard 2: Tool Usage Analytics ──────────────────────────
tool_usage = spark.table(f"{CATALOG}.monitoring.agent_tool_usage").toPandas()

if len(tool_usage) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Tool frequency
    tool_counts = tool_usage["tool_name"].value_counts()
    axes[0].bar(tool_counts.index, tool_counts.values, color=["#3498db","#2ecc71","#e74c3c","#f39c12","#9b59b6"])
    axes[0].set_title("Tool Usage Frequency")
    axes[0].tick_params(axis="x", rotation=45)
    
    # Tool latency
    tool_latency = tool_usage.groupby("tool_name")["execution_ms"].median()
    axes[1].barh(tool_latency.index, tool_latency.values, color="#3498db")
    axes[1].set_title("Median Tool Latency (ms)")
    
    # Success rate
    success_rate = tool_usage.groupby("tool_name")["success"].mean() * 100
    axes[2].barh(success_rate.index, success_rate.values, color="#2ecc71")
    axes[2].set_title("Tool Success Rate (%)")
    axes[2].set_xlim(0, 105)
    
    plt.tight_layout()
    plt.savefig("/tmp/ie_tool_usage.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print("No tool usage data yet. Run notebook 08 first.")

# COMMAND ----------

# ── Dashboard 3: Query Success & Volume ────────────────────────
query_logs = spark.table(f"{CATALOG}.monitoring.query_logs").toPandas()

if len(query_logs) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Success rate
    success_rate = query_logs["success"].mean() * 100
    axes[0].pie([success_rate, 100-success_rate], labels=["Success","Failed"],
               autopct="%1.1f%%", colors=["#2ecc71","#e74c3c"], startangle=90)
    axes[0].set_title(f"Query Success Rate ({len(query_logs)} queries)")
    
    # Pipeline distribution
    pipeline_counts = query_logs["pipeline_used"].value_counts()
    axes[1].bar(pipeline_counts.index, pipeline_counts.values, color="#3498db")
    axes[1].set_title("Queries by Pipeline")
    axes[1].tick_params(axis="x", rotation=45)
    
    plt.tight_layout()
    plt.savefig("/tmp/ie_query_success.png", dpi=150, bbox_inches="tight")
    plt.show()

print("\n" + "="*60)
print("  MONITORING HEALTH CHECK")
print("="*60)
print(f"  System metrics:    {spark.table(f'{CATALOG}.monitoring.system_metrics').count()} records")
print(f"  Query logs:        {spark.table(f'{CATALOG}.monitoring.query_logs').count()} queries")
print(f"  Tool usage logs:   {spark.table(f'{CATALOG}.monitoring.agent_tool_usage').count()} invocations")
print("="*60)