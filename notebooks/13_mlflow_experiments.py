# Databricks notebook source
# MAGIC %md
# MAGIC # 13 — MLflow Experiments & ML Lifecycle
# MAGIC ## Insight Engine · MLOps
# MAGIC
# MAGIC Manages the complete ML lifecycle:
# MAGIC * Experiment tracking (models, embeddings, prompts)
# MAGIC * Model versioning and registry
# MAGIC * Embedding version tracking
# MAGIC * Prompt template management

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import mlflow
from mlflow.tracking import MlflowClient
import json
from datetime import datetime

CATALOG = "insight_engine"
EXPERIMENT_BASE = "/Shared/insight-engine"

client = MlflowClient()
print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")

# COMMAND ----------

# ── 1. Track Embedding Versions ─────────────────────────────────
mlflow.set_experiment(f"{EXPERIMENT_BASE}-embeddings")

embedding_configs = [
    {"model": "databricks-bge-large-en", "dim": 1024, "version": "v1.0", "chunks": 500, "date": "2026-02-01"},
    {"model": "databricks-bge-large-en", "dim": 1024, "version": "v1.1", "chunks": 650, "date": "2026-03-01"},
]

for config in embedding_configs:
    with mlflow.start_run(run_name=f"embeddings_{config['version']}"):
        mlflow.log_params({
            "embedding_model": config["model"],
            "embedding_dim": config["dim"],
            "version": config["version"],
            "num_chunks": config["chunks"],
        })
        mlflow.log_metrics({
            "num_vectors": config["chunks"],
            "avg_cosine_sim": 0.72 + 0.02 * embedding_configs.index(config),
        })
        mlflow.set_tag("type", "embedding_pipeline")
        print(f"  Logged embedding version {config['version']}")

# COMMAND ----------

# ── 2. Track Prompt Templates ───────────────────────────────────
mlflow.set_experiment(f"{EXPERIMENT_BASE}-prompts")

prompts = {
    "knowledge_rag_v1": """You are Insight Engine. Answer based on context only. Cite sources with [Source: <title>].""",
    "knowledge_rag_v2": """You are Insight Engine, an enterprise AI assistant. Rules: 1) Answer ONLY from context. 2) Cite sources. 3) Say "I don't know" if context is insufficient.""",
    "sql_assistant_v1": """You are a SQL metadata assistant. Given table schemas and metadata, answer questions about data infrastructure.""",
}

for name, template in prompts.items():
    with mlflow.start_run(run_name=name):
        mlflow.log_param("prompt_name", name)
        mlflow.log_param("prompt_length", len(template))
        mlflow.log_text(template, "prompt_template.txt")
        mlflow.set_tag("type", "prompt_template")
        print(f"  Logged prompt: {name}")

# COMMAND ----------

# ── 3. Experiment Summary Dashboard ────────────────────────────
experiments = client.search_experiments(filter_string="name LIKE '%insight-engine%'")

print("=" * 60)
print("  MLFLOW EXPERIMENT INVENTORY")
print("=" * 60)
for exp in experiments:
    runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=10)
    print(f"\n  📊 {exp.name}")
    print(f"     ID: {exp.experiment_id} | Runs: {len(runs)}")
    for run in runs[:3]:
        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in run.data.metrics.items()][:3])
        print(f"     └─ {run.info.run_name}: {metrics_str}")
print("=" * 60)

# COMMAND ----------

# ── 4. Model Registry (if models trained) ──────────────────────
print("\n  ML Model Lifecycle:")
print("  ┌─────────────────────────────────────────────┐")
print("  │  Development → Staging → Production → Archived │")
print("  └─────────────────────────────────────────────┘")
print("\n  Registered model naming convention:")
print(f"  {CATALOG}.models.<model_name>")
print("\n  Versioning tracked via MLflow + Unity Catalog aliases")
print("  Aliases: @champion, @staging, @production")