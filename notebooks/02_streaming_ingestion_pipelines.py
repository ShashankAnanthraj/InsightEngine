# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Streaming & Batch Ingestion Pipelines
# MAGIC ## Insight Engine · Data Ingestion Layer
# MAGIC
# MAGIC Implements enterprise-grade ingestion using:
# MAGIC * **Auto Loader** for incremental file ingestion
# MAGIC * **Structured Streaming** for real-time message ingestion
# MAGIC * **Batch ingestion** for initial and periodic loads
# MAGIC * **Change Data Capture (CDC)** patterns

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
CATALOG = "insight_engine"
PROJECT_ROOT = "/Workspace/Users/cdpdev@decisionminds.com/Shashank Anantharaju/InsightEngine"
CHECKPOINT_BASE = f"{PROJECT_ROOT}/data/checkpoints"
RAW_DATA_PATH = f"{PROJECT_ROOT}/data/raw"

spark.sql(f"USE CATALOG {CATALOG}")
print(f"Checkpoint base: {CHECKPOINT_BASE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline 1 — Confluence Document Ingestion (Auto Loader)

# COMMAND ----------

# ── Simulate landing zone files for Auto Loader ───────────────
import json, os, uuid
from datetime import datetime

# Write sample JSON files simulating Confluence webhook payloads
landing_path = f"{RAW_DATA_PATH}/confluence_landing"
os.makedirs(landing_path, exist_ok=True)

for i in range(10):
    doc = {
        "doc_id": str(uuid.uuid4())[:12],
        "source_system": "confluence",
        "title": f"Incremental Doc Update {i+1}",
        "content": f"Updated documentation content for iteration {i+1}. Pipeline SLA: {5*(i+1)} minutes.",
        "author": f"user_{i}@company.com",
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "url": f"https://confluence.company.com/pages/{i+1000}",
        "tags": ["auto-ingested", "incremental"],
        "metadata": {"space": "DATA", "version": str(i+1)},
        "access_level": "internal"
    }
    with open(f"{landing_path}/doc_{i:04d}.json", 'w') as f:
        json.dump(doc, f)

print(f"✅ Wrote {10} landing zone files to {landing_path}")

# COMMAND ----------

# ── Auto Loader: Incremental Confluence Ingestion ──────────────
# Uses cloudFiles format for schema evolution and exactly-once ingestion

auto_loader_df = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", f"{CHECKPOINT_BASE}/confluence_schema")
    .option("cloudFiles.inferColumnTypes", "true")
    .option("cloudFiles.schemaHints", "tags ARRAY<STRING>, metadata MAP<STRING,STRING>")
    .load(landing_path)
    .withColumn("_ingested_at", current_timestamp())
    .withColumn("_source_file", input_file_name())
)

# Write as streaming append to a staging table
query = (
    auto_loader_df.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", f"{CHECKPOINT_BASE}/confluence_ingest")
    .trigger(availableNow=True)   # Process all available files, then stop
    .toTable(f"{CATALOG}.bronze.raw_documents")
)

query.awaitTermination()
print(f"✅ Auto Loader ingestion complete. Bronze docs: {spark.table(f'{CATALOG}.bronze.raw_documents').count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline 2 — Slack Message Streaming Ingestion

# COMMAND ----------

# ── Simulate Slack streaming source ────────────────────────────
# In production: Kafka / Event Hubs → Structured Streaming
# Here: Rate source simulating message arrival

slack_landing = f"{RAW_DATA_PATH}/slack_landing"
os.makedirs(slack_landing, exist_ok=True)

import random
channels = ["data-engineering","data-platform-help","ml-engineering","incidents"]

for batch in range(5):
    messages = []
    for j in range(20):
        messages.append({
            "message_id": str(uuid.uuid4())[:12],
            "channel_id": f"C{random.randint(100,999)}",
            "channel_name": random.choice(channels),
            "user_id": f"U{random.randint(1,8):03d}",
            "user_name": random.choice(["alice","bob","charlie","dana","eve"]),
            "content": f"Streaming message batch {batch}, msg {j}: Pipeline update for ride-events.",
            "thread_ts": f"17{random.randint(10000000,99999999)}.{random.randint(100000,999999)}",
            "reactions": [],
            "attachments": [],
            "timestamp": datetime.now().isoformat()
        })
    with open(f"{slack_landing}/batch_{batch:04d}.json", 'w') as f:
        json.dump(messages, f)

print(f"✅ Wrote 5 Slack message batches to {slack_landing}")

# COMMAND ----------

# ── Structured Streaming: Slack Message Ingestion ──────────────
from pyspark.sql.types import *

slack_schema = StructType([
    StructField("message_id", StringType()),
    StructField("channel_id", StringType()),
    StructField("channel_name", StringType()),
    StructField("user_id", StringType()),
    StructField("user_name", StringType()),
    StructField("content", StringType()),
    StructField("thread_ts", StringType()),
    StructField("reactions", ArrayType(StringType())),
    StructField("attachments", ArrayType(StringType())),
    StructField("timestamp", StringType()),
])

slack_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "json")
    .option("cloudFiles.schemaLocation", f"{CHECKPOINT_BASE}/slack_schema")
    .option("multiLine", "true")
    .schema(slack_schema)
    .load(slack_landing)
    .withColumn("timestamp", to_timestamp(col("timestamp")))
    .withColumn("_ingested_at", current_timestamp())
)

slack_query = (
    slack_stream.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", f"{CHECKPOINT_BASE}/slack_ingest")
    .trigger(availableNow=True)
    .toTable(f"{CATALOG}.bronze.raw_slack_messages")
)

slack_query.awaitTermination()
print(f"✅ Slack streaming ingestion complete: {spark.table(f'{CATALOG}.bronze.raw_slack_messages').count()} messages")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline 3 — GitHub Repository Batch Ingestion

# COMMAND ----------

# ── Batch ingestion pattern (for periodic full/incremental loads) ─
from pyspark.sql.functions import current_timestamp, lit

github_df = spark.table(f"{CATALOG}.bronze.raw_github_repos")

# Simulate incremental load with watermark
new_files_df = (
    github_df.filter(col("commit_date") > date_sub(current_date(), 7))
    .withColumn("_ingested_at", current_timestamp())
    .withColumn("_batch_id", lit("batch-weekly-" + datetime.now().strftime("%Y%m%d")))
)

print(f"Incremental batch: {new_files_df.count()} files from last 7 days")

# Merge (upsert) pattern for idempotent ingestion
new_files_df.createOrReplaceTempView("github_updates")

spark.sql(f"""
    MERGE INTO {CATALOG}.bronze.raw_github_repos AS target
    USING github_updates AS source
    ON target.repo_id = source.repo_id AND target.file_path = source.file_path
    WHEN MATCHED THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")
print("✅ GitHub batch MERGE complete")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline 4 — Jira Ticket CDC Ingestion

# COMMAND ----------

# ── Change Data Capture pattern for Jira ───────────────────────
# Simulates CDC where tickets get updated (status changes)

jira_df = spark.table(f"{CATALOG}.bronze.raw_jira_tickets")

# Simulate status updates
from pyspark.sql.functions import when, rand

updated_jira = (
    jira_df.withColumn(
        "status",
        when(rand() < 0.1, lit("resolved"))
        .otherwise(col("status"))
    )
    .withColumn("updated_at", current_timestamp())
    .withColumn("_ingested_at", current_timestamp())
)

updated_jira.createOrReplaceTempView("jira_cdc")

spark.sql(f"""
    MERGE INTO {CATALOG}.bronze.raw_jira_tickets AS target
    USING jira_cdc AS source
    ON target.ticket_id = source.ticket_id
    WHEN MATCHED AND source.updated_at > target.updated_at
        THEN UPDATE SET *
    WHEN NOT MATCHED THEN INSERT *
""")
print("✅ Jira CDC MERGE complete")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline 5 — Metadata Ingestion (Batch)

# COMMAND ----------

# ── Metadata refresh (simulates catalog crawl) ────────────────
meta_df = spark.table(f"{CATALOG}.bronze.raw_metadata")

refreshed = (
    meta_df
    .withColumn("last_run_time", current_timestamp())
    .withColumn("last_run_status",
                when(rand() < 0.95, lit("success")).otherwise(lit("failed")))
    .withColumn("_ingested_at", current_timestamp())
)

refreshed.write.format("delta").mode("overwrite").saveAsTable(f"{CATALOG}.bronze.raw_metadata")
print(f"✅ Metadata refresh complete: {refreshed.count()} entities")

# COMMAND ----------

# ── Ingestion Summary ──────────────────────────────────────────
print("=" * 60)
print("  INGESTION PIPELINE SUMMARY")
print("=" * 60)
for t in ["raw_documents","raw_slack_messages","raw_github_repos","raw_jira_tickets","raw_metadata"]:
    cnt = spark.table(f"{CATALOG}.bronze.{t}").count()
    hist = spark.sql(f"DESCRIBE HISTORY {CATALOG}.bronze.{t} LIMIT 3").select("version","timestamp","operation").collect()
    latest_op = hist[0]["operation"] if hist else "N/A"
    print(f"  {t:30s} {cnt:>6,} rows  (latest: {latest_op})")
print("=" * 60)