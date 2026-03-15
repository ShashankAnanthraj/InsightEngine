# Databricks notebook source
# MAGIC %md
# MAGIC # 00 — Infrastructure Setup
# MAGIC ## Insight Engine · Enterprise AI Knowledge Intelligence Platform
# MAGIC
# MAGIC > **Run this notebook FIRST.** It creates the Unity Catalog catalog, schemas,
# MAGIC > all Delta tables, and vector index scaffolding required by the platform.
# MAGIC
# MAGIC ### Tables Created
# MAGIC | Layer | Count | Purpose |
# MAGIC |-------|-------|---------|
# MAGIC | Bronze | 5 | Raw ingestion (documents, slack, github, jira, metadata) |
# MAGIC | Silver | 4 | Cleaned, chunked, normalized |
# MAGIC | Gold | 3 | Embeddings, vector-ready features |
# MAGIC | Feature | 3 | ML training features |
# MAGIC | Evaluation | 2 | RAG eval metrics |
# MAGIC | Monitoring | 3 | Observability & logs |
# MAGIC | **Total** | **20** | |

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
CATALOG = "insight_engine"
SCHEMAS = ["bronze", "silver", "gold", "features", "evaluation", "monitoring"]

print(f"Catalog : {CATALOG}")
print(f"Schemas : {', '.join(SCHEMAS)}")

# COMMAND ----------

# ── Create Catalog & Schemas ────────────────────────────────────
spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"USE CATALOG {CATALOG}")
for s in SCHEMAS:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{s}")
    print(f"✅ {CATALOG}.{s}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze Layer — Raw Ingestion Tables

# COMMAND ----------

# ── bronze.raw_documents ───────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.bronze.raw_documents (
  doc_id          STRING    NOT NULL  COMMENT 'Unique document identifier',
  source_system   STRING    NOT NULL  COMMENT 'confluence | runbook | architecture',
  title           STRING              COMMENT 'Document title',
  content         STRING              COMMENT 'Raw document body (markdown/html)',
  author          STRING              COMMENT 'Author name or email',
  created_at      TIMESTAMP           COMMENT 'Original creation time',
  updated_at      TIMESTAMP           COMMENT 'Last update time',
  url             STRING              COMMENT 'Source URL',
  tags            ARRAY<STRING>       COMMENT 'Tags / labels',
  metadata        MAP<STRING,STRING>  COMMENT 'Extra key-value metadata',
  access_level    STRING    DEFAULT 'internal' COMMENT 'public | internal | restricted',
  _ingested_at    TIMESTAMP DEFAULT current_timestamp() COMMENT 'Pipeline ingest time'
)
USING DELTA
COMMENT 'Bronze: raw documents from Confluence, runbooks, architecture docs'
TBLPROPERTIES ('quality' = 'bronze', 'pipelines.autoOptimize.managed' = 'true')
""")
print("✅ bronze.raw_documents")

# COMMAND ----------

# ── bronze.raw_slack_messages ───────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.bronze.raw_slack_messages (
  message_id    STRING    NOT NULL,
  channel_id    STRING    NOT NULL,
  channel_name  STRING,
  user_id       STRING,
  user_name     STRING,
  content       STRING              COMMENT 'Message text',
  thread_ts     STRING              COMMENT 'Thread timestamp for replies',
  reactions     ARRAY<STRING>,
  attachments   ARRAY<STRING>,
  timestamp     TIMESTAMP,
  _ingested_at  TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Bronze: raw Slack messages from engineering channels'
TBLPROPERTIES ('quality' = 'bronze')
""")
print("✅ bronze.raw_slack_messages")

# COMMAND ----------

# ── bronze.raw_github_repos ─────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.bronze.raw_github_repos (
  repo_id         STRING  NOT NULL,
  repo_name       STRING  NOT NULL,
  file_path       STRING            COMMENT 'Path within repo',
  file_content    STRING            COMMENT 'Raw file content',
  language        STRING            COMMENT 'Programming language',
  branch          STRING  DEFAULT 'main',
  last_commit     STRING,
  last_author     STRING,
  commit_date     TIMESTAMP,
  readme_content  STRING,
  _ingested_at    TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Bronze: raw GitHub repository files and READMEs'
TBLPROPERTIES ('quality' = 'bronze')
""")
print("✅ bronze.raw_github_repos")

# COMMAND ----------

# ── bronze.raw_jira_tickets ─────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.bronze.raw_jira_tickets (
  ticket_id     STRING  NOT NULL,
  project_key   STRING  NOT NULL,
  summary       STRING,
  description   STRING,
  status        STRING            COMMENT 'open | in_progress | resolved | closed',
  priority      STRING            COMMENT 'critical | high | medium | low',
  assignee      STRING,
  reporter      STRING,
  labels        ARRAY<STRING>,
  components    ARRAY<STRING>,
  created_at    TIMESTAMP,
  updated_at    TIMESTAMP,
  resolved_at   TIMESTAMP,
  comments      ARRAY<STRING>,
  _ingested_at  TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Bronze: raw Jira tickets for incident and project tracking'
TBLPROPERTIES ('quality' = 'bronze')
""")
print("✅ bronze.raw_jira_tickets")

# COMMAND ----------

# ── bronze.raw_metadata ────────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.bronze.raw_metadata (
  metadata_id     STRING  NOT NULL,
  source_type     STRING  NOT NULL  COMMENT 'table | pipeline | job | dashboard',
  entity_name     STRING  NOT NULL  COMMENT 'Fully qualified name',
  schema_json     STRING            COMMENT 'JSON schema definition',
  description     STRING,
  owner           STRING,
  sla_minutes     INT               COMMENT 'SLA in minutes',
  upstream_deps   ARRAY<STRING>     COMMENT 'Upstream dependency names',
  downstream_deps ARRAY<STRING>,
  schedule        STRING            COMMENT 'Cron expression or schedule',
  last_run_status STRING,
  last_run_time   TIMESTAMP,
  lineage_json    STRING            COMMENT 'JSON lineage graph',
  tags            ARRAY<STRING>,
  _ingested_at    TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Bronze: metadata from data warehouse, Spark jobs, SQL schemas, pipelines'
TBLPROPERTIES ('quality' = 'bronze')
""")
print("✅ bronze.raw_metadata")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver Layer — Cleaned & Chunked

# COMMAND ----------

# ── silver.documents ────────────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.silver.documents (
  doc_id          STRING  NOT NULL,
  source_system   STRING  NOT NULL,
  title           STRING,
  content_clean   STRING            COMMENT 'Cleaned and normalized text',
  content_length  INT               COMMENT 'Character count',
  word_count      INT,
  author          STRING,
  created_at      TIMESTAMP,
  updated_at      TIMESTAMP,
  url             STRING,
  tags            ARRAY<STRING>,
  access_level    STRING,
  doc_type        STRING            COMMENT 'Classified document type',
  _processed_at   TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Silver: cleaned and normalized documents from all sources'
TBLPROPERTIES ('quality' = 'silver')
""")
print("✅ silver.documents")

# COMMAND ----------

# ── silver.document_chunks ──────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.silver.document_chunks (
  chunk_id        STRING  NOT NULL  COMMENT 'Unique chunk identifier',
  doc_id          STRING  NOT NULL  COMMENT 'Parent document ID',
  source_system   STRING,
  chunk_index     INT               COMMENT 'Position within document',
  chunk_text      STRING  NOT NULL  COMMENT 'Chunked text content',
  chunk_length    INT,
  overlap_tokens  INT               COMMENT 'Token overlap with adjacent chunks',
  title           STRING            COMMENT 'Inherited document title',
  section_header  STRING            COMMENT 'Nearest section header',
  access_level    STRING,
  _processed_at   TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Silver: semantically chunked document segments ready for embedding'
TBLPROPERTIES ('quality' = 'silver')
""")
print("✅ silver.document_chunks")

# COMMAND ----------

# ── silver.enriched_metadata ────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.silver.enriched_metadata (
  metadata_id     STRING  NOT NULL,
  source_type     STRING  NOT NULL,
  entity_name     STRING  NOT NULL,
  description     STRING,
  schema_parsed   STRING            COMMENT 'Parsed and validated schema',
  owner           STRING,
  sla_minutes     INT,
  lineage_summary STRING            COMMENT 'Human-readable lineage',
  freshness_hours DOUBLE            COMMENT 'Hours since last run',
  health_status   STRING            COMMENT 'healthy | degraded | failed',
  tags            ARRAY<STRING>,
  _processed_at   TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Silver: enriched and normalized metadata'
TBLPROPERTIES ('quality' = 'silver')
""")
print("✅ silver.enriched_metadata")

# COMMAND ----------

# ── silver.conversations ────────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.silver.conversations (
  conv_id         STRING  NOT NULL,
  source          STRING  NOT NULL  COMMENT 'slack | jira_comments',
  thread_text     STRING            COMMENT 'Concatenated thread / conversation',
  participants    ARRAY<STRING>,
  channel_topic   STRING,
  message_count   INT,
  first_ts        TIMESTAMP,
  last_ts         TIMESTAMP,
  resolved        BOOLEAN,
  _processed_at   TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Silver: threaded conversations from Slack and Jira comments'
TBLPROPERTIES ('quality' = 'silver')
""")
print("✅ silver.conversations")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold Layer — Vector-Ready & AI-Ready

# COMMAND ----------

# ── gold.document_embeddings ────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.gold.document_embeddings (
  chunk_id          STRING  NOT NULL,
  doc_id            STRING  NOT NULL,
  source_system     STRING,
  chunk_text        STRING,
  embedding         ARRAY<DOUBLE>     COMMENT '768/1024-dim embedding vector',
  embedding_model   STRING            COMMENT 'Model used (e.g. bge-large-en)',
  embedding_version STRING,
  title             STRING,
  section_header    STRING,
  access_level      STRING,
  token_count       INT,
  _embedded_at      TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Gold: document chunk embeddings for vector search'
TBLPROPERTIES ('quality' = 'gold')
""")
print("✅ gold.document_embeddings")

# COMMAND ----------

# ── gold.metadata_embeddings ────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.gold.metadata_embeddings (
  metadata_id       STRING  NOT NULL,
  entity_name       STRING,
  source_type       STRING,
  description_text  STRING            COMMENT 'Combined descriptive text',
  embedding         ARRAY<DOUBLE>,
  embedding_model   STRING,
  _embedded_at      TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Gold: metadata embeddings for SQL/pipeline search'
TBLPROPERTIES ('quality' = 'gold')
""")
print("✅ gold.metadata_embeddings")

# COMMAND ----------

# ── gold.knowledge_graph ────────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.gold.knowledge_graph (
  edge_id       STRING  NOT NULL,
  source_entity STRING  NOT NULL,
  source_type   STRING,
  target_entity STRING  NOT NULL,
  target_type   STRING,
  relationship  STRING            COMMENT 'depends_on | documents | owns | related_to',
  confidence    DOUBLE,
  _created_at   TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Gold: knowledge graph edges linking documents, tables, pipelines'
TBLPROPERTIES ('quality' = 'gold')
""")
print("✅ gold.knowledge_graph")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Feature Layer — ML Training Features

# COMMAND ----------

# ── features.document_features ──────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.features.document_features (
  doc_id              STRING  NOT NULL,
  importance_score    DOUBLE            COMMENT 'PageRank-style importance',
  freshness_score     DOUBLE            COMMENT 'Decay-based freshness (0-1)',
  reference_count     INT               COMMENT 'Number of inbound references',
  view_count          INT,
  word_count          INT,
  avg_chunk_similarity DOUBLE           COMMENT 'Avg intra-doc chunk similarity',
  doc_type_encoded    INT,
  access_level_encoded INT,
  _computed_at        TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Features: document-level features for ML training'
""")
print("✅ features.document_features")

# COMMAND ----------

# ── features.query_features ─────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.features.query_features (
  query_id        STRING  NOT NULL,
  query_text      STRING,
  intent_label    STRING            COMMENT 'documentation | schema | pipeline | incident',
  entity_mentions ARRAY<STRING>,
  query_length    INT,
  has_table_ref   BOOLEAN,
  has_code_ref    BOOLEAN,
  _computed_at    TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Features: query-level features for intent classification'
""")
print("✅ features.query_features")

# COMMAND ----------

# ── features.retrieval_training ─────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.features.retrieval_training (
  pair_id         STRING  NOT NULL,
  query_text      STRING,
  chunk_text      STRING,
  relevance_label INT               COMMENT '0=irrelevant, 1=partial, 2=relevant',
  query_embedding ARRAY<DOUBLE>,
  chunk_embedding ARRAY<DOUBLE>,
  cosine_sim      DOUBLE,
  bm25_score      DOUBLE,
  _created_at     TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Features: query-chunk pairs for training reranking models'
""")
print("✅ features.retrieval_training")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluation Layer — RAG Quality Metrics

# COMMAND ----------

# ── evaluation.rag_evaluations ──────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.evaluation.rag_evaluations (
  eval_id             STRING  NOT NULL,
  eval_run_id         STRING            COMMENT 'MLflow run ID',
  pipeline_name       STRING            COMMENT 'knowledge | sql | pipeline | incident',
  query_text          STRING,
  retrieved_chunks    ARRAY<STRING>,
  generated_answer    STRING,
  ground_truth        STRING,
  retrieval_precision DOUBLE,
  retrieval_recall    DOUBLE,
  answer_relevance    DOUBLE,
  faithfulness        DOUBLE,
  hallucination_score DOUBLE,
  latency_ms          DOUBLE,
  num_chunks_used     INT,
  model_name          STRING,
  _evaluated_at       TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Evaluation: per-query RAG evaluation metrics'
""")
print("✅ evaluation.rag_evaluations")

# COMMAND ----------

# ── evaluation.eval_summaries ───────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.evaluation.eval_summaries (
  summary_id          STRING  NOT NULL,
  eval_run_id         STRING,
  pipeline_name       STRING,
  total_queries       INT,
  avg_retrieval_prec  DOUBLE,
  avg_answer_relevance DOUBLE,
  avg_faithfulness    DOUBLE,
  avg_hallucination   DOUBLE,
  avg_latency_ms      DOUBLE,
  p95_latency_ms      DOUBLE,
  model_name          STRING,
  _summarized_at      TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Evaluation: aggregated run-level RAG metrics'
""")
print("✅ evaluation.eval_summaries")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Monitoring Layer — Observability

# COMMAND ----------

# ── monitoring.query_logs ───────────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.monitoring.query_logs (
  log_id          STRING  NOT NULL,
  session_id      STRING,
  user_id         STRING,
  query_text      STRING,
  pipeline_used   STRING,
  tool_calls      ARRAY<STRING>     COMMENT 'Agent tools invoked',
  num_chunks      INT,
  response_text   STRING,
  latency_ms      DOUBLE,
  success         BOOLEAN,
  error_message   STRING,
  feedback_score  INT               COMMENT 'User feedback 1-5',
  _logged_at      TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Monitoring: per-query interaction logs'
""")
print("✅ monitoring.query_logs")

# COMMAND ----------

# ── monitoring.system_metrics ───────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.monitoring.system_metrics (
  metric_id         STRING  NOT NULL,
  metric_name       STRING  NOT NULL  COMMENT 'rag_latency | vector_search_time | embedding_time',
  metric_value      DOUBLE,
  pipeline_name     STRING,
  component         STRING            COMMENT 'retrieval | generation | agent | embedding',
  _recorded_at      TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Monitoring: system-level performance metrics'
""")
print("✅ monitoring.system_metrics")

# COMMAND ----------

# ── monitoring.agent_tool_usage ─────────────────────────────────
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {CATALOG}.monitoring.agent_tool_usage (
  usage_id        STRING  NOT NULL,
  session_id      STRING,
  tool_name       STRING  NOT NULL  COMMENT 'sql_query | doc_retrieval | metadata_lookup | log_retrieval | lineage',
  input_summary   STRING,
  output_summary  STRING,
  execution_ms    DOUBLE,
  success         BOOLEAN,
  _logged_at      TIMESTAMP DEFAULT current_timestamp()
)
USING DELTA
COMMENT 'Monitoring: agent tool invocation tracking'
""")
print("✅ monitoring.agent_tool_usage")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate Setup

# COMMAND ----------

# ── Validate all tables ────────────────────────────────────────
print("=" * 70)
print("  INSIGHT ENGINE — TABLE INVENTORY")
print("=" * 70)

total = 0
for schema in SCHEMAS:
    tables = [r.tableName for r in spark.sql(f"SHOW TABLES IN {CATALOG}.{schema}").collect()]
    print(f"\n  📦 {CATALOG}.{schema}  ({len(tables)} tables)")
    for t in sorted(tables):
        print(f"      └─ {t}")
        total += 1

print(f"\n{'=' * 70}")
print(f"  ✅ Total tables: {total}")
print(f"  ✅ Infrastructure setup COMPLETE")
print(f"{'=' * 70}")