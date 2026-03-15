# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Document Processing Pipeline
# MAGIC ## Insight Engine · Silver Layer
# MAGIC
# MAGIC Transforms raw Bronze data into clean, chunked Silver tables:
# MAGIC 1. **Text normalization** — strip HTML, normalize whitespace, fix encoding
# MAGIC 2. **Document parsing** — extract sections, headers, metadata
# MAGIC 3. **Semantic chunking** — split documents into retrieval-optimized chunks
# MAGIC 4. **Conversation threading** — merge Slack/Jira threads

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import re, hashlib, uuid
from pyspark.sql.functions import *
from pyspark.sql.types import *

CATALOG = "insight_engine"
CHUNK_SIZE = 512         # target tokens per chunk
CHUNK_OVERLAP = 64       # token overlap between chunks

spark.sql(f"USE CATALOG {CATALOG}")
print(f"Chunk config: size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Text Normalization UDFs

# COMMAND ----------

# ── Text cleaning functions ─────────────────────────────────────
import re

@udf(StringType())
def clean_text(text):
    """Normalize text: strip HTML, fix whitespace, remove control chars."""
    if not text:
        return ""
    # Strip HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remove markdown artifacts but keep structure
    text = re.sub(r'#{1,6}\s*', '', text)  # headers → plain text
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # bold
    text = re.sub(r'`([^`]+)`', r'\1', text)  # inline code
    # Normalize whitespace
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

@udf(StringType())
def classify_doc_type(title, source):
    """Classify document type from title and source."""
    if not title:
        return "unknown"
    title_lower = title.lower()
    if any(w in title_lower for w in ["runbook", "troubleshoot", "incident"]):
        return "runbook"
    elif any(w in title_lower for w in ["architecture", "adr", "design"]):
        return "architecture"
    elif any(w in title_lower for w in ["api", "endpoint", "rest"]):
        return "api_docs"
    elif any(w in title_lower for w in ["onboarding", "guide", "getting started"]):
        return "onboarding"
    elif any(w in title_lower for w in ["pipeline", "ingestion", "etl"]):
        return "pipeline_docs"
    return "general"

@udf(IntegerType())
def word_count(text):
    if not text:
        return 0
    return len(text.split())

print("✅ Text processing UDFs registered")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Process Documents → Silver

# COMMAND ----------

# ── Clean and normalize documents ──────────────────────────────
bronze_docs = spark.table(f"{CATALOG}.bronze.raw_documents")

silver_docs = (
    bronze_docs
    .withColumn("content_clean", clean_text(col("content")))
    .withColumn("content_length", length(col("content_clean")))
    .withColumn("word_count", word_count(col("content_clean")))
    .withColumn("doc_type", classify_doc_type(col("title"), col("source_system")))
    .withColumn("_processed_at", current_timestamp())
    .select(
        "doc_id", "source_system", "title", "content_clean",
        "content_length", "word_count", "author",
        "created_at", "updated_at", "url", "tags",
        "access_level", "doc_type", "_processed_at"
    )
    .filter(col("content_length") > 10)  # Remove empty docs
)

silver_docs.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.silver.documents")
print(f"✅ silver.documents: {silver_docs.count()} documents")
display(silver_docs.groupBy("doc_type").count().orderBy(desc("count")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Semantic Chunking Pipeline

# COMMAND ----------

# ── Semantic chunking UDF ───────────────────────────────────────
@udf(ArrayType(StructType([
    StructField("chunk_index", IntegerType()),
    StructField("chunk_text", StringType()),
    StructField("section_header", StringType()),
    StructField("chunk_length", IntegerType()),
])))
def semantic_chunk(text, title):
    """Split document into semantic chunks based on section headers and size."""
    if not text:
        return []
    
    chunks = []
    # Split by section headers (## or ### in original markdown structure)
    sections = re.split(r'\n(?=\w)', text)
    
    current_header = title or "Introduction"
    current_chunk = ""
    chunk_idx = 0
    
    for section in sections:
        # Detect section headers
        header_match = re.match(r'^([A-Z][^\n]{3,50})\n', section)
        if header_match:
            current_header = header_match.group(1).strip()
        
        words = section.split()
        
        if len(current_chunk.split()) + len(words) <= CHUNK_SIZE:
            current_chunk += " " + section
        else:
            # Emit current chunk
            if current_chunk.strip():
                chunks.append({
                    "chunk_index": chunk_idx,
                    "chunk_text": current_chunk.strip()[:2000],
                    "section_header": current_header,
                    "chunk_length": len(current_chunk.strip()),
                })
                chunk_idx += 1
            
            # Start new chunk with overlap
            overlap_words = current_chunk.split()[-CHUNK_OVERLAP:] if len(current_chunk.split()) > CHUNK_OVERLAP else []
            current_chunk = " ".join(overlap_words) + " " + section
    
    # Final chunk
    if current_chunk.strip():
        chunks.append({
            "chunk_index": chunk_idx,
            "chunk_text": current_chunk.strip()[:2000],
            "section_header": current_header,
            "chunk_length": len(current_chunk.strip()),
        })
    
    return chunks if chunks else [{"chunk_index": 0, "chunk_text": text[:2000], "section_header": title or "", "chunk_length": len(text[:2000])}]

print("✅ Semantic chunking UDF registered")

# COMMAND ----------

# ── Apply chunking to documents ─────────────────────────────────
from pyspark.sql.functions import explode, sha2, concat_ws

chunked = (
    silver_docs
    .withColumn("chunks", semantic_chunk(col("content_clean"), col("title")))
    .withColumn("chunk", explode(col("chunks")))
    .select(
        sha2(concat_ws("||", col("doc_id"), col("chunk.chunk_index").cast("string")), 256).alias("chunk_id"),
        "doc_id", "source_system",
        col("chunk.chunk_index").alias("chunk_index"),
        col("chunk.chunk_text").alias("chunk_text"),
        col("chunk.chunk_length").alias("chunk_length"),
        lit(CHUNK_OVERLAP).alias("overlap_tokens"),
        "title",
        col("chunk.section_header").alias("section_header"),
        "access_level",
        current_timestamp().alias("_processed_at"),
    )
)

chunked.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.silver.document_chunks")
chunk_count = spark.table(f"{CATALOG}.silver.document_chunks").count()
print(f"✅ silver.document_chunks: {chunk_count} chunks from {silver_docs.count()} documents")
print(f"   Avg chunks/doc: {chunk_count / max(silver_docs.count(), 1):.1f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Metadata Enrichment → Silver

# COMMAND ----------

# ── Enrich metadata ────────────────────────────────────────────
bronze_meta = spark.table(f"{CATALOG}.bronze.raw_metadata")

silver_meta = (
    bronze_meta
    .withColumn("freshness_hours",
                (unix_timestamp(current_timestamp()) - unix_timestamp(col("last_run_time"))) / 3600)
    .withColumn("health_status",
                when(col("last_run_status") == "success", "healthy")
                .when(col("last_run_status") == "running", "healthy")
                .otherwise("failed"))
    .withColumn("lineage_summary",
                concat(lit("Entity: "), col("entity_name"),
                       lit(" | Type: "), col("source_type"),
                       lit(" | Owner: "), col("owner")))
    .withColumn("schema_parsed", col("schema_json"))
    .withColumn("_processed_at", current_timestamp())
    .select("metadata_id", "source_type", "entity_name", "description",
            "schema_parsed", "owner", "sla_minutes", "lineage_summary",
            "freshness_hours", "health_status", "tags", "_processed_at")
)

silver_meta.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.silver.enriched_metadata")
print(f"✅ silver.enriched_metadata: {silver_meta.count()} entities")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Conversation Threading → Silver

# COMMAND ----------

# ── Thread Slack messages into conversations ───────────────────
slack_df = spark.table(f"{CATALOG}.bronze.raw_slack_messages")

conversations = (
    slack_df
    .groupBy("channel_name", "thread_ts")
    .agg(
        sha2(concat_ws("||", first("channel_name"), first("thread_ts")), 256).alias("conv_id"),
        lit("slack").alias("source"),
        concat_ws("\n---\n", collect_list("content")).alias("thread_text"),
        collect_set("user_name").alias("participants"),
        first("channel_name").alias("channel_topic"),
        count("*").alias("message_count"),
        min("timestamp").alias("first_ts"),
        max("timestamp").alias("last_ts"),
        lit(False).alias("resolved"),
        current_timestamp().alias("_processed_at"),
    )
    .drop("channel_name", "thread_ts")
)

conversations.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.silver.conversations")
print(f"✅ silver.conversations: {conversations.count()} threads")

# COMMAND ----------

# ── Silver Layer Summary ───────────────────────────────────────
print("=" * 60)
print("  SILVER LAYER SUMMARY")
print("=" * 60)
for t in ["documents","document_chunks","enriched_metadata","conversations"]:
    cnt = spark.table(f"{CATALOG}.silver.{t}").count()
    print(f"  silver.{t:25s} → {cnt:>6,} rows")
print("=" * 60)