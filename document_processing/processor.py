"""Insight Engine — Document Processing: text cleaning, classification, enrichment."""
import re
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import udf, col, length, current_timestamp, unix_timestamp, when, concat, lit
from pyspark.sql.types import StringType, IntegerType

@udf(StringType())
def clean_text(text):
    if not text: return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"#{1,6}\s*", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()

@udf(StringType())
def classify_doc_type(title, source):
    if not title: return "unknown"
    t = title.lower()
    if any(w in t for w in ["runbook","troubleshoot","incident"]): return "runbook"
    if any(w in t for w in ["architecture","adr","design"]): return "architecture"
    if any(w in t for w in ["api","endpoint","rest"]): return "api_docs"
    if any(w in t for w in ["onboarding","guide"]): return "onboarding"
    if any(w in t for w in ["pipeline","ingestion","etl"]): return "pipeline_docs"
    return "general"

@udf(IntegerType())
def word_count(text): return len(text.split()) if text else 0

class DocumentProcessor:
    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def process_documents(self, bronze_table, silver_table):
        df = self.spark.table(f"{self.catalog}.{bronze_table}")
        out = (df.withColumn("content_clean", clean_text(col("content")))
               .withColumn("content_length", length(col("content_clean")))
               .withColumn("word_count", word_count(col("content_clean")))
               .withColumn("doc_type", classify_doc_type(col("title"), col("source_system")))
               .withColumn("_processed_at", current_timestamp())
               .filter(col("content_length") > 10))
        out.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{silver_table}")
        return out.count()

    def enrich_metadata(self, bronze_table, silver_table):
        df = self.spark.table(f"{self.catalog}.{bronze_table}")
        out = (df.withColumn("freshness_hours", (unix_timestamp(current_timestamp()) - unix_timestamp(col("last_run_time"))) / 3600)
               .withColumn("health_status", when(col("last_run_status") == "success", "healthy").otherwise("failed"))
               .withColumn("lineage_summary", concat(lit("Entity: "), col("entity_name"), lit(" | Type: "), col("source_type")))
               .withColumn("_processed_at", current_timestamp()))
        out.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{silver_table}")
        return out.count()
