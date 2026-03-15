"""Insight Engine — Feature Engineering Pipeline."""
import math
from pyspark.sql import SparkSession
from pyspark.sql.functions import (udf, col, length, current_timestamp, lit,
                                    unix_timestamp, when, size, array_contains, regexp_extract)
from pyspark.sql.types import DoubleType, StringType, IntegerType

@udf(DoubleType())
def freshness_score(updated_at):
    """Exponential decay: score decreases as document ages."""
    if not updated_at: return 0.0
    from datetime import datetime
    try:
        age_days = (datetime.now() - updated_at).days
        return math.exp(-age_days / 90.0)
    except Exception:
        return 0.5

@udf(DoubleType())
def importance_score(word_count, reference_count):
    """PageRank-style importance: f(length, references)."""
    wc = word_count or 0
    rc = reference_count or 0
    length_score = min(wc / 1000.0, 1.0)
    ref_score = min(rc / 10.0, 1.0)
    return round(0.4 * length_score + 0.6 * ref_score, 4)

class FeatureEngineeringPipeline:
    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def compute_document_features(self, source_table, target_table):
        """Compute document-level features -> features.document_features."""
        df = self.spark.table(f"{self.catalog}.{source_table}")
        features = (df
            .withColumn("freshness_score", freshness_score(col("updated_at")))
            .withColumn("reference_count", lit(0))  # placeholder — compute from knowledge graph
            .withColumn("importance_score", importance_score(col("word_count"), lit(0)))
            .withColumn("_computed_at", current_timestamp())
            .select("doc_id","freshness_score","importance_score","reference_count",
                    "word_count","content_length","doc_type","_computed_at"))
        features.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{target_table}")
        return features.count()

    def compute_query_features(self, source_table, target_table):
        """Compute query-level features -> features.query_features."""
        df = self.spark.table(f"{self.catalog}.{source_table}")
        features = (df
            .withColumn("query_length", length(col("query")))
            .withColumn("has_table_ref", when(col("query").rlike("\\w+\\.\\w+\\.\\w+"), 1).otherwise(0))
            .withColumn("has_code_ref", when(col("query").contains("`"), 1).otherwise(0))
            .withColumn("_computed_at", current_timestamp())
            .select("query","query_length","has_table_ref","has_code_ref","pipeline","latency_ms","_computed_at"))
        features.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{target_table}")
        return features.count()
