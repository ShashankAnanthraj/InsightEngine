"""Insight Engine — Streaming Ingestion (Auto Loader + Structured Streaming)."""
from pyspark.sql import SparkSession
from pyspark.sql.functions import current_timestamp, input_file_name, col
from pyspark.sql.types import StructType

class AutoLoaderPipeline:
    def __init__(self, spark, source_path, target_table, checkpoint_path, fmt="json", schema_hints=None):
        self.spark, self.source_path, self.target_table = spark, source_path, target_table
        self.checkpoint_path, self.fmt, self.schema_hints = checkpoint_path, fmt, schema_hints

    def start(self, trigger="availableNow"):
        reader = (self.spark.readStream.format("cloudFiles")
                  .option("cloudFiles.format", self.fmt)
                  .option("cloudFiles.schemaLocation", f"{self.checkpoint_path}/schema")
                  .option("cloudFiles.inferColumnTypes", "true"))
        if self.schema_hints:
            reader = reader.option("cloudFiles.schemaHints", self.schema_hints)
        df = reader.load(self.source_path).withColumn("_ingested_at", current_timestamp()).withColumn("_source_file", input_file_name())
        q = df.writeStream.format("delta").outputMode("append").option("checkpointLocation", self.checkpoint_path)
        (q.trigger(availableNow=True) if trigger == "availableNow" else q.trigger(processingTime=trigger)).toTable(self.target_table).awaitTermination()

class StructuredStreamingPipeline:
    def __init__(self, spark, target_table, checkpoint_path):
        self.spark, self.target_table, self.checkpoint_path = spark, target_table, checkpoint_path

    def ingest_from_files(self, source_path, schema, fmt="json"):
        df = (self.spark.readStream.format("cloudFiles").option("cloudFiles.format", fmt)
              .option("cloudFiles.schemaLocation", f"{self.checkpoint_path}/schema")
              .schema(schema).load(source_path).withColumn("_ingested_at", current_timestamp()))
        df.writeStream.format("delta").outputMode("append").option("checkpointLocation", self.checkpoint_path).trigger(availableNow=True).toTable(self.target_table).awaitTermination()
