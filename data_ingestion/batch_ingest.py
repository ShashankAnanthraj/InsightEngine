"""Insight Engine — Batch Ingestion Pipeline with MERGE/CDC support."""
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import current_timestamp, lit, col

class BatchIngestionPipeline:
    def __init__(self, spark: SparkSession, catalog: str = "insight_engine"):
        self.spark = spark
        self.catalog = catalog

    def full_load(self, df: DataFrame, target_table: str) -> int:
        df_m = df.withColumn("_ingested_at", current_timestamp())
        df_m.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{target_table}")
        return self.spark.table(f"{self.catalog}.{target_table}").count()

    def merge_load(self, source_df: DataFrame, target_table: str, merge_keys: list) -> None:
        source_df.withColumn("_ingested_at", current_timestamp()).createOrReplaceTempView("_src")
        on = " AND ".join([f"t.{k} = s.{k}" for k in merge_keys])
        self.spark.sql(f"MERGE INTO {self.catalog}.{target_table} t USING _src s ON {on} WHEN MATCHED THEN UPDATE SET * WHEN NOT MATCHED THEN INSERT *")

    def incremental_load(self, df: DataFrame, target_table: str, watermark_col: str, days: int = 7) -> int:
        from pyspark.sql.functions import date_sub, current_date
        inc = df.filter(col(watermark_col) > date_sub(current_date(), days)).withColumn("_ingested_at", current_timestamp())
        inc.write.format("delta").mode("append").saveAsTable(f"{self.catalog}.{target_table}")
        return inc.count()
