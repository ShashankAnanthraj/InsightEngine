"""Insight Engine — Semantic Document Chunker with section awareness."""
import re
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import udf, col, explode, sha2, concat_ws, lit, current_timestamp
from pyspark.sql.types import ArrayType, StructType, StructField, StringType, IntegerType

CHUNK_SCHEMA = ArrayType(StructType([
    StructField("chunk_index", IntegerType()), StructField("chunk_text", StringType()),
    StructField("section_header", StringType()), StructField("chunk_length", IntegerType())]))

def _make_chunk_udf(chunk_size, overlap):
    @udf(CHUNK_SCHEMA)
    def semantic_chunk(text, title):
        if not text: return []
        chunks, current, header, idx = [], "", title or "Introduction", 0
        for section in re.split(r"\n(?=\w)", text):
            hm = re.match(r"^([A-Z][^\n]{3,50})\n", section)
            if hm: header = hm.group(1).strip()
            if len(current.split()) + len(section.split()) <= chunk_size:
                current += " " + section
            else:
                if current.strip():
                    chunks.append({"chunk_index":idx,"chunk_text":current.strip()[:2000],"section_header":header,"chunk_length":len(current.strip())})
                    idx += 1
                current = " ".join(current.split()[-overlap:]) + " " + section
        if current.strip():
            chunks.append({"chunk_index":idx,"chunk_text":current.strip()[:2000],"section_header":header,"chunk_length":len(current.strip())})
        return chunks or [{"chunk_index":0,"chunk_text":text[:2000],"section_header":title or "","chunk_length":len(text[:2000])}]
    return semantic_chunk

class DocumentChunker:
    def __init__(self, spark, catalog="insight_engine", chunk_size=512, overlap=64):
        self.spark, self.catalog = spark, catalog
        self._chunk_udf = _make_chunk_udf(chunk_size, overlap)
        self.overlap = overlap

    def chunk_documents(self, silver_docs, silver_chunks):
        df = self.spark.table(f"{self.catalog}.{silver_docs}")
        chunked = (df.withColumn("chunks", self._chunk_udf(col("content_clean"), col("title")))
                   .withColumn("chunk", explode(col("chunks")))
                   .select(sha2(concat_ws("||", col("doc_id"), col("chunk.chunk_index").cast("string")), 256).alias("chunk_id"),
                           "doc_id","source_system",col("chunk.chunk_index").alias("chunk_index"),
                           col("chunk.chunk_text").alias("chunk_text"),col("chunk.chunk_length").alias("chunk_length"),
                           lit(self.overlap).alias("overlap_tokens"),"title",
                           col("chunk.section_header").alias("section_header"),"access_level",
                           current_timestamp().alias("_processed_at")))
        chunked.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{silver_chunks}")
        return chunked.count()
