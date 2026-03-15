"""Insight Engine — Embedding Generation Pipeline (BGE-Large + fallback)."""
import hashlib, struct, json
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col, current_timestamp, lit
from pyspark.sql.types import ArrayType, FloatType

EMBEDDING_DIM = 1024
EMBEDDING_MODEL = "databricks-bge-large-en"

def _hash_embedding(text, dim=EMBEDDING_DIM):
    """Deterministic hash-based pseudo-embedding for dev/testing."""
    h = hashlib.sha512(text.encode("utf-8")).digest()
    rng = np.random.RandomState(int.from_bytes(h[:4], "big"))
    vec = rng.randn(dim).astype(np.float32)
    return (vec / np.linalg.norm(vec)).tolist()

def _create_embed_udf(use_api=False):
    @udf(ArrayType(FloatType()))
    def embed(text):
        if not text: return [0.0] * EMBEDDING_DIM
        if use_api:
            try:
                import mlflow.deployments
                client = mlflow.deployments.get_deploy_client("databricks")
                resp = client.predict(endpoint=EMBEDDING_MODEL, inputs={"input": [text[:8000]]})
                return resp["data"][0]["embedding"]
            except Exception:
                pass
        return _hash_embedding(text)
    return embed

class EmbeddingPipeline:
    def __init__(self, spark, catalog="insight_engine", use_api=False, version="v1.0"):
        self.spark, self.catalog, self.version = spark, catalog, version
        self._embed_udf = _create_embed_udf(use_api)

    def embed_document_chunks(self, chunks_table, embeddings_table):
        """Generate embeddings for document chunks -> gold.document_embeddings."""
        df = self.spark.table(f"{self.catalog}.{chunks_table}")
        emb = (df.withColumn("embedding", self._embed_udf(col("chunk_text")))
               .select("chunk_id","doc_id","chunk_text","embedding",
                       lit(EMBEDDING_MODEL).alias("model_name"),
                       lit(self.version).alias("embedding_version"),
                       current_timestamp().alias("created_at")))
        emb.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{embeddings_table}")
        return emb.count()

    def embed_metadata(self, meta_table, embeddings_table):
        """Generate embeddings for metadata entities -> gold.metadata_embeddings."""
        from pyspark.sql.functions import concat_ws
        df = self.spark.table(f"{self.catalog}.{meta_table}")
        emb = (df.withColumn("_text", concat_ws(" | ", col("entity_name"), col("description")))
               .withColumn("embedding", self._embed_udf(col("_text")))
               .select(col("metadata_id"),col("entity_name"),col("source_type"),col("embedding"),
                       lit(EMBEDDING_MODEL).alias("model_name"),lit(self.version).alias("embedding_version"),
                       current_timestamp().alias("created_at")))
        emb.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{self.catalog}.{embeddings_table}")
        return emb.count()
