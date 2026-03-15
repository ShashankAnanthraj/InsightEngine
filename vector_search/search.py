"""Insight Engine — Vector Search (Databricks VS + FAISS fallback)."""
import numpy as np
from typing import List, Dict, Optional

class VectorSearchManager:
    """Manages Databricks Vector Search endpoints and indexes."""
    def __init__(self, endpoint_name="insight_engine_vs"):
        self.endpoint_name = endpoint_name
        self._client = None

    def _get_client(self):
        if not self._client:
            try:
                from databricks.vector_search.client import VectorSearchClient
                self._client = VectorSearchClient()
            except ImportError:
                self._client = None
        return self._client

    def create_endpoint(self):
        client = self._get_client()
        if client:
            try:
                client.create_endpoint(name=self.endpoint_name, endpoint_type="STANDARD")
                return True
            except Exception as e:
                if "already exists" in str(e): return True
                raise
        return False

    def create_delta_sync_index(self, source_table, index_name, embedding_col="embedding",
                                 primary_key="chunk_id", embedding_dim=1024):
        client = self._get_client()
        if client:
            client.create_delta_sync_index(
                endpoint_name=self.endpoint_name, index_name=index_name,
                source_table_name=source_table, pipeline_type="TRIGGERED",
                primary_key=primary_key, embedding_dimension=embedding_dim,
                embedding_vector_column=embedding_col)
            return True
        return False

    def similarity_search(self, index_name, query_embedding, top_k=5, filters=None):
        client = self._get_client()
        if client:
            results = client.get_index(endpoint_name=self.endpoint_name, index_name=index_name).similarity_search(
                query_vector=query_embedding, columns=["chunk_id","chunk_text","doc_id"], num_results=top_k, filters=filters)
            return results.get("result", {}).get("data_array", [])
        return []

class FAISSIndex:
    """FAISS-based vector index for local development."""
    def __init__(self, dim=1024):
        self.dim = dim
        self.vectors, self.metadata = [], []

    def add(self, vectors, metadata_list):
        self.vectors.extend(vectors)
        self.metadata.extend(metadata_list)

    def search(self, query_vector, top_k=5):
        if not self.vectors: return []
        import numpy as np
        q = np.array(query_vector, dtype=np.float32)
        db = np.array(self.vectors, dtype=np.float32)
        sims = db @ q / (np.linalg.norm(db, axis=1) * np.linalg.norm(q) + 1e-10)
        top_idx = np.argsort(sims)[-top_k:][::-1]
        return [{"score": float(sims[i]), **self.metadata[i]} for i in top_idx]

    def build_from_spark(self, spark, table, embedding_col="embedding", metadata_cols=None):
        if metadata_cols is None: metadata_cols = ["chunk_id","chunk_text","doc_id"]
        rows = spark.table(table).select(embedding_col, *metadata_cols).collect()
        for r in rows:
            self.vectors.append(r[embedding_col])
            self.metadata.append({c: r[c] for c in metadata_cols})
        return len(rows)
