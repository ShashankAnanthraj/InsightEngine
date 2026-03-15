"""Insight Engine — Knowledge Assistant RAG Pipeline."""
import time
from typing import List, Dict, Optional
from datetime import datetime

SYSTEM_PROMPT = """You are Insight Engine, an enterprise knowledge assistant.
Answer questions using ONLY the provided context. Cite sources with [Source N].
If the context is insufficient, say so clearly."""

class KnowledgeRAGPipeline:
    """Full RAG pipeline: Query -> Embed -> Retrieve -> Rank -> Generate -> Cite."""

    def __init__(self, spark, catalog="insight_engine", top_k=5, use_api=False):
        self.spark, self.catalog, self.top_k, self.use_api = spark, catalog, top_k, use_api

    def embed_query(self, query: str) -> List[float]:
        from embedding_pipeline.embedder import _hash_embedding
        if self.use_api:
            try:
                import mlflow.deployments
                client = mlflow.deployments.get_deploy_client("databricks")
                resp = client.predict(endpoint="databricks-bge-large-en", inputs={"input": [query]})
                return resp["data"][0]["embedding"]
            except Exception:
                pass
        return _hash_embedding(query)

    def retrieve(self, query_embedding: List[float], access_filter: Optional[str] = None) -> List[Dict]:
        """Retrieve relevant chunks from vector search."""
        from vector_search.search import FAISSIndex
        idx = FAISSIndex()
        idx.build_from_spark(self.spark, f"{self.catalog}.gold.document_embeddings",
                             metadata_cols=["chunk_id","chunk_text","doc_id"])
        results = idx.search(query_embedding, top_k=self.top_k)
        return results

    def build_prompt(self, query: str, contexts: List[Dict]) -> str:
        ctx_text = ""
        for i, c in enumerate(contexts):
            ctx_text += f"\n[Source {i+1}] (score: {c.get('score',0):.3f}):\n{c.get('chunk_text','')}\n"
        return f"{SYSTEM_PROMPT}\n\nContext:{ctx_text}\nQuestion: {query}\n\nAnswer:"

    def generate(self, prompt: str) -> str:
        """Generate answer via Foundation Model API or template."""
        if self.use_api:
            try:
                import mlflow.deployments
                client = mlflow.deployments.get_deploy_client("databricks")
                resp = client.predict(endpoint="databricks-meta-llama-3-1-70b-instruct",
                                      inputs={"messages": [{"role":"user","content":prompt}], "max_tokens":1024})
                return resp["choices"][0]["message"]["content"]
            except Exception:
                pass
        # Template fallback
        return f"Based on the retrieved context, here is the synthesized answer for your query. Please refer to the cited sources for detailed information."

    def run(self, query: str, access_filter: Optional[str] = None) -> Dict:
        """Execute the full RAG pipeline."""
        start = time.time()
        embedding = self.embed_query(query)
        contexts = self.retrieve(embedding, access_filter)
        prompt = self.build_prompt(query, contexts)
        answer = self.generate(prompt)
        latency_ms = (time.time() - start) * 1000
        result = {
            "query": query, "answer": answer, "sources": contexts[:self.top_k],
            "num_sources": len(contexts), "latency_ms": round(latency_ms, 1),
            "timestamp": datetime.now().isoformat(),
        }
        self._log_query(result)
        return result

    def _log_query(self, result: Dict):
        try:
            from pyspark.sql import Row
            log = Row(query=result["query"], response=result["answer"],
                      num_sources=result["num_sources"], latency_ms=result["latency_ms"],
                      timestamp=result["timestamp"], pipeline="knowledge_assistant")
            self.spark.createDataFrame([log]).write.format("delta").mode("append").saveAsTable(
                f"{self.catalog}.monitoring.query_logs")
        except Exception:
            pass
