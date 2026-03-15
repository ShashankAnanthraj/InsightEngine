# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Vector Search Infrastructure
# MAGIC ## Insight Engine · Vector Index Creation
# MAGIC
# MAGIC Creates vector search indexes for semantic retrieval:
# MAGIC 1. **Databricks Vector Search** — managed index on Delta table
# MAGIC 2. **FAISS** — local index for development/testing
# MAGIC 3. **Hybrid search** — vector + keyword combination

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
CATALOG = "insight_engine"
EMBEDDING_DIM = 1024
VS_ENDPOINT = "insight_engine_vs_endpoint"
DOC_INDEX = "insight_engine_doc_index"
META_INDEX = "insight_engine_meta_index"

spark.sql(f"USE CATALOG {CATALOG}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Databricks Vector Search Index

# COMMAND ----------

# ── Create Vector Search Endpoint ───────────────────────────────
from databricks.sdk import WorkspaceClient

try:
    w = WorkspaceClient()
    
    # Create vector search endpoint
    try:
        w.vector_search_endpoints.create_endpoint(name=VS_ENDPOINT)
        print(f"✅ Vector Search endpoint created: {VS_ENDPOINT}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"ℹ️  Endpoint '{VS_ENDPOINT}' already exists")
        else:
            print(f"⚠️  Endpoint creation: {e}")
    
    # Create Delta Sync index for document embeddings
    try:
        w.vector_search_indexes.create_index(
            name=f"{CATALOG}.gold.{DOC_INDEX}",
            endpoint_name=VS_ENDPOINT,
            primary_key="chunk_id",
            index_type="DELTA_SYNC",
            delta_sync_index_spec={
                "source_table": f"{CATALOG}.gold.document_embeddings",
                "pipeline_type": "TRIGGERED",
                "embedding_source_columns": [
                    {"name": "embedding", "embedding_dimension": EMBEDDING_DIM}
                ],
            },
        )
        print(f"✅ Document vector index created: {DOC_INDEX}")
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"ℹ️  Index '{DOC_INDEX}' already exists")
        else:
            print(f"⚠️  Index creation: {e}")
            print("   Will use FAISS fallback for development")

except Exception as e:
    print(f"⚠️  Databricks Vector Search not available: {e}")
    print("   Using FAISS fallback below")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. FAISS Index (Development Fallback)

# COMMAND ----------

# ── Build FAISS index ──────────────────────────────────────────
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠️  FAISS not installed. Using numpy-based cosine similarity.")

# Load embeddings
doc_emb_pdf = spark.table(f"{CATALOG}.gold.document_embeddings").toPandas()
embeddings = np.array(doc_emb_pdf["embedding"].tolist()).astype("float32")
chunk_ids = doc_emb_pdf["chunk_id"].tolist()
chunk_texts = doc_emb_pdf["chunk_text"].tolist()
doc_ids = doc_emb_pdf["doc_id"].tolist()
titles = doc_emb_pdf["title"].tolist()
access_levels = doc_emb_pdf["access_level"].tolist()

if FAISS_AVAILABLE:
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    
    # Build IVF index for large-scale search
    nlist = min(32, len(embeddings) // 10)
    quantizer = faiss.IndexFlatIP(EMBEDDING_DIM)
    index = faiss.IndexIVFFlat(quantizer, EMBEDDING_DIM, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = min(8, nlist)
    
    print(f"✅ FAISS IVF index built: {index.ntotal} vectors, {nlist} clusters")
else:
    # Numpy fallback
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_normalized = embeddings / np.clip(norms, 1e-10, None)
    print(f"✅ Numpy cosine index ready: {len(embeddings_normalized)} vectors")

# COMMAND ----------

# ── Semantic search function ────────────────────────────────────
from embedding_pipeline import generate_embeddings_batch  # would import from module

def semantic_search(query_text, top_k=5, access_filter=None):
    """Search for relevant document chunks using vector similarity."""
    # Generate query embedding
    query_emb = np.array(generate_embeddings_batch([query_text])[0]).astype("float32").reshape(1, -1)
    
    if FAISS_AVAILABLE:
        faiss.normalize_L2(query_emb)
        scores, indices = index.search(query_emb, top_k * 2)  # Over-fetch for filtering
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if access_filter and access_levels[idx] not in access_filter:
                continue
            results.append({
                "chunk_id": chunk_ids[idx],
                "doc_id": doc_ids[idx],
                "title": titles[idx],
                "chunk_text": chunk_texts[idx][:500],
                "score": float(score),
                "access_level": access_levels[idx],
            })
            if len(results) >= top_k:
                break
    else:
        # Numpy cosine similarity
        query_norm = query_emb / np.linalg.norm(query_emb)
        similarities = np.dot(embeddings_normalized, query_norm.T).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k * 2]
        results = []
        for idx in top_indices:
            if access_filter and access_levels[idx] not in access_filter:
                continue
            results.append({
                "chunk_id": chunk_ids[idx],
                "doc_id": doc_ids[idx],
                "title": titles[idx],
                "chunk_text": chunk_texts[idx][:500],
                "score": float(similarities[idx]),
                "access_level": access_levels[idx],
            })
            if len(results) >= top_k:
                break
    
    return results

# Test search
results = semantic_search("payments ingestion pipeline documentation")
print(f"\n🔍 Query: 'payments ingestion pipeline documentation'")
print(f"   Results: {len(results)}")
for i, r in enumerate(results[:3]):
    print(f"   [{i+1}] {r['title']} (score: {r['score']:.4f})")
    print(f"       {r['chunk_text'][:120]}...")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Hybrid Search (Vector + Keyword)

# COMMAND ----------

# ── BM25 keyword search ────────────────────────────────────────
from collections import Counter
import math

class BM25:
    """Simple BM25 implementation for keyword search."""
    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = documents
        self.doc_lens = [len(d.split()) for d in documents]
        self.avgdl = sum(self.doc_lens) / len(self.doc_lens)
        self.N = len(documents)
        
        # Build inverted index
        self.df = Counter()
        self.tf = []
        for doc in documents:
            words = doc.lower().split()
            self.tf.append(Counter(words))
            self.df.update(set(words))
    
    def score(self, query):
        query_terms = query.lower().split()
        scores = []
        for i in range(self.N):
            s = 0
            for term in query_terms:
                if term in self.tf[i]:
                    idf = math.log((self.N - self.df[term] + 0.5) / (self.df[term] + 0.5) + 1)
                    tf = self.tf[i][term]
                    s += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * self.doc_lens[i] / self.avgdl))
            scores.append(s)
        return scores

bm25 = BM25(chunk_texts)

def hybrid_search(query_text, top_k=5, vector_weight=0.7, keyword_weight=0.3, access_filter=None):
    """Combine vector similarity with BM25 keyword scores."""
    # Vector scores
    vec_results = semantic_search(query_text, top_k=top_k*3, access_filter=access_filter)
    vec_scores = {r["chunk_id"]: r["score"] for r in vec_results}
    
    # BM25 scores
    bm25_scores = bm25.score(query_text)
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
    bm25_norm = {chunk_ids[i]: bm25_scores[i] / max_bm25 for i in range(len(chunk_ids))}
    
    # Combine
    combined = {}
    all_ids = set(vec_scores.keys()) | set(bm25_norm.keys())
    for cid in all_ids:
        combined[cid] = (
            vector_weight * vec_scores.get(cid, 0) +
            keyword_weight * bm25_norm.get(cid, 0)
        )
    
    # Sort and return top_k
    sorted_ids = sorted(combined, key=combined.get, reverse=True)[:top_k]
    results = []
    for cid in sorted_ids:
        idx = chunk_ids.index(cid) if cid in chunk_ids else -1
        if idx >= 0:
            results.append({
                "chunk_id": cid,
                "title": titles[idx],
                "chunk_text": chunk_texts[idx][:500],
                "hybrid_score": combined[cid],
                "vector_score": vec_scores.get(cid, 0),
                "keyword_score": bm25_norm.get(cid, 0),
            })
    return results

# Test hybrid search
results = hybrid_search("driver earnings table schema")
print(f"\n🔍 Hybrid search: 'driver earnings table schema'")
for i, r in enumerate(results[:3]):
    print(f"   [{i+1}] {r['title']} (hybrid: {r['hybrid_score']:.4f}, vec: {r['vector_score']:.4f}, kw: {r['keyword_score']:.4f})")

# COMMAND ----------

print("✅ Vector search infrastructure ready")
print(f"   Document vectors: {len(chunk_ids)}")
print(f"   Metadata vectors: {spark.table(f'{CATALOG}.gold.metadata_embeddings').count()}")
print(f"   Knowledge graph:  {spark.table(f'{CATALOG}.gold.knowledge_graph').count()} edges")