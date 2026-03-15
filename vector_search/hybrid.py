"""Insight Engine — Hybrid Search (Vector + BM25 keyword fusion)."""
import re, math
from collections import Counter
from typing import List, Dict

class BM25:
    """BM25 keyword search implementation."""
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.corpus, self.doc_freqs, self.avg_dl = [], Counter(), 0

    def fit(self, documents: List[Dict]):
        self.corpus = documents
        all_tokens = []
        for doc in documents:
            tokens = set(re.findall(r"\w+", doc.get("chunk_text","").lower()))
            for t in tokens: self.doc_freqs[t] += 1
            all_tokens.append(len(re.findall(r"\w+", doc.get("chunk_text","").lower())))
        self.avg_dl = sum(all_tokens) / max(len(all_tokens), 1)

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        q_tokens = re.findall(r"\w+", query.lower())
        n = len(self.corpus)
        scores = []
        for doc in self.corpus:
            d_tokens = re.findall(r"\w+", doc.get("chunk_text","").lower())
            d_counter = Counter(d_tokens)
            dl = len(d_tokens)
            score = 0.0
            for qt in q_tokens:
                df = self.doc_freqs.get(qt, 0)
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                tf = d_counter.get(qt, 0)
                score += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / max(self.avg_dl, 1)))
            scores.append({**doc, "bm25_score": score})
        return sorted(scores, key=lambda x: x["bm25_score"], reverse=True)[:top_k]


def hybrid_search(vector_results: List[Dict], bm25_results: List[Dict],
                  vector_weight: float = 0.7, keyword_weight: float = 0.3, top_k: int = 5) -> List[Dict]:
    """Reciprocal Rank Fusion of vector and BM25 results."""
    scores = {}
    for rank, r in enumerate(vector_results):
        key = r.get("chunk_id", str(rank))
        scores[key] = scores.get(key, {"data": r, "score": 0.0})
        scores[key]["score"] += vector_weight / (rank + 60)
    for rank, r in enumerate(bm25_results):
        key = r.get("chunk_id", str(rank))
        scores[key] = scores.get(key, {"data": r, "score": 0.0})
        scores[key]["score"] += keyword_weight / (rank + 60)
    ranked = sorted(scores.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    return [{"rank": i+1, "score": r["score"], **r["data"]} for i, r in enumerate(ranked)]
