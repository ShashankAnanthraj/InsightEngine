"""Insight Engine — RAG Evaluation Pipeline (RAGAS-inspired)."""
import time, random
from typing import Dict, List
from dataclasses import dataclass

@dataclass
class EvalMetrics:
    retrieval_precision: float
    retrieval_recall: float
    answer_relevance: float
    faithfulness: float
    hallucination_score: float
    latency_ms: float

class RAGEvaluator:
    """Evaluates RAG pipeline quality using multiple metrics."""

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def generate_test_set(self) -> List[Dict]:
        """Generate evaluation test set with ground truth."""
        return [
            {"query": "What is the SLA for the ride events pipeline?",
             "ground_truth": "The ride events pipeline has a latency SLA of less than 5 minutes end-to-end.",
             "expected_sources": ["Ride Events Ingestion Pipeline"]},
            {"query": "Who owns the payments pipeline?",
             "ground_truth": "The payments pipeline is owned by the Data Platform Team.",
             "expected_sources": ["Payments Ingestion Pipeline"]},
            {"query": "What is the schema of analytics.gold.driver_earnings?",
             "ground_truth": "The driver_earnings table has columns: driver_id, date, total_earnings, ride_count, tips.",
             "expected_sources": ["analytics.gold.driver_earnings"]},
            {"query": "How is driver earnings calculated?",
             "ground_truth": "Driver earnings are aggregated from completed rides, tips, and bonuses.",
             "expected_sources": ["Driver Earnings Pipeline"]},
            {"query": "What happened during the last payment pipeline incident?",
             "ground_truth": "Recent incidents related to payment pipeline failures.",
             "expected_sources": ["slack", "jira"]},
        ]

    def evaluate_retrieval(self, retrieved_sources: List[str], expected_sources: List[str]) -> Dict:
        if not expected_sources: return {"precision": 0.0, "recall": 0.0}
        hits = sum(1 for e in expected_sources if any(e.lower() in r.lower() for r in retrieved_sources))
        precision = hits / max(len(retrieved_sources), 1)
        recall = hits / len(expected_sources)
        return {"precision": round(precision, 4), "recall": round(recall, 4)}

    def evaluate_answer(self, answer: str, ground_truth: str) -> Dict:
        """Evaluate answer quality (simplified — use LLM judge in production)."""
        if not answer or not ground_truth:
            return {"relevance": 0.0, "faithfulness": 0.0, "hallucination": 1.0}
        gt_words = set(ground_truth.lower().split())
        ans_words = set(answer.lower().split())
        overlap = len(gt_words & ans_words) / max(len(gt_words), 1)
        return {
            "relevance": round(min(overlap * 2, 1.0), 4),
            "faithfulness": round(min(overlap * 1.5, 1.0), 4),
            "hallucination": round(max(1.0 - overlap * 2, 0.0), 4),
        }

    def run_evaluation(self, rag_pipeline) -> Dict:
        """Run full evaluation suite."""
        test_set = self.generate_test_set()
        results = []
        for test in test_set:
            start = time.time()
            try:
                rag_result = rag_pipeline.run(test["query"])
                latency = (time.time() - start) * 1000
                sources = [s.get("chunk_text", "") for s in rag_result.get("sources", [])]
                ret_metrics = self.evaluate_retrieval(sources, test["expected_sources"])
                ans_metrics = self.evaluate_answer(rag_result.get("answer", ""), test["ground_truth"])
                results.append({
                    "query": test["query"], "latency_ms": round(latency, 1),
                    **ret_metrics, **ans_metrics,
                })
            except Exception as e:
                results.append({"query": test["query"], "error": str(e),
                                "precision": 0, "recall": 0, "relevance": 0, "faithfulness": 0, "hallucination": 1, "latency_ms": 0})

        # Aggregate
        n = len(results)
        summary = {
            "total_queries": n,
            "avg_precision": round(sum(r.get("precision",0) for r in results) / n, 4),
            "avg_recall": round(sum(r.get("recall",0) for r in results) / n, 4),
            "avg_relevance": round(sum(r.get("relevance",0) for r in results) / n, 4),
            "avg_faithfulness": round(sum(r.get("faithfulness",0) for r in results) / n, 4),
            "avg_hallucination": round(sum(r.get("hallucination",0) for r in results) / n, 4),
            "avg_latency_ms": round(sum(r.get("latency_ms",0) for r in results) / n, 1),
        }
        return {"per_query": results, "summary": summary}
