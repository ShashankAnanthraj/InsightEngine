"""Insight Engine — Observability & Monitoring Dashboard."""
import time, random
from datetime import datetime, timedelta
from typing import Dict, List
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, count, max as spark_max, min as spark_min, percentile_approx

class SystemMonitor:
    """Monitors system health, latency, and tool usage."""

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def get_latency_stats(self, hours: int = 24) -> Dict:
        """Compute latency distribution from query logs."""
        try:
            df = self.spark.table(f"{self.catalog}.monitoring.query_logs")
            stats = df.agg(
                avg("latency_ms").alias("avg_latency"),
                spark_min("latency_ms").alias("min_latency"),
                spark_max("latency_ms").alias("max_latency"),
                percentile_approx("latency_ms", 0.5).alias("p50_latency"),
                percentile_approx("latency_ms", 0.95).alias("p95_latency"),
                percentile_approx("latency_ms", 0.99).alias("p99_latency"),
                count("*").alias("total_queries"),
            ).collect()[0]
            return {c: stats[c] for c in stats.asDict()}
        except Exception:
            return {"error": "No query log data available"}

    def get_tool_usage(self) -> Dict:
        """Analyze tool usage patterns."""
        try:
            df = self.spark.table(f"{self.catalog}.monitoring.agent_tool_usage")
            usage = (df.groupBy("tool_name")
                     .agg(count("*").alias("call_count"),
                          avg("latency_ms").alias("avg_latency"),
                          avg(col("success").cast("int")).alias("success_rate"))
                     .collect())
            return [{"tool": r.tool_name, "calls": r.call_count,
                     "avg_latency": round(r.avg_latency, 1), "success_rate": round(r.success_rate, 4)} for r in usage]
        except Exception:
            return []

    def health_check(self) -> Dict:
        """Run system health check across all components."""
        checks = {}
        tables = [
            "bronze.raw_documents", "silver.documents", "gold.document_embeddings",
            "monitoring.query_logs", "monitoring.system_metrics",
        ]
        for t in tables:
            try:
                cnt = self.spark.table(f"{self.catalog}.{t}").count()
                checks[t] = {"status": "healthy" if cnt > 0 else "empty", "row_count": cnt}
            except Exception as e:
                checks[t] = {"status": "error", "error": str(e)}
        return checks

    def generate_system_metrics(self, n: int = 2000):
        """Generate simulated system metrics for dashboarding."""
        from pyspark.sql import Row
        metrics = []
        for i in range(n):
            ts = datetime.now() - timedelta(hours=random.randint(0, 168))
            metrics.append(Row(
                metric_name=random.choice(["query_latency_ms","embedding_latency_ms","llm_latency_ms",
                                            "retrieval_latency_ms","tool_latency_ms","total_latency_ms"]),
                metric_value=float(random.gauss(500, 200)),
                component=random.choice(["rag_pipeline","agent","embedding_service","vector_search"]),
                timestamp=ts, tags={"env": "production"},
            ))
        df = self.spark.createDataFrame(metrics)
        df.write.format("delta").mode("append").saveAsTable(f"{self.catalog}.monitoring.system_metrics")
        return n

    def get_dashboard_data(self) -> Dict:
        """Get aggregated data for the monitoring dashboard."""
        return {
            "latency": self.get_latency_stats(),
            "tool_usage": self.get_tool_usage(),
            "health": self.health_check(),
        }
