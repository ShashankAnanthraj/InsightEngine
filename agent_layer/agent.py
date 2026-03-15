"""Insight Engine — AI Agent Orchestrator with Intent Classification."""
import re, time
from typing import Dict, List, Optional
from datetime import datetime
from agent_layer.tools import TOOL_REGISTRY, ToolResult

INTENT_KEYWORDS = {
    "sql_query": ["schema","column","table","select","data type","field","ddl"],
    "doc_search": ["how","what is","document","guide","architecture","runbook","explain"],
    "metadata_lookup": ["pipeline","sla","schedule","owner","job","status","freshness"],
    "log_search": ["incident","slack","jira","error","failure","alert","outage"],
    "lineage": ["lineage","upstream","downstream","dependency","depends on","feeds into"],
}

class IntentClassifier:
    """Rule-based intent classifier with keyword matching."""
    def classify(self, query: str) -> str:
        q = query.lower()
        scores = {}
        for intent, keywords in INTENT_KEYWORDS.items():
            scores[intent] = sum(1 for kw in keywords if kw in q)
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "doc_search"

INTENT_TO_TOOL = {
    "sql_query": "sql_query_tool",
    "doc_search": "doc_retrieval_tool",
    "metadata_lookup": "metadata_lookup_tool",
    "log_search": "log_retrieval_tool",
    "lineage": "lineage_tool",
}

class AgentOrchestrator:
    """Orchestrates tool selection and execution based on user intent."""

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog
        self.classifier = IntentClassifier()
        self.tools = {name: cls(spark, catalog) for name, cls in TOOL_REGISTRY.items()}

    def process_query(self, query: str) -> Dict:
        start = time.time()
        intent = self.classifier.classify(query)
        tool_name = INTENT_TO_TOOL.get(intent, "doc_retrieval_tool")
        tool = self.tools[tool_name]

        # Extract entity from query
        entity = self._extract_entity(query)

        # Execute tool
        if tool_name == "doc_retrieval_tool":
            result = tool.run(query)
        elif tool_name == "log_retrieval_tool":
            result = tool.run(entity or query)
        else:
            result = tool.run(entity or query)

        latency_ms = (time.time() - start) * 1000

        response = {
            "query": query, "intent": intent, "tool_used": tool_name,
            "tool_success": result.success, "data": result.data,
            "error": result.error, "latency_ms": round(latency_ms, 1),
            "timestamp": datetime.now().isoformat(),
        }
        self._log_tool_usage(response)
        return response

    def _extract_entity(self, query: str) -> Optional[str]:
        patterns = [
            r"`([^`]+)`", r"table\s+(\S+)", r"pipeline\s+(\S+)",
            r"schema\s+(?:for|of)\s+(\S+)",
        ]
        for p in patterns:
            m = re.search(p, query, re.IGNORECASE)
            if m: return m.group(1)
        return None

    def _log_tool_usage(self, response: Dict):
        try:
            from pyspark.sql import Row
            log = Row(query=response["query"], tool_name=response["tool_used"],
                      intent=response["intent"], success=response["tool_success"],
                      latency_ms=response["latency_ms"], timestamp=response["timestamp"])
            self.spark.createDataFrame([log]).write.format("delta").mode("append").saveAsTable(
                f"{self.catalog}.monitoring.agent_tool_usage")
        except Exception:
            pass
