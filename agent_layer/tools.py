"""Insight Engine — MCP Agent Tools (5 specialized tools)."""
import json
from typing import Dict, List, Optional
from dataclasses import dataclass

@dataclass
class ToolResult:
    tool_name: str
    success: bool
    data: Dict
    error: Optional[str] = None

class SQLQueryTool:
    """Tool for querying table schemas and column definitions."""
    name = "sql_query_tool"
    description = "Look up table schemas, column definitions, and data types in the catalog."

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def run(self, entity_name: str) -> ToolResult:
        try:
            rows = self.spark.sql(f"""
                SELECT entity_name, schema_json, description, owner
                FROM {self.catalog}.silver.enriched_metadata
                WHERE source_type = 'table' AND entity_name LIKE '%{entity_name}%'
                LIMIT 5""").collect()
            data = [{"entity":r.entity_name,"schema":r.schema_json,"description":r.description,"owner":r.owner} for r in rows]
            return ToolResult(self.name, True, {"results": data, "count": len(data)})
        except Exception as e:
            return ToolResult(self.name, False, {}, str(e))

class DocRetrievalTool:
    """Tool for searching documentation via vector search."""
    name = "doc_retrieval_tool"
    description = "Search enterprise documentation using semantic vector search."

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def run(self, query: str, top_k: int = 5) -> ToolResult:
        try:
            from rag_pipelines.knowledge_rag import KnowledgeRAGPipeline
            rag = KnowledgeRAGPipeline(self.spark, self.catalog, top_k=top_k)
            result = rag.run(query)
            return ToolResult(self.name, True, {"answer": result["answer"], "sources": result["sources"][:3]})
        except Exception as e:
            return ToolResult(self.name, False, {}, str(e))

class MetadataLookupTool:
    """Tool for looking up pipeline/job metadata and SLAs."""
    name = "metadata_lookup_tool"
    description = "Look up pipeline metadata including SLAs, schedules, and ownership."

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def run(self, entity_name: str) -> ToolResult:
        try:
            rows = self.spark.sql(f"""
                SELECT entity_name, source_type, description, owner, sla_minutes, health_status, freshness_hours
                FROM {self.catalog}.silver.enriched_metadata
                WHERE entity_name LIKE '%{entity_name}%'
                LIMIT 10""").collect()
            data = [{"entity":r.entity_name,"type":r.source_type,"description":r.description,
                     "owner":r.owner,"sla":r.sla_minutes,"health":r.health_status} for r in rows]
            return ToolResult(self.name, True, {"results": data, "count": len(data)})
        except Exception as e:
            return ToolResult(self.name, False, {}, str(e))

class LogRetrievalTool:
    """Tool for searching Slack/Jira incident logs."""
    name = "log_retrieval_tool"
    description = "Search Slack messages and Jira tickets for incident history."

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def run(self, keyword: str, source: str = "both") -> ToolResult:
        try:
            results = []
            if source in ("both", "slack"):
                slack = self.spark.sql(f"""
                    SELECT message_id, channel_name, user_name, content, timestamp
                    FROM {self.catalog}.bronze.raw_slack_messages
                    WHERE content LIKE '%{keyword}%' ORDER BY timestamp DESC LIMIT 10""").collect()
                results.extend([{"source":"slack","channel":r.channel_name,"user":r.user_name,"content":r.content} for r in slack])
            if source in ("both", "jira"):
                jira = self.spark.sql(f"""
                    SELECT ticket_id, summary, status, priority, assignee
                    FROM {self.catalog}.bronze.raw_jira_tickets
                    WHERE summary LIKE '%{keyword}%' OR description LIKE '%{keyword}%'
                    ORDER BY created_at DESC LIMIT 10""").collect()
                results.extend([{"source":"jira","ticket":r.ticket_id,"summary":r.summary,"status":r.status,"priority":r.priority} for r in jira])
            return ToolResult(self.name, True, {"results": results, "count": len(results)})
        except Exception as e:
            return ToolResult(self.name, False, {}, str(e))

class LineageTool:
    """Tool for tracing data lineage across tables and pipelines."""
    name = "lineage_tool"
    description = "Trace upstream/downstream data lineage for tables and pipelines."

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def run(self, entity_name: str) -> ToolResult:
        try:
            rows = self.spark.sql(f"""
                SELECT source_entity, target_entity, relationship_type, confidence
                FROM {self.catalog}.gold.knowledge_graph
                WHERE source_entity LIKE '%{entity_name}%' OR target_entity LIKE '%{entity_name}%'
                LIMIT 20""").collect()
            edges = [{"source":r.source_entity,"target":r.target_entity,"type":r.relationship_type,"confidence":r.confidence} for r in rows]
            return ToolResult(self.name, True, {"lineage_edges": edges, "count": len(edges)})
        except Exception as e:
            return ToolResult(self.name, False, {}, str(e))

TOOL_REGISTRY = {
    "sql_query_tool": SQLQueryTool,
    "doc_retrieval_tool": DocRetrievalTool,
    "metadata_lookup_tool": MetadataLookupTool,
    "log_retrieval_tool": LogRetrievalTool,
    "lineage_tool": LineageTool,
}
