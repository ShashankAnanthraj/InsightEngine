"""Insight Engine — SQL/Metadata Assistant RAG Pipeline."""
import time, json
from typing import List, Dict, Optional
from datetime import datetime

SQL_SYSTEM_PROMPT = """You are a SQL and Data Catalog assistant for the Insight Engine platform.
Answer questions about table schemas, column definitions, pipeline configs, and data lineage.
Use the metadata context provided. Format SQL and schema info clearly."""

class SQLAssistantRAG:
    """RAG pipeline specialized for SQL/metadata queries."""

    def __init__(self, spark, catalog="insight_engine"):
        self.spark, self.catalog = spark, catalog

    def lookup_table_schema(self, entity_name: str) -> Optional[Dict]:
        try:
            rows = self.spark.sql(f"""
                SELECT entity_name, schema_json, description, owner, sla_minutes
                FROM {self.catalog}.silver.enriched_metadata
                WHERE entity_name LIKE '%{entity_name}%' AND source_type = 'table'
                LIMIT 5""").collect()
            return [{"entity": r.entity_name, "schema": r.schema_json,
                     "description": r.description, "owner": r.owner, "sla": r.sla_minutes} for r in rows]
        except Exception:
            return []

    def lookup_pipeline_info(self, pipeline_name: str) -> Optional[Dict]:
        try:
            rows = self.spark.sql(f"""
                SELECT entity_name, description, owner, sla_minutes, schedule, last_run_status
                FROM {self.catalog}.silver.enriched_metadata
                WHERE entity_name LIKE '%{pipeline_name}%' AND source_type = 'pipeline'
                LIMIT 5""").collect()
            return [{"pipeline": r.entity_name, "description": r.description,
                     "owner": r.owner, "sla": r.sla_minutes, "schedule": r.schedule,
                     "last_status": r.last_run_status} for r in rows]
        except Exception:
            return []

    def run(self, query: str) -> Dict:
        start = time.time()
        tables = self.lookup_table_schema(query)
        pipelines = self.lookup_pipeline_info(query)
        context_parts = []
        if tables:
            for t in tables:
                context_parts.append(f"Table: {t['entity']}\n  Schema: {t['schema']}\n  Owner: {t['owner']}\n  SLA: {t['sla']} min")
        if pipelines:
            for p in pipelines:
                context_parts.append(f"Pipeline: {p['pipeline']}\n  Schedule: {p['schedule']}\n  Status: {p['last_status']}")
        answer = "\n\n".join(context_parts) if context_parts else "No matching metadata found for your query."
        return {"query": query, "answer": answer, "tables_found": len(tables or []),
                "pipelines_found": len(pipelines or []), "latency_ms": round((time.time()-start)*1000, 1),
                "timestamp": datetime.now().isoformat()}
