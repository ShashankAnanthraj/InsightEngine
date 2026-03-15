# 🧠 Insight Engine
## Enterprise AI Knowledge Intelligence Platform

Production-grade knowledge retrieval system built on the Databricks Lakehouse.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                              INSIGHT ENGINE ARCHITECTURE                              │
├──────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  DATA SOURCES                INGESTION                LAKEHOUSE                      │
│  ┌──────────┐               ┌──────────┐            ┌─────────────────────────┐     │
│  │Confluence │──Auto Loader──│          │            │  BRONZE (5 tables)      │     │
│  │Slack      │──Streaming────│ Ingest   │───Delta───▶│  raw_documents          │     │
│  │GitHub     │──Batch CDC────│ Pipeline │            │  raw_slack_messages     │     │
│  │Jira       │──MERGE────────│          │            │  raw_github_repos       │     │
│  │Metadata   │               └──────────┘            │  raw_jira_tickets       │     │
│  └──────────┘                                        │  raw_metadata           │     │
│                                                      └────────┬────────────────┘     │
│                                                               │                      │
│                              PROCESSING                       ▼                      │
│                              ┌──────────┐            ┌─────────────────────────┐     │
│                              │ Clean    │            │  SILVER (4 tables)      │     │
│                              │ Chunk    │───Delta───▶│  documents              │     │
│                              │ Normalize│            │  document_chunks        │     │
│                              │ Thread   │            │  enriched_metadata      │     │
│                              └──────────┘            │  conversations          │     │
│                                                      └────────┬────────────────┘     │
│                                                               │                      │
│                              EMBEDDING                        ▼                      │
│                              ┌──────────┐            ┌─────────────────────────┐     │
│                              │ BGE-Large│            │  GOLD (3 tables)        │     │
│                              │ 1024-dim │───Delta───▶│  document_embeddings    │     │
│                              │ Batched  │            │  metadata_embeddings    │     │
│                              └──────────┘            │  knowledge_graph        │     │
│                                                      └────────┬────────────────┘     │
│                                                               │                      │
│  ┌────────────────────────────────────────────────────────────▼──────────────────┐   │
│  │                         VECTOR SEARCH INFRASTRUCTURE                           │   │
│  │  Databricks Vector Search (prod) │ FAISS IVF (dev) │ BM25 Hybrid             │   │
│  └───────┬────────────────────────────────────────────────────────────────────────┘   │
│          │                                                                            │
│  ┌───────▼──────────────────────────────────────────────────────────────────────┐     │
│  │                          RAG PIPELINES                                        │     │
│  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │     │
│  │  │  Knowledge   │ │ SQL/Metadata │ │  Pipeline    │ │  Incident    │        │     │
│  │  │  Assistant   │ │  Assistant   │ │  Docs RAG    │ │  Knowledge   │        │     │
│  │  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘        │     │
│  └─────────┼────────────────┼────────────────┼────────────────┼────────────────┘     │
│            └────────────────┼────────────────┼────────────────┘                       │
│                             ▼                ▼                                        │
│  ┌──────────────────────────────────────────────────────────────────────────────┐     │
│  │                          AI AGENT (MCP)                                       │     │
│  │  Tools: sql_query │ doc_retrieval │ metadata_lookup │ log_retrieval │ lineage │     │
│  └───────────────────────────────┬──────────────────────────────────────────────┘     │
│                                  │                                                    │
│  ┌───────────────────────────────▼──────────────────────────────────────────────┐     │
│  │  STREAMLIT UI (Databricks App)                                                │     │
│  │  Chat │ Dashboard │ Tool Visibility │ Citations │ Multi-turn                  │     │
│  └──────────────────────────────────────────────────────────────────────────────┘     │
│                                                                                      │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────────────────┐   │
│  │  ML TRAINING      │  │  EVALUATION       │  │  MONITORING (3 tables)           │   │
│  │  Intent Classifier│  │  RAGAS metrics    │  │  query_logs                      │   │
│  │  Doc Classifier   │  │  Faithfulness     │  │  system_metrics                  │   │
│  │  Reranker         │  │  Hallucination    │  │  agent_tool_usage                │   │
│  │  MLflow tracked   │  │  Latency          │  │  Dashboards + Alerts             │   │
│  └──────────────────┘  └──────────────────┘  └──────────────────────────────────┘   │
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Table Inventory (20 Delta Tables)

| Schema | Table | Purpose |
|--------|-------|---------|
| bronze | raw_documents | Confluence, runbooks, architecture docs |
| bronze | raw_slack_messages | Engineering Slack messages |
| bronze | raw_github_repos | GitHub repo files and READMEs |
| bronze | raw_jira_tickets | Jira tickets and incidents |
| bronze | raw_metadata | Table schemas, pipeline metadata, job info |
| silver | documents | Cleaned and normalized documents |
| silver | document_chunks | Semantically chunked text segments |
| silver | enriched_metadata | Enriched pipeline/table metadata |
| silver | conversations | Threaded Slack/Jira conversations |
| gold | document_embeddings | 1024-dim document chunk vectors |
| gold | metadata_embeddings | Metadata description vectors |
| gold | knowledge_graph | Entity relationship edges |
| features | document_features | Importance, freshness, reference scores |
| features | query_features | Intent labels, entity mentions |
| features | retrieval_training | Query-chunk pairs for reranker training |
| evaluation | rag_evaluations | Per-query RAG quality metrics |
| evaluation | eval_summaries | Aggregated evaluation run metrics |
| monitoring | query_logs | User query interaction logs |
| monitoring | system_metrics | Latency, throughput metrics |
| monitoring | agent_tool_usage | Agent tool invocation tracking |

---

## Quick Start

```bash
# Run notebooks in order:
00_infrastructure_setup      # Create catalog, schemas, 20 tables
01_data_sources_setup        # Generate synthetic enterprise data
02_streaming_ingestion       # Auto Loader + Streaming + CDC
03_document_processing       # Clean, chunk, normalize → Silver
04_embedding_generation      # Generate embeddings → Gold
05_vector_index_creation     # Build vector search indexes
06_rag_knowledge_assistant   # Test knowledge RAG pipeline
07_rag_sql_assistant         # Test SQL/metadata RAG
08_agent_tools_mcp           # Test agent with 5 tools
09_model_training            # Train intent/doc classifiers
10_feature_engineering       # Compute ML features
11_rag_evaluation            # Evaluate RAG quality
12_observability_monitoring  # Monitoring dashboards
13_mlflow_experiments        # ML lifecycle tracking
14_streamlit_application     # Deploy chat UI
```

> **Compute**: No cluster attachment needed. Databricks **Serverless Compute** is
> auto-selected when you run any notebook cell — zero configuration required.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Storage | Delta Lake, Unity Catalog |
| Compute | Databricks Serverless Compute (auto-selected) |
| Ingestion | Auto Loader, Structured Streaming |
| Embeddings | BGE-Large-EN (1024-dim) |
| Vector Search | Databricks VS, FAISS |
| RAG | LangChain patterns, hybrid search |
| LLM | Llama 3.1 70B (Foundation Model API) |
| Agent | MCP-based tool orchestration |
| ML | scikit-learn, MLflow |
| UI | Streamlit (Databricks Apps) |
| Monitoring | Delta tables + matplotlib dashboards |

---

*Built on Databricks Lakehouse Platform*
