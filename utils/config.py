"""Central configuration for Insight Engine."""

CATALOG = "insight_engine"
SCHEMAS = ["bronze", "silver", "gold", "features", "evaluation", "monitoring"]

# Embedding config
EMBEDDING_MODEL = "databricks-bge-large-en"
EMBEDDING_DIM = 1024
EMBEDDING_VERSION = "v1.0"

# Chunking config
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# Vector search
VS_ENDPOINT = "insight_engine_vs_endpoint"
DOC_INDEX = "insight_engine_doc_index"
META_INDEX = "insight_engine_meta_index"

# LLM
LLM_ENDPOINT = "databricks-meta-llama-3-1-70b-instruct"
MAX_CONTEXT_TOKENS = 3000
TEMPERATURE = 0.1

# RAG
TOP_K = 5
HYBRID_VECTOR_WEIGHT = 0.7
HYBRID_KEYWORD_WEIGHT = 0.3

# Monitoring thresholds
LATENCY_P95_THRESHOLD_MS = 2000
MIN_RETRIEVAL_PRECISION = 0.6
MIN_FAITHFULNESS = 0.7
MAX_HALLUCINATION = 0.3

# MLflow
EXPERIMENT_BASE = "/Shared/insight-engine"
