"""Embedding generation utilities."""
import numpy as np
import hashlib


def generate_embeddings(texts: list, model_name: str = "databricks-bge-large-en", dim: int = 1024) -> list:
    """Generate embeddings using Foundation Model API with fallback."""
    try:
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        embeddings = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            response = w.serving_endpoints.query(name=model_name, input=batch)
            embeddings.extend([e.embedding for e in response.data])
        return embeddings
    except Exception:
        return _fallback_embeddings(texts, dim)


def _fallback_embeddings(texts: list, dim: int = 1024) -> list:
    """Deterministic hash-based pseudo-embeddings for development."""
    embeddings = []
    for text in texts:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)
        emb = rng.randn(dim).astype(float)
        embeddings.append((emb / np.linalg.norm(emb)).tolist())
    return embeddings
