"""Insight Engine — Integration Tests for all pipelines."""

def test_synthetic_data_generation():
    from data_sources.synthetic_data import generate_all
    datasets = generate_all()
    assert len(datasets) == 5
    assert len(datasets["documents"]) > 0
    assert len(datasets["slack_messages"]) == 500
    assert len(datasets["jira_tickets"]) == 200
    print("✅ test_synthetic_data_generation passed")

def test_text_processing():
    from utils.text_processing import clean_text, semantic_chunk, classify_doc_type
    cleaned = clean_text("<p>Hello <b>world</b></p>")
    assert "Hello" in cleaned and "<p>" not in cleaned
    chunks = semantic_chunk("Word " * 600, "Test", 512, 64)
    assert len(chunks) >= 1
    assert classify_doc_type("API Endpoint Guide", "confluence") == "api_docs"
    assert classify_doc_type("Runbook for incidents", "confluence") == "runbook"
    print("✅ test_text_processing passed")

def test_embedding_fallback():
    from embedding_pipeline.embedder import _hash_embedding
    emb = _hash_embedding("test query")
    assert len(emb) == 1024
    import numpy as np
    assert abs(np.linalg.norm(emb) - 1.0) < 0.01  # unit normalized
    # deterministic
    emb2 = _hash_embedding("test query")
    assert emb == emb2
    print("✅ test_embedding_fallback passed")

def test_bm25():
    from vector_search.hybrid import BM25
    bm25 = BM25()
    docs = [{"chunk_id":"1","chunk_text":"ride events pipeline kafka ingestion"},
            {"chunk_id":"2","chunk_text":"payment processing transactions billing"},
            {"chunk_id":"3","chunk_text":"driver earnings daily aggregation"}]
    bm25.fit(docs)
    results = bm25.search("ride events pipeline", top_k=2)
    assert results[0]["chunk_id"] == "1"
    print("✅ test_bm25 passed")

def test_hybrid_search():
    from vector_search.hybrid import hybrid_search
    vec = [{"chunk_id":"a","chunk_text":"alpha","score":0.9},{"chunk_id":"b","chunk_text":"beta","score":0.8}]
    bm25 = [{"chunk_id":"b","chunk_text":"beta","bm25_score":5.0},{"chunk_id":"c","chunk_text":"gamma","bm25_score":3.0}]
    results = hybrid_search(vec, bm25, top_k=3)
    assert len(results) <= 3
    assert all("rank" in r for r in results)
    print("✅ test_hybrid_search passed")

def test_intent_classifier():
    from agent_layer.agent import IntentClassifier
    clf = IntentClassifier()
    assert clf.classify("What is the schema of ride_events?") == "sql_query"
    assert clf.classify("Show incidents for payments") == "log_search"
    assert clf.classify("Upstream lineage for driver_earnings") == "lineage"
    assert clf.classify("How does the matching engine work?") == "doc_search"
    assert clf.classify("SLA for ride-events pipeline") == "metadata_lookup"
    print("✅ test_intent_classifier passed")

def run_all_tests():
    tests = [test_synthetic_data_generation, test_text_processing,
             test_embedding_fallback, test_bm25, test_hybrid_search, test_intent_classifier]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"❌ {t.__name__} FAILED: {e}")
            failed += 1
    print(f"\nResults: {passed} passed, {failed} failed out of {len(tests)} tests")

if __name__ == "__main__":
    run_all_tests()
