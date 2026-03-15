# Databricks notebook source
# MAGIC %md
# MAGIC # 09 — Model Training Pipelines
# MAGIC ## Insight Engine · ML Training
# MAGIC
# MAGIC Trains ML models for platform intelligence:
# MAGIC 1. **Query Intent Classifier** — route queries to correct tools
# MAGIC 2. **Document Classifier** — categorize document types
# MAGIC 3. **Semantic Reranker** — improve retrieval ranking

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import mlflow, mlflow.sklearn
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline

CATALOG = "insight_engine"
EXPERIMENT_NAME = "/Shared/insight-engine-models"
mlflow.set_experiment(EXPERIMENT_NAME)
spark.sql(f"USE CATALOG {CATALOG}")
print(f"MLflow experiment: {EXPERIMENT_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Query Intent Classification

# COMMAND ----------

# ── Generate training data for intent classification ───────────
intent_examples = {
    "documentation": [
        "Where is the documentation for the payments pipeline?",
        "Show me the runbook for Kafka consumer lag",
        "How do I onboard as a data engineer?",
        "Where is the API documentation?",
        "Find the architecture guide for ride events",
        "What does the Delta optimization runbook say?",
        "Guide for setting up Databricks workspace",
        "Documentation for the surge pricing model",
    ] * 5,  # Augment by repetition
    "schema": [
        "Show the schema for driver_earnings table",
        "What columns are in ride_metrics?",
        "What type is the amount column in payments?",
        "Show me the table definition for ride_events",
        "What is the schema of analytics.gold.payment_summary?",
        "List columns in demand_features",
        "What data type is ride_id?",
        "Describe the payments_clean table",
    ] * 5,
    "pipeline": [
        "What is the SLA for the ride events pipeline?",
        "Which Spark job generates driver_earnings?",
        "What is the schedule for the payments pipeline?",
        "Who owns the ride events pipeline?",
        "What is the health status of the surge pricing pipeline?",
        "How often does the driver earnings job run?",
        "What is the freshness of the ride_metrics table?",
        "Show pipeline metadata for payments",
    ] * 5,
    "incident": [
        "Were there any recent incidents with payments?",
        "What errors occurred in the ride events pipeline?",
        "Show me SLA breaches from last week",
        "Any data quality issues in driver_earnings?",
        "What was the root cause of the last outage?",
        "Find Jira tickets about pipeline failures",
        "Recent alerts about data corruption",
        "Status of open incidents",
    ] * 5,
}

# Build training dataframe
train_data = []
for label, texts in intent_examples.items():
    for text in texts:
        # Add slight variation
        train_data.append({"query": text, "intent": label})
        train_data.append({"query": text.lower(), "intent": label})

train_pdf = pd.DataFrame(train_data).drop_duplicates()
print(f"Training samples: {len(train_pdf)}")
print(train_pdf["intent"].value_counts().to_string())

# COMMAND ----------

# ── Train intent classification models ──────────────────────────
X = train_pdf["query"]
y = train_pdf["intent"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "LogisticRegression": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, multi_class="multinomial"))
    ]),
    "RandomForest": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
    ]),
    "GradientBoosting": Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", GradientBoostingClassifier(n_estimators=100, random_state=42))
    ]),
}

results = {}
for name, pipe in models.items():
    with mlflow.start_run(run_name=f"intent_{name}"):
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        
        mlflow.log_params({"model": name, "task": "intent_classification"})
        mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1})
        mlflow.sklearn.log_model(pipe, "model")
        
        results[name] = {"accuracy": acc, "f1": f1}
        print(f"{name:25s} Acc: {acc:.4f}  F1: {f1:.4f}")

# Champion
best = max(results, key=lambda k: results[k]["f1"])
print(f"\n🏆 Champion intent model: {best} (F1: {results[best]['f1']:.4f})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Document Type Classification

# COMMAND ----------

# ── Train document classifier ──────────────────────────────────
docs_pdf = spark.table(f"{CATALOG}.silver.documents").toPandas()

# Use title + content snippet for classification
docs_pdf["text_input"] = docs_pdf["title"].fillna("") + " " + docs_pdf["content_clean"].fillna("").str[:500]
docs_pdf = docs_pdf[docs_pdf["doc_type"] != "unknown"]

X_doc = docs_pdf["text_input"]
y_doc = docs_pdf["doc_type"]

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_doc, y_doc, test_size=0.2, random_state=42)

with mlflow.start_run(run_name="doc_classifier_lr"):
    doc_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000, multi_class="multinomial"))
    ])
    doc_pipe.fit(X_train_d, y_train_d)
    y_pred_d = doc_pipe.predict(X_test_d)
    
    acc = accuracy_score(y_test_d, y_pred_d)
    f1 = f1_score(y_test_d, y_pred_d, average="weighted")
    
    mlflow.log_params({"model": "LogisticRegression", "task": "doc_classification"})
    mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1})
    mlflow.sklearn.log_model(doc_pipe, "model")
    
    print(f"Document classifier — Acc: {acc:.4f}  F1: {f1:.4f}")
    print(classification_report(y_test_d, y_pred_d))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Semantic Reranker (Cross-Encoder Simulation)

# COMMAND ----------

# ── Train reranking model ───────────────────────────────────────
# Simulates a cross-encoder reranker using features from query-doc pairs

# Generate training pairs from retrieval results
pairs = []
chunks_pdf = spark.table(f"{CATALOG}.silver.document_chunks").toPandas()

for query_text, intent in intent_examples.items():
    for example in intent[:3]:
        for _, chunk in chunks_pdf.sample(n=min(5, len(chunks_pdf)), random_state=42).iterrows():
            # Simple relevance: keyword overlap
            query_words = set(example.lower().split())
            chunk_words = set(chunk["chunk_text"].lower().split())
            overlap = len(query_words & chunk_words) / max(len(query_words), 1)
            
            relevance = 2 if overlap > 0.3 else 1 if overlap > 0.1 else 0
            
            pairs.append({
                "query": example,
                "chunk": chunk["chunk_text"][:200],
                "query_len": len(example.split()),
                "chunk_len": len(chunk["chunk_text"].split()),
                "word_overlap": overlap,
                "relevance": relevance,
            })

pairs_pdf = pd.DataFrame(pairs)

X_rerank = pairs_pdf[["query_len", "chunk_len", "word_overlap"]]
y_rerank = pairs_pdf["relevance"]

with mlflow.start_run(run_name="reranker_gbm"):
    reranker = GradientBoostingClassifier(n_estimators=50, random_state=42)
    reranker.fit(X_rerank, y_rerank)
    
    y_pred_r = reranker.predict(X_rerank)
    acc = accuracy_score(y_rerank, y_pred_r)
    
    mlflow.log_params({"model": "GBM", "task": "reranking"})
    mlflow.log_metrics({"accuracy": acc})
    mlflow.sklearn.log_model(reranker, "model")
    
    print(f"Reranker — Training Acc: {acc:.4f}")
    print(f"Feature importances: {dict(zip(X_rerank.columns, reranker.feature_importances_.round(3)))}")

# COMMAND ----------

print("\n✅ All model training complete. Check MLflow experiments at:")
print(f"   {EXPERIMENT_NAME}")