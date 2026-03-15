"""Insight Engine — Model Training Pipeline (Intent, DocType, Reranker)."""
import mlflow
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from typing import Dict, Tuple

EXPERIMENT_BASE = "/Shared/insight-engine-models"

class IntentClassifierTrainer:
    """Train intent classification model on query data."""

    def __init__(self, experiment_name=f"{EXPERIMENT_BASE}/intent-classifier"):
        self.experiment_name = experiment_name
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

    def generate_training_data(self, n_per_class=200) -> Tuple[list, list]:
        templates = {
            "sql_query": ["What is the schema of {}","Show columns in {}","Describe table {}","What data type is {} column","List fields in {}"],
            "doc_search": ["How does {} work","What is {}","Find documentation about {}","Explain the {} architecture","Show me the {} guide"],
            "metadata_lookup": ["What is the SLA for {}","Who owns {} pipeline","Show schedule for {}","Status of {} job","Freshness of {}"],
            "log_search": ["Show incidents for {}","Search Slack for {}","Find Jira tickets about {}","Recent errors in {}","Alert history for {}"],
            "lineage": ["What feeds into {}","Upstream of {}","Downstream dependencies of {}","Lineage for {}","What depends on {}"],
        }
        entities = ["ride_events","payments","driver_earnings","user_service","pricing","fraud_detection"]
        texts, labels = [], []
        import random
        for label, tmps in templates.items():
            for _ in range(n_per_class):
                texts.append(random.choice(tmps).format(random.choice(entities)))
                labels.append(label)
        return texts, labels

    def train(self) -> Dict:
        mlflow.set_experiment(self.experiment_name)
        texts, labels = self.generate_training_data()
        X = self.vectorizer.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

        models = {
            "logistic_regression": LogisticRegression(max_iter=1000),
            "random_forest": RandomForestClassifier(n_estimators=100),
            "gradient_boosting": GradientBoostingClassifier(n_estimators=100),
        }
        best_model, best_f1, best_name = None, 0, ""
        for name, model in models.items():
            with mlflow.start_run(run_name=name):
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = accuracy_score(y_test, preds)
                f1 = f1_score(y_test, preds, average="weighted")
                mlflow.log_params({"model_type": name, "n_features": X.shape[1]})
                mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1})
                mlflow.sklearn.log_model(model, "model")
                if f1 > best_f1:
                    best_model, best_f1, best_name = model, f1, name

        return {"best_model": best_name, "best_f1": round(best_f1, 4), "n_train": X_train.shape[0], "n_test": X_test.shape[0]}


class DocTypeClassifierTrainer:
    """Train document type classifier."""

    def __init__(self, experiment_name=f"{EXPERIMENT_BASE}/doc-type-classifier"):
        self.experiment_name = experiment_name
        self.vectorizer = TfidfVectorizer(max_features=3000)

    def train(self, texts, labels) -> Dict:
        mlflow.set_experiment(self.experiment_name)
        X = self.vectorizer.fit_transform(texts)
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
        with mlflow.start_run(run_name="tfidf-lr"):
            model = LogisticRegression(max_iter=500)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average="weighted")
            mlflow.log_metrics({"accuracy": acc, "f1_weighted": f1})
            mlflow.sklearn.log_model(model, "model")
        return {"accuracy": round(acc, 4), "f1": round(f1, 4)}


class SemanticRerankerTrainer:
    """Train a reranker model for improving retrieval results."""

    def __init__(self, experiment_name=f"{EXPERIMENT_BASE}/semantic-reranker"):
        self.experiment_name = experiment_name

    def train(self, features, labels) -> Dict:
        mlflow.set_experiment(self.experiment_name)
        X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
        with mlflow.start_run(run_name="gb-reranker"):
            model = GradientBoostingClassifier(n_estimators=200, max_depth=5)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            mlflow.log_metrics({"accuracy": acc})
            mlflow.sklearn.log_model(model, "model")
        return {"accuracy": round(acc, 4)}
