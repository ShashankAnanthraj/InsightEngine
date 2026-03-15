"""Insight Engine — MLOps Lifecycle Management."""
import mlflow
from mlflow.tracking import MlflowClient
from typing import Dict, List, Optional

EXPERIMENT_BASE = "/Shared/insight-engine-models"

class MLOpsManager:
    """Manages model lifecycle: experiments, registry, versioning, promotion."""

    def __init__(self, catalog="insight_engine"):
        self.catalog = catalog
        self.client = MlflowClient()

    def list_experiments(self) -> List[Dict]:
        """List all Insight Engine experiments."""
        exps = self.client.search_experiments(filter_string=f"name LIKE '{EXPERIMENT_BASE}%'")
        return [{"name": e.name, "id": e.experiment_id, "lifecycle": e.lifecycle_stage} for e in exps]

    def get_best_run(self, experiment_name: str, metric: str = "f1_weighted") -> Optional[Dict]:
        """Get the best run from an experiment by metric."""
        exp = self.client.get_experiment_by_name(experiment_name)
        if not exp: return None
        runs = self.client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=[f"metrics.{metric} DESC"], max_results=1)
        if not runs: return None
        r = runs[0]
        return {"run_id": r.info.run_id, "metrics": r.data.metrics, "params": r.data.params}

    def register_model(self, run_id: str, model_name: str) -> str:
        """Register a model from an MLflow run to Unity Catalog."""
        uc_name = f"{self.catalog}.models.{model_name}"
        try:
            result = mlflow.register_model(f"runs:/{run_id}/model", uc_name)
            return result.version
        except Exception as e:
            return f"Error: {e}"

    def promote_model(self, model_name: str, version: str, alias: str = "production"):
        """Set alias on a model version (staging, production, archived)."""
        uc_name = f"{self.catalog}.models.{model_name}"
        try:
            self.client.set_registered_model_alias(uc_name, alias, version)
            return True
        except Exception as e:
            return False

    def track_embedding_version(self, version: str, model_name: str, dim: int, run_id: Optional[str] = None):
        """Track embedding model version in MLflow."""
        mlflow.set_experiment(f"{EXPERIMENT_BASE}/embedding-versions")
        with mlflow.start_run(run_name=f"embedding-{version}"):
            mlflow.log_params({"embedding_model": model_name, "embedding_dim": dim, "version": version})
            if run_id:
                mlflow.log_param("source_run_id", run_id)

    def track_prompt_version(self, template_name: str, template_text: str, version: str):
        """Track prompt template versions."""
        mlflow.set_experiment(f"{EXPERIMENT_BASE}/prompt-versions")
        with mlflow.start_run(run_name=f"{template_name}-{version}"):
            mlflow.log_params({"template_name": template_name, "version": version})
            mlflow.log_text(template_text, f"prompts/{template_name}.txt")

    def get_model_lineage(self, model_name: str) -> List[Dict]:
        """Get version history for a registered model."""
        uc_name = f"{self.catalog}.models.{model_name}"
        try:
            versions = self.client.search_model_versions(f"name=\'{uc_name}\'")
            return [{"version": v.version, "status": v.status, "run_id": v.run_id,
                     "created": str(v.creation_timestamp)} for v in versions]
        except Exception:
            return []
