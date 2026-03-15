# Databricks notebook source
# MAGIC %md
# MAGIC # 14 — Streamlit Application Deployment
# MAGIC ## Insight Engine · User Interface
# MAGIC
# MAGIC Deploy the Insight Engine chat UI as a **Databricks App**.
# MAGIC
# MAGIC ### Features
# MAGIC * Multi-turn conversational interface
# MAGIC * Source citations with relevance scores
# MAGIC * Tool execution visibility
# MAGIC * Real-time dashboard
# MAGIC * Role-based access control

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
PROJECT_ROOT = "/Workspace/Users/cdpdev@decisionminds.com/Shashank Anantharaju/InsightEngine"
APP_DIR = f"{PROJECT_ROOT}/ui"
APP_NAME = "insight-engine"

import os
print(f"App directory: {APP_DIR}")
print(f"Files:")
for f in os.listdir(APP_DIR):
    size = os.path.getsize(f"{APP_DIR}/{f}")
    print(f"  {f}: {size:,} bytes")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deployment Steps
# MAGIC
# MAGIC ### Option 1: Databricks Apps UI
# MAGIC 1. Navigate to **Compute → Apps** in your Databricks workspace
# MAGIC 2. Click **Create App**
# MAGIC 3. Name: `insight-engine`
# MAGIC 4. Source code path: point to the `ui/` directory
# MAGIC 5. Click **Deploy**
# MAGIC
# MAGIC ### Option 2: Databricks CLI
# MAGIC ```bash
# MAGIC # Install CLI
# MAGIC pip install databricks-cli
# MAGIC
# MAGIC # Deploy app
# MAGIC databricks apps create insight-engine \
# MAGIC   --source-code-path /Workspace/Users/cdpdev@decisionminds.com/Shashank Anantharaju/InsightEngine/ui/
# MAGIC ```
# MAGIC
# MAGIC ### Option 3: SDK
# MAGIC ```python
# MAGIC from databricks.sdk import WorkspaceClient
# MAGIC w = WorkspaceClient()
# MAGIC w.apps.create(name="insight-engine", ...)
# MAGIC ```

# COMMAND ----------

# ── Verify app files ───────────────────────────────────────────
required_files = ["app.py", "app.yaml", "requirements.txt"]
for f in required_files:
    path = f"{APP_DIR}/{f}"
    exists = os.path.exists(path)
    print(f"  {'✅' if exists else '❌'} {f}: {'found' if exists else 'MISSING'}")

print(f"\n✅ App ready for deployment at: {APP_DIR}")