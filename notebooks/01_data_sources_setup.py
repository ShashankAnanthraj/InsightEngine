# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Data Sources Setup
# MAGIC ## Insight Engine · Synthetic Enterprise Data Generation
# MAGIC
# MAGIC Generates realistic enterprise knowledge datasets:
# MAGIC * Confluence documentation (80 docs)
# MAGIC * Slack engineering messages (500 msgs)
# MAGIC * GitHub repository files (120 files)
# MAGIC * Jira tickets (200 tickets)
# MAGIC * Data warehouse / pipeline metadata (150 entities)

# COMMAND ----------

# ── Configuration ──────────────────────────────────────────────
import uuid, random, json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from pyspark.sql.functions import *

CATALOG = "insight_engine"
spark.sql(f"USE CATALOG {CATALOG}")

def uid(): return str(uuid.uuid4())[:12]
def ts(days_ago_max=365):
    return datetime.now() - timedelta(days=random.randint(0, days_ago_max),
                                       hours=random.randint(0,23),
                                       minutes=random.randint(0,59))
print("Data generation utilities ready.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Confluence Documentation

# COMMAND ----------

# ── Confluence Documents ────────────────────────────────────────
confluence_docs = []
topics = {
    "Data Pipeline Architecture": [
        ("Ride Events Ingestion Pipeline", "## Overview\nThe ride events pipeline ingests real-time ride data from Kafka topics into Delta Lake.\n\n## Architecture\n- Source: Kafka topic `ride-events-v2`\n- Ingestion: Structured Streaming with Auto Loader\n- Bronze: `analytics.bronze.ride_events`\n- Silver: `analytics.silver.ride_events_cleaned`\n- Gold: `analytics.gold.ride_metrics`\n\n## SLA\n- Latency: < 5 minutes end-to-end\n- Freshness: Updated every 2 minutes\n\n## Owner\nData Platform Team (data-platform@company.com)"),
        ("Payments Ingestion Pipeline", "## Overview\nThe payments pipeline processes all payment transactions including rider charges and driver payouts.\n\n## Data Flow\n1. Payment Gateway API → Kafka `payments-v3`\n2. Structured Streaming → `analytics.bronze.payments`\n3. Deduplication + validation → `analytics.silver.payments_clean`\n4. Aggregation → `analytics.gold.payment_summary`\n\n## Schema\n| Column | Type | Description |\n|--------|------|-------------|\n| payment_id | STRING | Unique ID |\n| rider_id | STRING | Rider reference |\n| amount | DOUBLE | Payment amount |\n| currency | STRING | ISO currency |\n| status | STRING | completed/failed/pending |\n\n## Monitoring\n- Alert if error rate > 1%\n- PagerDuty escalation after 15 min"),
        ("Driver Earnings Pipeline", "## Overview\nCalculates driver earnings from completed rides, tips, and bonuses.\n\n## Source Tables\n- `analytics.silver.ride_events_cleaned`\n- `analytics.silver.payments_clean`\n- `analytics.silver.driver_bonuses`\n\n## Output\n- `analytics.gold.driver_earnings` — daily driver earnings\n- `analytics.gold.driver_earnings_weekly` — weekly aggregates\n\n## Schedule\n- Daily at 02:00 UTC\n- Backfill window: 3 days\n\n## Spark Job\n- Job ID: `spark-job-driver-earnings-daily`\n- Cluster: `prod-etl-large`\n- Avg runtime: 45 minutes"),
        ("Surge Pricing Model Pipeline", "## Overview\nReal-time surge pricing model that adjusts fares based on supply/demand.\n\n## Architecture\n- Input: streaming ride requests + driver locations\n- Model: XGBoost regression, served via Model Serving\n- Output: surge multiplier (1.0x - 3.5x)\n\n## Feature Tables\n- `ml.features.demand_features`\n- `ml.features.supply_features`\n- `ml.features.geo_features`\n\n## Endpoint\n- `surge-pricing-v2` on Databricks Model Serving"),
    ],
    "Platform Runbooks": [
        ("Kafka Consumer Lag Runbook", "## Symptom\nKafka consumer lag exceeding threshold (> 10,000 messages).\n\n## Diagnosis\n1. Check consumer group status: `kafka-consumer-groups.sh --describe`\n2. Verify Spark streaming checkpoint: `/checkpoints/ride-events/`\n3. Check cluster health on Databricks\n\n## Resolution\n1. Scale up streaming cluster workers\n2. If stuck offset: reset to latest with `--reset-offsets`\n3. Restart streaming job from Databricks Workflows\n\n## Escalation\n- L1: On-call data engineer\n- L2: Platform team lead\n- L3: Infrastructure team"),
        ("Delta Table Optimization Runbook", "## When to Optimize\n- Small files > 1000 in a partition\n- Query performance degradation > 20%\n\n## Steps\n```sql\nOPTIMIZE analytics.gold.ride_metrics ZORDER BY (city, date);\nVACUUM analytics.gold.ride_metrics RETAIN 168 HOURS;\n```\n\n## Monitoring\n- Check `DESCRIBE DETAIL` for file metrics\n- Target: < 50 files per partition, ~128MB each"),
        ("Incident Response: Data Quality Alert", "## Alert Triggered\nData quality check failed on `analytics.silver.payments_clean`.\n\n## Steps\n1. Check DQ dashboard: `/dashboards/data-quality`\n2. Identify failing expectations\n3. Check Bronze source for schema drift\n4. If upstream issue: page source team\n5. If transformation bug: rollback Silver table\n\n## Rollback\n```sql\nRESTORE TABLE analytics.silver.payments_clean TO VERSION AS OF 42;\n```"),
    ],
    "Architecture Decisions": [
        ("ADR-001: Delta Lake as Storage Layer", "## Status: Accepted\n## Context\nNeed unified storage for batch and streaming workloads.\n## Decision\nAdopt Delta Lake for all data storage.\n## Consequences\n- ACID transactions for all tables\n- Time travel for auditing\n- Unified batch/streaming\n- Vendor lock-in to Databricks ecosystem"),
        ("ADR-002: Medallion Architecture", "## Status: Accepted\n## Context\nNeed standardized data quality tiers.\n## Decision\nImplement Bronze-Silver-Gold medallion architecture.\n## Consequences\n- Clear data quality contracts\n- Incremental processing between layers\n- Storage overhead for multiple copies"),
        ("ADR-003: Unity Catalog for Governance", "## Status: Accepted\n## Context\nNeed centralized access control and data discovery.\n## Decision\nAdopt Unity Catalog for all catalogs, schemas, and tables.\n## Consequences\n- Centralized RBAC\n- Cross-workspace data sharing\n- Lineage tracking built-in"),
    ],
    "API Documentation": [
        ("Internal Analytics API v2", "## Base URL\n`https://api.internal.company.com/analytics/v2`\n\n## Endpoints\n- `GET /rides/summary?city={city}&date={date}`\n- `GET /drivers/earnings?driver_id={id}`\n- `POST /reports/generate`\n\n## Authentication\nBearer token via OAuth2.\n\n## Rate Limits\n- 1000 requests/minute per service account"),
        ("Data Platform Self-Service API", "## Overview\nAPI for teams to provision datasets and manage pipelines.\n\n## Endpoints\n- `POST /datasets/register` — register new dataset\n- `GET /datasets/{id}/schema` — get schema\n- `POST /pipelines/trigger/{name}` — trigger pipeline run\n- `GET /pipelines/{name}/status` — check pipeline status"),
    ],
    "Onboarding Guides": [
        ("New Data Engineer Onboarding", "## Week 1\n- Set up Databricks workspace access\n- Clone `data-platform` repo\n- Read ADR-001, ADR-002, ADR-003\n\n## Week 2\n- Shadow ride events pipeline\n- Write your first Silver transformation\n\n## Week 3\n- Implement a Gold aggregation table\n- Write data quality expectations\n\n## Resources\n- Confluence space: Data Platform\n- Slack: #data-engineering, #data-platform-help"),
        ("ML Engineer Onboarding", "## Prerequisites\n- Databricks workspace access\n- MLflow familiarity\n\n## Week 1\n- Explore feature tables in `ml.features`\n- Run sample model training notebook\n\n## Week 2\n- Register model in Unity Catalog\n- Deploy to Model Serving endpoint\n\n## Key Resources\n- ML Platform wiki\n- #ml-engineering Slack channel"),
    ],
}

for category, docs in topics.items():
    for title, content in docs:
        confluence_docs.append({
            "doc_id": uid(),
            "source_system": "confluence",
            "title": title,
            "content": content,
            "author": random.choice(["alice@co.com","bob@co.com","charlie@co.com","dana@co.com","eve@co.com"]),
            "created_at": ts(400),
            "updated_at": ts(60),
            "url": f"https://confluence.company.com/display/DATA/{title.replace(' ','+') }",
            "tags": [category.lower().replace(' ','_'), "documentation"],
            "metadata": {"space": "DATA", "category": category},
            "access_level": random.choice(["internal","internal","internal","restricted"]),
        })

# Add extra runbook docs to reach ~80
extra_systems = ["user-service","notification-engine","geo-service","matching-engine",
                 "eta-prediction","fraud-detection","pricing-service","search-service",
                 "analytics-api","auth-service","billing-service","driver-app-backend"]
for sys in extra_systems:
    for doc_type in ["architecture","deployment","monitoring","troubleshooting"]:
        confluence_docs.append({
            "doc_id": uid(), "source_system": "confluence",
            "title": f"{sys.replace('-',' ').title()} — {doc_type.title()} Guide",
            "content": f"## {sys.replace('-',' ').title()} {doc_type.title()}\n\nThis document covers the {doc_type} aspects of the {sys} service.\n\n### Components\n- Primary service: `{sys}`\n- Database: `{sys.replace('-','_')}_db`\n- Queue: `{sys}-events` Kafka topic\n\n### Contacts\n- Owner: {sys.split('-')[0]}-team@company.com\n- On-call: PagerDuty schedule `{sys}-oncall`",
            "author": random.choice(["alice@co.com","bob@co.com","charlie@co.com"]),
            "created_at": ts(400), "updated_at": ts(90),
            "url": f"https://confluence.company.com/display/ENG/{sys}-{doc_type}",
            "tags": [sys, doc_type, "engineering"],
            "metadata": {"space": "ENG", "service": sys},
            "access_level": "internal",
        })

conf_df = spark.createDataFrame(pd.DataFrame(confluence_docs))
conf_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.raw_documents")
print(f"✅ bronze.raw_documents: {conf_df.count()} documents")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Slack Messages

# COMMAND ----------

# ── Slack Messages ──────────────────────────────────────────────
channels = {
    "data-engineering": ["pipeline failed", "schema change", "backfill needed", "new table", "optimization"],
    "data-platform-help": ["access request", "how to query", "table not found", "permissions", "catalog"],
    "ml-engineering": ["model training", "feature store", "model serving", "experiment", "drift detected"],
    "incidents": ["outage", "data quality", "SLA breach", "rollback", "hotfix"],
    "general-eng": ["deployment", "code review", "architecture", "RFC", "standup"],
}

templates = {
    "data-engineering": [
        "The {table} pipeline failed at {time}. Error: {error}. Investigating now.",
        "Heads up — schema change on `{table}`. New column `{col}` added. Downstream jobs may need updates.",
        "Backfill completed for `{table}` from {date1} to {date2}. {rows}M rows reprocessed.",
        "Just deployed the new {pipeline} pipeline. Monitoring for the next hour.",
        "OPTIMIZE on `{table}` reduced file count from {n1} to {n2}. Query time improved by {pct}%.",
        "FYI: `{table}` SLA was missed by {mins} minutes today. Root cause: upstream Kafka lag.",
    ],
    "data-platform-help": [
        "How do I get access to the `{table}` table? I need it for the {project} project.",
        "Where can I find the schema for `analytics.gold.{entity}`?",
        "Is there documentation for the {pipeline} pipeline? I can't find it on Confluence.",
        "Getting permission denied on `{table}`. Can someone check my Unity Catalog grants?",
    ],
    "ml-engineering": [
        "Model `{model}` training completed. AUC: {auc}. Promoting to staging.",
        "Feature table `ml.features.{feature}` updated with {n} new features.",
        "Drift detected on `{model}` endpoint. Retraining job triggered.",
        "New experiment `{exp}` logged in MLflow. Comparing 3 architectures.",
    ],
    "incidents": [
        "🔴 INCIDENT: `{table}` data quality check failed. {n} null records in critical column `{col}`.",
        "⚠️ SLA BREACH: `{pipeline}` pipeline exceeded {sla}-minute SLA by {mins} minutes.",
        "Rollback initiated on `{table}` to version {ver}. Investigating data corruption.",
        "✅ RESOLVED: {pipeline} pipeline back to normal. Root cause: {cause}.",
    ],
    "general-eng": [
        "RFC posted for {topic}. Please review by EOW: {url}",
        "Code review needed for PR #{pr}: {desc}",
    ],
}

tables = ["analytics.gold.ride_metrics","analytics.silver.payments_clean","analytics.gold.driver_earnings",
          "analytics.bronze.ride_events","ml.features.demand_features","analytics.gold.payment_summary"]
pipelines_list = ["ride-events","payments","driver-earnings","surge-pricing","fraud-detection","user-events"]
models_list = ["surge-pricing-v2","fraud-detector-v3","eta-predictor-v1","demand-forecast-v2"]
users = [("U001","alice"),("U002","bob"),("U003","charlie"),("U004","dana"),("U005","eve"),
         ("U006","frank"),("U007","grace"),("U008","henry")]

slack_msgs = []
for _ in range(500):
    ch = random.choice(list(channels.keys()))
    template = random.choice(templates.get(ch, templates["general-eng"]))
    user = random.choice(users)
    msg_text = template.format(
        table=random.choice(tables), pipeline=random.choice(pipelines_list),
        model=random.choice(models_list), time="02:34 UTC", error="NullPointerException in transform stage",
        col=random.choice(["payment_id","rider_id","amount","timestamp","driver_id"]),
        date1="2026-01-01", date2="2026-02-01", rows=random.randint(1,50),
        n1=random.randint(500,2000), n2=random.randint(20,80), pct=random.randint(15,60),
        mins=random.randint(5,120), entity=random.choice(["driver_earnings","ride_metrics","payment_summary"]),
        project=random.choice(["Q1 analytics","growth dashboard","ML retraining"]),
        feature=random.choice(["demand","supply","geo","pricing"]),
        n=random.randint(5,50), auc=round(random.uniform(0.82,0.96),3),
        exp=f"exp-{random.randint(100,999)}", sla=random.choice([5,10,15,30]),
        ver=random.randint(1,100), cause=random.choice(["Kafka broker restart","upstream schema change","OOM on worker"]),
        topic=random.choice(["streaming migration","catalog restructure","new ML platform"]),
        url="https://docs.google.com/document/d/xxx", pr=random.randint(1000,9999),
        desc=random.choice(["Add retry logic","Fix null handling","Update schema"]),
    )
    slack_msgs.append({
        "message_id": uid(), "channel_id": f"C{random.randint(100,999)}",
        "channel_name": ch, "user_id": user[0], "user_name": user[1],
        "content": msg_text, "thread_ts": f"17{random.randint(10000000,99999999)}.{random.randint(100000,999999)}",
        "reactions": random.sample(["👍","🔥","👀","✅","🚀","⚠️","🔴"], k=random.randint(0,3)),
        "attachments": [], "timestamp": ts(90),
    })

slack_df = spark.createDataFrame(pd.DataFrame(slack_msgs))
slack_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.raw_slack_messages")
print(f"✅ bronze.raw_slack_messages: {slack_df.count()} messages")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. GitHub Repositories

# COMMAND ----------

# ── GitHub Repository Files ─────────────────────────────────────
repos = {
    "data-platform": {
        "pipelines/ride_events/main.py": "from pyspark.sql import SparkSession\nfrom pyspark.sql.functions import *\n\ndef run_ride_events_pipeline():\n    spark = SparkSession.builder.getOrCreate()\n    # Read from Kafka\n    df = (spark.readStream.format('kafka')\n          .option('kafka.bootstrap.servers', 'kafka:9092')\n          .option('subscribe', 'ride-events-v2')\n          .load())\n    # Write to Bronze\n    (df.writeStream.format('delta')\n       .outputMode('append')\n       .option('checkpointLocation', '/checkpoints/ride-events/')\n       .toTable('analytics.bronze.ride_events'))\n",
        "pipelines/payments/main.py": "from pyspark.sql import SparkSession\nfrom pyspark.sql.functions import *\n\ndef run_payments_pipeline():\n    spark = SparkSession.builder.getOrCreate()\n    bronze = spark.table('analytics.bronze.payments')\n    # Deduplication\n    silver = bronze.dropDuplicates(['payment_id'])\n    silver = silver.filter(col('amount') > 0)\n    silver.write.format('delta').mode('overwrite').saveAsTable('analytics.silver.payments_clean')\n",
        "pipelines/driver_earnings/main.py": "# Driver earnings aggregation\nfrom pyspark.sql import SparkSession\nfrom pyspark.sql.functions import *\n\ndef calculate_driver_earnings():\n    spark = SparkSession.builder.getOrCreate()\n    rides = spark.table('analytics.silver.ride_events_cleaned')\n    payments = spark.table('analytics.silver.payments_clean')\n    # Join and aggregate\n    earnings = (rides.join(payments, 'ride_id')\n                .groupBy('driver_id', 'date')\n                .agg(sum('amount').alias('total_earnings'),\n                     count('ride_id').alias('ride_count')))\n    earnings.write.format('delta').mode('overwrite').saveAsTable('analytics.gold.driver_earnings')\n",
        "configs/pipeline_config.yaml": "ride_events:\n  source: kafka\n  topic: ride-events-v2\n  checkpoint: /checkpoints/ride-events/\n  sla_minutes: 5\n\npayments:\n  source: kafka\n  topic: payments-v3\n  checkpoint: /checkpoints/payments/\n  sla_minutes: 10\n\ndriver_earnings:\n  schedule: '0 2 * * *'\n  sla_minutes: 60\n",
        "README.md": "# Data Platform\n\nMonorepo for all data pipelines.\n\n## Pipelines\n- ride_events: Real-time ride ingestion\n- payments: Payment processing\n- driver_earnings: Daily earnings aggregation\n\n## Setup\n```bash\npip install -r requirements.txt\ndatabricks jobs create --json configs/job_config.json\n```\n",
    },
    "ml-platform": {
        "models/surge_pricing/train.py": "import mlflow\nfrom xgboost import XGBRegressor\n\ndef train_surge_model():\n    mlflow.set_experiment('/Shared/surge-pricing')\n    with mlflow.start_run():\n        model = XGBRegressor(n_estimators=300)\n        # Training code here\n        mlflow.xgboost.log_model(model, 'model')\n",
        "models/fraud_detection/train.py": "import mlflow\nfrom sklearn.ensemble import IsolationForest\n\ndef train_fraud_model():\n    mlflow.set_experiment('/Shared/fraud-detection')\n    # Isolation forest for anomaly detection\n",
        "features/demand_features.py": "# Feature engineering for demand prediction\nfrom pyspark.sql.functions import *\n\ndef compute_demand_features(spark):\n    rides = spark.table('analytics.silver.ride_events_cleaned')\n    features = (rides.groupBy('city', 'hour')\n                .agg(count('*').alias('ride_count'),\n                     avg('surge_multiplier').alias('avg_surge')))\n    features.write.format('delta').mode('overwrite').saveAsTable('ml.features.demand_features')\n",
        "README.md": "# ML Platform\n\nMachine learning models and feature engineering.\n\n## Models\n- surge_pricing: XGBoost regression for dynamic pricing\n- fraud_detection: Isolation Forest anomaly detection\n- eta_prediction: Neural network for ETA estimation\n",
    },
}

github_files = []
for repo_name, files in repos.items():
    for path, content in files.items():
        lang = "python" if path.endswith(".py") else "yaml" if path.endswith(".yaml") else "markdown"
        github_files.append({
            "repo_id": uid(), "repo_name": repo_name, "file_path": path,
            "file_content": content, "language": lang, "branch": "main",
            "last_commit": uid(), "last_author": random.choice(["alice","bob","charlie","dana"]),
            "commit_date": ts(30),
            "readme_content": files.get("README.md", "") if path == "README.md" else "",
        })

# Add more generic repo files
for i in range(80):
    svc = random.choice(extra_systems)
    github_files.append({
        "repo_id": uid(), "repo_name": svc,
        "file_path": random.choice([f"src/{svc.replace('-','_')}/main.py", f"src/{svc.replace('-','_')}/config.py",
                                     f"tests/test_{svc.replace('-','_')}.py", f"deploy/Dockerfile", f"README.md"]),
        "file_content": f"# {svc} service code\nimport logging\nlogger = logging.getLogger('{svc}')\n\nclass {svc.replace('-','').title()}Service:\n    def __init__(self):\n        self.name = '{svc}'\n",
        "language": "python", "branch": "main",
        "last_commit": uid(), "last_author": random.choice(["alice","bob","charlie"]),
        "commit_date": ts(60), "readme_content": "",
    })

gh_df = spark.createDataFrame(pd.DataFrame(github_files))
gh_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.raw_github_repos")
print(f"✅ bronze.raw_github_repos: {gh_df.count()} files")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Jira Tickets

# COMMAND ----------

# ── Jira Tickets ────────────────────────────────────────────────
jira_tickets = []
projects = {"DATA": "Data Platform", "ML": "ML Platform", "INC": "Incidents", "INFRA": "Infrastructure"}

jira_templates = [
    ("DATA", "Implement streaming ingestion for {source}", "Set up Structured Streaming pipeline for {source} topic. Requirements:\n- Auto Loader for schema evolution\n- Checkpoint management\n- Error handling with DLQ\n- SLA: {sla} minutes", "story"),
    ("DATA", "Data quality issue in {table}", "Null values detected in {col} column of {table}. Affecting {n} records since {date}.", "bug"),
    ("DATA", "Optimize {table} for query performance", "Current query time: {old_ms}ms. Target: {new_ms}ms.\n- Add Z-ordering on {col}\n- Run OPTIMIZE\n- Consider partitioning strategy", "task"),
    ("ML", "Train {model} model v{ver}", "Train new version of {model}.\n- Dataset: {table}\n- Metric target: AUC > {auc}\n- Deploy to staging endpoint", "story"),
    ("ML", "Feature drift detected on {model}", "Feature distribution shift detected.\n- Feature: {feature}\n- PSI: {psi}\n- Action: retrain model", "bug"),
    ("INC", "SLA breach on {pipeline} pipeline", "Pipeline {pipeline} exceeded SLA.\n- Expected: {sla} min\n- Actual: {actual} min\n- Impact: downstream dashboards stale", "incident"),
    ("INC", "Data corruption in {table}", "Corrupted records found in {table}.\n- Affected rows: {n}\n- Time window: {date} to {date2}\n- Rollback to version {ver}", "incident"),
    ("INFRA", "Scale up {cluster} cluster", "Current cluster under-provisioned for workload.\n- Peak CPU: {cpu}%\n- Peak memory: {mem}%\n- Recommendation: increase to {nodes} nodes", "task"),
]

for i in range(200):
    tmpl = random.choice(jira_templates)
    proj = tmpl[0]
    ticket = {
        "ticket_id": f"{proj}-{i+1:04d}",
        "project_key": proj,
        "summary": tmpl[1].format(source=random.choice(["ride-events","payments","user-events","driver-locations"]),
                                   table=random.choice(tables), model=random.choice(models_list),
                                   pipeline=random.choice(pipelines_list), cluster="prod-etl",
                                   ver=random.randint(1,5)),
        "description": tmpl[2].format(source=random.choice(["ride-events","payments"]),
                                       table=random.choice(tables), col=random.choice(["amount","timestamp","id"]),
                                       n=random.randint(100,50000), date="2026-02-01", date2="2026-02-15",
                                       sla=random.choice([5,10,15,30]), old_ms=random.randint(500,5000),
                                       new_ms=random.randint(50,200), model=random.choice(models_list),
                                       auc=round(random.uniform(0.85,0.95),2),
                                       feature=random.choice(["demand","income","credit"]),
                                       psi=round(random.uniform(0.1,0.5),3),
                                       actual=random.randint(30,180), ver=random.randint(1,100),
                                       cpu=random.randint(80,99), mem=random.randint(70,95),
                                       nodes=random.randint(4,16), pipeline=random.choice(pipelines_list)),
        "status": random.choice(["open","in_progress","resolved","closed"]),
        "priority": random.choice(["critical","high","medium","low"]),
        "assignee": random.choice(["alice","bob","charlie","dana","eve"]),
        "reporter": random.choice(["alice","bob","charlie","dana","eve","frank"]),
        "labels": [tmpl[3], proj.lower()],
        "components": [random.choice(["ingestion","transformation","serving","monitoring"])],
        "created_at": ts(180),
        "updated_at": ts(30),
        "resolved_at": ts(15) if random.random() > 0.4 else None,
        "comments": [f"Investigating — {random.choice(['alice','bob'])}",
                     f"Root cause identified. Fix in PR #{random.randint(1000,9999)}"] if random.random() > 0.3 else [],
    }
    jira_tickets.append(ticket)

jira_df = spark.createDataFrame(pd.DataFrame(jira_tickets))
jira_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.raw_jira_tickets")
print(f"✅ bronze.raw_jira_tickets: {jira_df.count()} tickets")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Data Warehouse & Pipeline Metadata

# COMMAND ----------

# ── Metadata ───────────────────────────────────────────────────
metadata_entries = []

# Table metadata
table_schemas = {
    "analytics.bronze.ride_events": {"columns": [("ride_id","STRING"),("rider_id","STRING"),("driver_id","STRING"),("pickup_lat","DOUBLE"),("pickup_lng","DOUBLE"),("dropoff_lat","DOUBLE"),("dropoff_lng","DOUBLE"),("fare","DOUBLE"),("surge_multiplier","DOUBLE"),("timestamp","TIMESTAMP")]},
    "analytics.silver.ride_events_cleaned": {"columns": [("ride_id","STRING"),("rider_id","STRING"),("driver_id","STRING"),("pickup_lat","DOUBLE"),("pickup_lng","DOUBLE"),("fare","DOUBLE"),("surge","DOUBLE"),("city","STRING"),("date","DATE")]},
    "analytics.gold.ride_metrics": {"columns": [("city","STRING"),("date","DATE"),("total_rides","LONG"),("total_fare","DOUBLE"),("avg_fare","DOUBLE"),("avg_surge","DOUBLE")]},
    "analytics.bronze.payments": {"columns": [("payment_id","STRING"),("rider_id","STRING"),("amount","DOUBLE"),("currency","STRING"),("status","STRING"),("timestamp","TIMESTAMP")]},
    "analytics.silver.payments_clean": {"columns": [("payment_id","STRING"),("rider_id","STRING"),("amount","DOUBLE"),("currency","STRING"),("status","STRING"),("payment_date","DATE")]},
    "analytics.gold.payment_summary": {"columns": [("date","DATE"),("total_payments","LONG"),("total_amount","DOUBLE"),("avg_amount","DOUBLE"),("failure_rate","DOUBLE")]},
    "analytics.gold.driver_earnings": {"columns": [("driver_id","STRING"),("date","DATE"),("total_earnings","DOUBLE"),("ride_count","LONG"),("avg_earning_per_ride","DOUBLE"),("tips","DOUBLE")]},
    "analytics.gold.driver_earnings_weekly": {"columns": [("driver_id","STRING"),("week","STRING"),("weekly_earnings","DOUBLE"),("weekly_rides","LONG")]},
    "ml.features.demand_features": {"columns": [("city","STRING"),("hour","INT"),("ride_count","LONG"),("avg_surge","DOUBLE"),("day_of_week","INT")]},
    "ml.features.supply_features": {"columns": [("city","STRING"),("hour","INT"),("active_drivers","LONG"),("avg_idle_time","DOUBLE")]},
}

for table_name, schema in table_schemas.items():
    metadata_entries.append({
        "metadata_id": uid(), "source_type": "table", "entity_name": table_name,
        "schema_json": json.dumps({"columns": [{"name": c[0], "type": c[1]} for c in schema["columns"]]}),
        "description": f"Schema for {table_name}",
        "owner": random.choice(["data-platform-team","analytics-team","ml-team"]),
        "sla_minutes": random.choice([5, 10, 15, 30, 60, None]),
        "upstream_deps": [random.choice(list(table_schemas.keys()))] if random.random() > 0.3 else [],
        "downstream_deps": [random.choice(list(table_schemas.keys()))] if random.random() > 0.3 else [],
        "schedule": random.choice(["@continuous", "0 2 * * *", "0 */4 * * *", None]),
        "last_run_status": random.choice(["success","success","success","failed"]),
        "last_run_time": ts(2),
        "lineage_json": json.dumps({"upstream": [], "downstream": []}),
        "tags": [table_name.split(".")[0], table_name.split(".")[1]],
    })

# Pipeline metadata
for p in pipelines_list:
    metadata_entries.append({
        "metadata_id": uid(), "source_type": "pipeline", "entity_name": p,
        "schema_json": None,
        "description": f"Data pipeline: {p}. Processes streaming/batch data through Bronze→Silver→Gold layers.",
        "owner": "data-platform-team",
        "sla_minutes": random.choice([5, 10, 15, 30]),
        "upstream_deps": ["kafka"], "downstream_deps": [random.choice(list(table_schemas.keys()))],
        "schedule": random.choice(["@continuous", "0 2 * * *"]),
        "last_run_status": random.choice(["success","success","running","failed"]),
        "last_run_time": ts(1),
        "lineage_json": json.dumps({"source": "kafka", "sink": "delta"}),
        "tags": ["pipeline", "streaming" if random.random() > 0.5 else "batch"],
    })

# Spark job metadata
for job_name in ["spark-job-ride-events-streaming","spark-job-payments-batch","spark-job-driver-earnings-daily",
                 "spark-job-surge-features","spark-job-demand-forecast","spark-job-data-quality-checks"]:
    metadata_entries.append({
        "metadata_id": uid(), "source_type": "job", "entity_name": job_name,
        "schema_json": None,
        "description": f"Spark job: {job_name}. Generates {random.choice(list(table_schemas.keys()))}.",
        "owner": "data-platform-team",
        "sla_minutes": random.choice([15, 30, 60, 120]),
        "upstream_deps": [], "downstream_deps": [],
        "schedule": random.choice(["0 2 * * *", "0 */6 * * *", "@continuous"]),
        "last_run_status": random.choice(["success","success","failed"]),
        "last_run_time": ts(1),
        "lineage_json": None,
        "tags": ["spark", "job"],
    })

meta_df = spark.createDataFrame(pd.DataFrame(metadata_entries))
meta_df.write.format("delta").mode("overwrite").option("overwriteSchema","true").saveAsTable(f"{CATALOG}.bronze.raw_metadata")
print(f"✅ bronze.raw_metadata: {meta_df.count()} entities")

# COMMAND ----------

# ── Summary ────────────────────────────────────────────────────
print("=" * 60)
print("  DATA SOURCES SUMMARY")
print("=" * 60)
for t in ["raw_documents","raw_slack_messages","raw_github_repos","raw_jira_tickets","raw_metadata"]:
    cnt = spark.table(f"{CATALOG}.bronze.{t}").count()
    print(f"  {CATALOG}.bronze.{t:30s} → {cnt:>6,} rows")
print("=" * 60)
print("  ✅ All synthetic enterprise data generated")
print("=" * 60)