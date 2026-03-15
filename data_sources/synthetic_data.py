"""Insight Engine — Synthetic Enterprise Data Generator."""
import uuid, random, json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict

def _uid(): return str(uuid.uuid4())[:12]
def _ts(d=365): return datetime.now() - timedelta(days=random.randint(0,d), hours=random.randint(0,23))

AUTHORS = ["alice@co.com","bob@co.com","charlie@co.com","dana@co.com","eve@co.com"]
TABLES = ["analytics.gold.ride_metrics","analytics.silver.payments_clean","analytics.gold.driver_earnings"]
PIPELINES = ["ride-events","payments","driver-earnings","surge-pricing","fraud-detection"]
SERVICES = ["user-service","notification-engine","geo-service","matching-engine","eta-prediction",
            "fraud-detection","pricing-service","search-service","analytics-api","auth-service"]

TABLE_SCHEMAS = {
    "analytics.bronze.ride_events": [("ride_id","STRING"),("rider_id","STRING"),("driver_id","STRING"),("fare","DOUBLE"),("timestamp","TIMESTAMP")],
    "analytics.gold.driver_earnings": [("driver_id","STRING"),("date","DATE"),("total_earnings","DOUBLE"),("ride_count","LONG"),("tips","DOUBLE")],
    "analytics.gold.ride_metrics": [("city","STRING"),("date","DATE"),("total_rides","LONG"),("total_fare","DOUBLE"),("avg_surge","DOUBLE")],
    "analytics.gold.payment_summary": [("date","DATE"),("total_payments","LONG"),("total_amount","DOUBLE"),("failure_rate","DOUBLE")],
}

def generate_confluence_docs(n_services=10):
    docs = []
    core = {
        "Ride Events Ingestion Pipeline": "## Overview\nReal-time ride data from Kafka into Delta Lake.\n## SLA\n< 5 min end-to-end.\n## Owner\nData Platform Team",
        "Payments Ingestion Pipeline": "## Overview\nPayment transactions from Kafka payments-v3.\n## Tables\n- analytics.bronze.payments\n- analytics.silver.payments_clean",
        "Driver Earnings Pipeline": "## Overview\nDaily driver earnings aggregation.\n## Schedule\nDaily 02:00 UTC.\n## Job\nspark-job-driver-earnings-daily",
    }
    for title, content in core.items():
        docs.append({"doc_id":_uid(),"source_system":"confluence","title":title,"content":content,
                      "author":random.choice(AUTHORS),"created_at":_ts(400),"updated_at":_ts(60),
                      "url":f"https://confluence.company.com/{title.replace(' ','+')}",
                      "tags":["pipeline_docs"],"metadata":{"space":"DATA"},"access_level":"internal"})
    for svc in SERVICES[:n_services]:
        for dt in ["architecture","deployment","monitoring","troubleshooting"]:
            docs.append({"doc_id":_uid(),"source_system":"confluence",
                         "title":f"{svc.replace('-',' ').title()} — {dt.title()} Guide",
                         "content":f"## {svc} {dt}\nCovers {dt} for {svc}.\n### Owner\n{svc.split('-')[0]}-team@co.com",
                         "author":random.choice(AUTHORS),"created_at":_ts(400),"updated_at":_ts(90),
                         "url":f"https://confluence.company.com/{svc}-{dt}","tags":[svc,dt],
                         "metadata":{"space":"ENG","service":svc},"access_level":"internal"})
    return pd.DataFrame(docs)

def generate_slack_messages(n=500):
    templates = [
        "The {t} pipeline failed at 02:34 UTC. Investigating.","Schema change on `{t}`. Downstream may break.",
        "Backfill done for `{t}`. {n}M rows.","Model training complete. AUC: {a}. Promoting to staging.",
        "INCIDENT: `{t}` data quality check failed.","SLA BREACH: `{p}` exceeded by {m} min.",
        "How do I access `{t}`?","Where is the schema for `analytics.gold.driver_earnings`?",
    ]
    msgs = []
    for _ in range(n):
        msgs.append({"message_id":_uid(),"channel_id":f"C{random.randint(100,999)}",
                      "channel_name":random.choice(["data-engineering","incidents","ml-engineering","data-platform-help"]),
                      "user_id":f"U{random.randint(1,8):03d}","user_name":random.choice(["alice","bob","charlie","dana","eve"]),
                      "content":random.choice(templates).format(t=random.choice(TABLES),p=random.choice(PIPELINES),
                                                                 n=random.randint(1,50),a=round(random.uniform(.82,.96),3),m=random.randint(5,120)),
                      "thread_ts":f"17{random.randint(10000000,99999999)}.000","reactions":[],"attachments":[],"timestamp":_ts(90)})
    return pd.DataFrame(msgs)

def generate_github_files(n=100):
    files = []
    for _ in range(n):
        svc = random.choice(SERVICES)
        files.append({"repo_id":_uid(),"repo_name":svc,"file_path":f"src/{svc.replace('-','_')}/main.py",
                       "file_content":f"# {svc} service\nimport logging\nlogger = logging.getLogger('{svc}')\n",
                       "language":"python","branch":"main","last_commit":_uid(),"last_author":random.choice(["alice","bob"]),
                       "commit_date":_ts(60),"readme_content":""})
    return pd.DataFrame(files)

def generate_jira_tickets(n=200):
    tickets = []
    for i in range(n):
        proj = random.choice(["DATA","ML","INC","INFRA"])
        tickets.append({"ticket_id":f"{proj}-{i+1:04d}","project_key":proj,
                         "summary":f"{random.choice(['Fix','Optimize','Investigate'])} {random.choice(PIPELINES)} issue",
                         "description":f"Affects {random.choice(TABLES)}.",
                         "status":random.choice(["open","in_progress","resolved","closed"]),
                         "priority":random.choice(["critical","high","medium","low"]),
                         "assignee":random.choice(["alice","bob","charlie"]),"reporter":random.choice(["alice","bob","dana"]),
                         "labels":[proj.lower()],"components":["ingestion"],"created_at":_ts(180),"updated_at":_ts(30),
                         "resolved_at":_ts(15) if random.random()>.4 else None,"comments":[]})
    return pd.DataFrame(tickets)

def generate_metadata():
    entries = []
    for tbl, cols in TABLE_SCHEMAS.items():
        entries.append({"metadata_id":_uid(),"source_type":"table","entity_name":tbl,
                         "schema_json":json.dumps({"columns":[{"name":c[0],"type":c[1]} for c in cols]}),
                         "description":f"Schema for {tbl}","owner":"data-platform-team",
                         "sla_minutes":random.choice([5,10,30,None]),"upstream_deps":[],"downstream_deps":[],
                         "schedule":random.choice(["@continuous","0 2 * * *",None]),
                         "last_run_status":"success","last_run_time":_ts(2),"lineage_json":None,"tags":[tbl.split(".")[1]]})
    for p in PIPELINES:
        entries.append({"metadata_id":_uid(),"source_type":"pipeline","entity_name":p,
                         "schema_json":None,"description":f"Pipeline: {p}. Bronze→Silver→Gold.",
                         "owner":"data-platform-team","sla_minutes":random.choice([5,10,15]),
                         "upstream_deps":["kafka"],"downstream_deps":[],"schedule":"@continuous",
                         "last_run_status":"success","last_run_time":_ts(1),"lineage_json":None,"tags":["pipeline"]})
    return pd.DataFrame(entries)

def generate_all() -> Dict[str, pd.DataFrame]:
    return {"documents":generate_confluence_docs(),"slack_messages":generate_slack_messages(),
            "github_files":generate_github_files(),"jira_tickets":generate_jira_tickets(),"metadata":generate_metadata()}
