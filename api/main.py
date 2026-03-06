# api/main.py
# Loads the "promoted" model from MLflow Model Registry via an alias (recommended),
# with a safe fallback to local joblib.
#
# Usage:
#   1) Train + register versions in MLflow (retrain.py)
#   2) Promote a version to alias "champion" (promote.py)
#   3) Start API → it loads models:/customer-churn-365@champion
#   4) Optional: POST /reload_model to pick up a newly promoted version without restarting

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import csv
import json
import time
from datetime import datetime
from threading import Lock
from uuid import uuid4

import joblib
import pandas as pd

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.llm_client import generate_explanation_json
from src.explain import compute_reference_stats, top_drivers, build_llm_prompt, FEATURE_COLS
from src.data_loader import load_data

from src.snowflake_query import run_query
from src.churn_chat import ask_churn_question, summarize_results

from src.sql_guardrails import validate_sql


# ----------------------------
# Config
# ----------------------------
# MLflow registry settings
REGISTERED_MODEL_NAME = os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "customer-churn-365")
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")  # you promote versions to this alias

# MLflow tracking store (optional). If you are using local sqlite, set this to your mlflow.db.
# Example: sqlite:///mlflow.db
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")

# Fallback local model path
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "models/churn_model.joblib")

LOG_DIR = "logs"
PRED_LOG_PATH = os.path.join(LOG_DIR, "predictions.csv")
EXPLAIN_LOG_PATH = os.path.join(LOG_DIR, "explanations.csv")
CHAT_LOG_PATH = os.path.join(LOG_DIR, "chat.csv")

# ----------------------------
# App setup
# ----------------------------
app = FastAPI(title="Customer Churn Prediction API")
csv_lock = Lock()

# Will be set at startup by load_model()
model = None
MODEL_VERSION = "unknown"  # will be set to something like "mlflow:customer-churn-365@champion(v3)" or "local:churn_model.joblib"



ALLOWED_TABLES = [
    "TRACTIONCRM.FINANCE_ANALYTICS.ML_CUSTOMER_CHURN_FEATURES"
]

ALLOWED_COLUMNS = [
    "PARENT_CUSTOMER",
    "DEVICE_COUNT",
    "TOTAL_SALES_30D",
    "TOTAL_SALES_90D",
    "TRANSACTIONS_30D",
    "AVG_TRANSACTION_VALUE",
    "DAYS_SINCE_LAST_SALE",
    "CHURN",
]

class ChurnRequest(BaseModel):
    PARENT_CUSTOMER: str
    DEVICE_COUNT: float
    TOTAL_SALES_30D: float
    TOTAL_SALES_90D: float
    TRANSACTIONS_30D: float
    AVG_TRANSACTION_VALUE: float
    DAYS_SINCE_LAST_SALE: float


# ----------------------------
# Logging helpers
# ----------------------------
def ensure_predictions_log_file():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(PRED_LOG_PATH):
        with open(PRED_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp_utc",
                    "request_id",
                    "model_version",
                    "latency_ms",
                    "parent_customer",
                ]
                + FEATURE_COLS
                + ["churn_probability", "churn_label"]
            )


def log_prediction(row: dict, proba: float, label: int, request_id: str, latency_ms: float):
    ensure_predictions_log_file()
    with csv_lock:
        with open(PRED_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    datetime.utcnow().isoformat(),
                    request_id,
                    MODEL_VERSION,
                    round(float(latency_ms), 3),
                    row["PARENT_CUSTOMER"],
                ]
                + [row[c] for c in FEATURE_COLS]
                + [proba, label]
            )


def ensure_explanations_log_file():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(EXPLAIN_LOG_PATH):
        with open(EXPLAIN_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "timestamp_utc",
                    "request_id",
                    "model_version",
                    "parent_customer",
                    "churn_probability",
                    "churn_label",
                    "drivers_json",
                    "llm_json",
                    "latency_ms",
                ]
            )


def log_explanation(
    request_id: str,
    parent_customer: str,
    proba: float,
    label: int,
    drivers: list[dict],
    llm_json: str,
    latency_ms: float,
):
    ensure_explanations_log_file()
    with csv_lock:
        with open(EXPLAIN_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    datetime.utcnow().isoformat(),
                    request_id,
                    MODEL_VERSION,
                    parent_customer,
                    proba,
                    label,
                    json.dumps(drivers),
                    llm_json,
                    round(float(latency_ms), 3),
                ]
            )



def ensure_chat_log_file():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(CHAT_LOG_PATH):
        with open(CHAT_LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp_utc",
                "request_id",
                "model_version",
                "question",
                "sql",
                "row_count",
                "latency_ms",
            ])

def log_chat(request_id: str, question: str, sql: str, row_count: int, latency_ms: float):
    ensure_chat_log_file()
    with csv_lock:
        with open(CHAT_LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.utcnow().isoformat(),
                request_id,
                MODEL_VERSION,
                question,
                sql,
                row_count,
                round(float(latency_ms), 3),
            ])
# ----------------------------
# Model loading / promotion
# ----------------------------
def _configure_mlflow():
    # If you set MLFLOW_TRACKING_URI, use it; otherwise MLflow defaults apply
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def load_model_from_registry() -> tuple[object, str]:
    """
    Load sklearn model from MLflow Registry using an alias.
    Returns: (model, model_version_string)
    """
    _configure_mlflow()
    client = MlflowClient()

    # This loads the actual sklearn-flavor model if available
    model_uri = f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    loaded_model = mlflow.sklearn.load_model(model_uri)

    # Try to resolve alias -> version number for nicer version string
    version_str = f"mlflow:{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"
    try:
        # MLflow supports resolving alias to version via client calls
        # (Different MLflow versions may expose slightly different methods)
        # Preferred: get model version by alias
        mv = client.get_model_version_by_alias(name=REGISTERED_MODEL_NAME, alias=MODEL_ALIAS)
        version_str = f"mlflow:{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}(v{mv.version})"
    except Exception:
        # fallback: leave without explicit version
        pass

    return loaded_model, version_str


def load_model_fallback_local() -> tuple[object, str]:
    if not os.path.exists(LOCAL_MODEL_PATH):
        raise FileNotFoundError(f"Local model not found at {LOCAL_MODEL_PATH}")
    return joblib.load(LOCAL_MODEL_PATH), f"local:{os.path.basename(LOCAL_MODEL_PATH)}"


def load_current_model() -> tuple[object, str]:
    """
    Try MLflow registry alias first; fall back to local joblib.
    """
    try:
        return load_model_from_registry()
    except Exception as e:
        # Registry load failed; use local model to keep service alive
        m, v = load_model_fallback_local()
        return m, f"{v} (registry_load_failed: {type(e).__name__})"


# ----------------------------
# Reference stats for explanations
# ----------------------------
# Build reference stats once at startup (from training dataset)
_training_df = load_data()
_training_df.columns = [c.strip().upper() for c in _training_df.columns]
ref_stats = compute_reference_stats(_training_df)


# Load model at import/startup
model, MODEL_VERSION = load_current_model()


# ----------------------------
# Routes
# ----------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "registry_model": REGISTERED_MODEL_NAME,
        "registry_alias": MODEL_ALIAS,
    }


@app.post("/reload_model")
def reload_model():
    """
    Call this after promoting a new model version to the alias (e.g., champion),
    so the API loads the new model without restarting uvicorn.
    """
    global model, MODEL_VERSION
    model, MODEL_VERSION = load_current_model()
    return {"status": "reloaded", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(req: ChurnRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    request_id = str(uuid4())
    start = time.perf_counter()

    row = req.dict()
    X = pd.DataFrame([row], columns=["PARENT_CUSTOMER"] + FEATURE_COLS)[FEATURE_COLS]

    # sklearn pipeline supports predict_proba
    proba = float(model.predict_proba(X)[0, 1])
    label = int(proba >= 0.5)

    latency_ms = (time.perf_counter() - start) * 1000.0
    log_prediction(row, proba, label, request_id, latency_ms)

    return {
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "latency_ms": round(latency_ms, 3),
        "parent_customer": row["PARENT_CUSTOMER"],
        "churn_probability": proba,
        "churn_label": label,
        "logged_to": PRED_LOG_PATH,
    }



@app.post("/explain")
def explain(req: ChurnRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    request_id = str(uuid4())
    start = time.perf_counter()

    row = req.dict()
    X = pd.DataFrame([row], columns=["PARENT_CUSTOMER"] + FEATURE_COLS)[FEATURE_COLS]

    proba = float(model.predict_proba(X)[0, 1])
    label = int(proba >= 0.5)

    drivers = top_drivers(row, ref_stats, k=3)
    prompt = build_llm_prompt(
        parent_customer=row["PARENT_CUSTOMER"],
        features={k: row[k] for k in FEATURE_COLS},
        churn_probability=proba,
        churn_label=label,
        drivers=drivers,
    )

    llm_json = generate_explanation_json(prompt)

    latency_ms = (time.perf_counter() - start) * 1000.0
    log_explanation(
        request_id=request_id,
        parent_customer=row["PARENT_CUSTOMER"],
        proba=proba,
        label=label,
        drivers=drivers,
        llm_json=llm_json,
        latency_ms=latency_ms,
    )

    return {
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "latency_ms": round(latency_ms, 3),
        "parent_customer": row["PARENT_CUSTOMER"],
        "churn_probability": proba,
        "churn_label": label,
        "top_drivers": drivers,
        "llm_explanation": llm_json,  # should be strict JSON string per your prompt
        "logged_to": EXPLAIN_LOG_PATH,
    }


class ChatRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(req: ChatRequest):
    request_id = str(uuid4())
    start = time.perf_counter()

    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")

    # 1) LLM generates safe SQL (guardrails enforce allowlist + readonly + limit)
    try:
        sql, _ = ask_churn_question(
            question=question,
            allowed_tables=ALLOWED_TABLES,
            allowed_columns=ALLOWED_COLUMNS,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 2) Execute in Snowflake
    try:
        df = run_query(sql)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Snowflake query failed: {e}")

    # 3) Summarize results with LLM (short payload)
    try:
        summary = summarize_results(question, df)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM summarization failed: {e}")

    latency_ms = (time.perf_counter() - start) * 1000.0
    log_chat(request_id, question, sql, int(len(df)), latency_ms)

    # Return a small sample + summary (don’t dump huge tables)
    return {
        "request_id": request_id,
        "model_version": MODEL_VERSION,
        "sql": sql,
        "row_count": int(len(df)),
        "sample_rows": df.head(20).to_dict(orient="records"),
        "summary": summary,
        "logged_to": CHAT_LOG_PATH,
        "latency_ms": round(latency_ms, 3),
    }