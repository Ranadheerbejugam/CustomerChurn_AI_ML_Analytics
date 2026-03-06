# src/retrain.py
import os
import json
from datetime import datetime

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_data

FEATURE_COLS = [
    "DEVICE_COUNT",
    "TOTAL_SALES_30D",
    "TOTAL_SALES_90D",
    "TRANSACTIONS_30D",
    "AVG_TRANSACTION_VALUE",
    "DAYS_SINCE_LAST_SALE",
]
TARGET_COL = "CHURN"


def main():
    df = load_data()
    df.columns = [c.strip().upper() for c in df.columns]
    df = df[FEATURE_COLS + [TARGET_COL]].copy()

    for c in FEATURE_COLS + [TARGET_COL]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() == 2 else None
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )

    mlflow.set_experiment("customer-churn-365")
    run_name = f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    os.makedirs("models", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    with mlflow.start_run(run_name=run_name) as run:
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, proba)) if y_test.nunique() == 2 else None,
            "rows": int(len(df)),
            "churn_rate": float(y.mean()),
        }

        for k, v in metrics.items():
            if v is not None and isinstance(v, (int, float)):
                mlflow.log_metric(k, v)

        mlflow.log_param("model", "logreg")
        mlflow.log_param("features", ",".join(FEATURE_COLS))

        # Save model with run_id in filename
        run_id = run.info.run_id
        model_path = os.path.join("models", f"churn_model_{run_id}.joblib")
        joblib.dump(model, model_path)

        # log artifacts
        metrics_path = os.path.join("artifacts", f"metrics_{run_id}.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        mlflow.log_artifact(metrics_path)
        mlflow.sklearn.log_model(model, artifact_path="model")

        from mlflow.tracking import MlflowClient
        REGISTERED_MODEL_NAME = "customer-churn-365"

        # after mlflow.sklearn.log_model(model, artifact_path="model")
        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"

        client = MlflowClient()

        # Creates the registered model container if it doesn't exist, then creates a new version
        registered = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

        print("Registered model version:", registered.version)

        # OPTIONAL: write "current" symlink-like file for deployment
        with open(os.path.join("models", "CURRENT_MODEL.txt"), "w", encoding="utf-8") as f:
            f.write(model_path)

        print("Retrain complete.")
        print("Run:", run_id)
        print("Saved:", model_path)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()