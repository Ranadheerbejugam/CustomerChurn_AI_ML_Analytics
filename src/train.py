# src/train.py
import json
import os
from datetime import datetime

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

from src.data_loader import load_data  # make sure src/data_loader.py exists and works


FEATURE_COLS = [
    "DEVICE_COUNT",
    "TOTAL_SALES_30D",
    "TOTAL_SALES_90D",
    "TRANSACTIONS_30D",
    "AVG_TRANSACTION_VALUE",
    "DAYS_SINCE_LAST_SALE",
]

TARGET_COL = "CHURN"
ID_COL = "PARENT_CUSTOMER"


def _clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize column names just in case (Snowflake sometimes returns uppercase already)
    df.columns = [c.strip().upper() for c in df.columns]

    required = set([ID_COL] + FEATURE_COLS + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Keep only needed cols
    df = df[[ID_COL] + FEATURE_COLS + [TARGET_COL]].copy()

    # Ensure target is 0/1 integers
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").astype("Int64")

    # Drop rows with missing target
    df = df.dropna(subset=[TARGET_COL])

    # Convert features to numeric (Snowflake may deliver Decimals/objects)
    for c in FEATURE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Basic sanity: target values should be 0/1
    bad = df.loc[~df[TARGET_COL].isin([0, 1]), TARGET_COL].unique()
    if len(bad) > 0:
        raise ValueError(f"CHURN has non-binary values: {bad}")

    return df


def main():
    # --------- Config ----------
    test_size = 0.2
    random_state = 42
    max_iter = 2000
    # For class imbalance, start with balanced:
    class_weight = "balanced"
    # --------------------------

    df_raw = load_data()
    df = _clean_and_validate(df_raw)

    X = df[FEATURE_COLS]
    y = df[TARGET_COL].astype(int)

    # Optional: log dataset stats
    churn_rate = float(y.mean())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if y.nunique() == 2 else None
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=max_iter,
                class_weight=class_weight,
                solver="lbfgs",
            )),
        ]
    )

    run_name = f"churn_logreg_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    mlflow.set_experiment("customer-churn-365")

    with mlflow.start_run(run_name=run_name):
        # Log params
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("class_weight", class_weight)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("features", ",".join(FEATURE_COLS))

        mlflow.log_metric("rows_total", int(len(df)))
        mlflow.log_metric("churn_rate", churn_rate)

        # Train
        pipeline.fit(X_train, y_train)

        # Predict
        y_pred = pipeline.predict(X_test)
        # Probabilities for ROC-AUC
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        # ROC-AUC requires both classes present in y_test
        roc_auc = roc_auc_score(y_test, y_proba) if y_test.nunique() == 2 else float("nan")
        cm = confusion_matrix(y_test, y_pred).tolist()

        mlflow.log_metric("accuracy", float(acc))
        mlflow.log_metric("precision", float(prec))
        mlflow.log_metric("recall", float(rec))
        mlflow.log_metric("f1", float(f1))
        if not np.isnan(roc_auc):
            mlflow.log_metric("roc_auc", float(roc_auc))

        # Save metrics artifact
        metrics = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "roc_auc": None if np.isnan(roc_auc) else float(roc_auc),
            "confusion_matrix": cm,
            "rows_total": int(len(df)),
            "churn_rate": churn_rate,
            "features": FEATURE_COLS,
        }

        os.makedirs("models", exist_ok=True)
        os.makedirs("artifacts", exist_ok=True)

        metrics_path = os.path.join("artifacts", "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        mlflow.log_artifact(metrics_path)

        # Log model to MLflow
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        # Also save locally (handy for FastAPI serving)
        local_model_path = os.path.join("models", "churn_model.joblib")
        joblib.dump(pipeline, local_model_path)
        mlflow.log_artifact(local_model_path)

        print("Training complete.")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()