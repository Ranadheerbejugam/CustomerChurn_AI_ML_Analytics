# src/drift_report.py
import os
import pandas as pd
from datetime import datetime

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

from src.data_loader import load_data

FEATURE_COLS = [
    "DEVICE_COUNT",
    "TOTAL_SALES_30D",
    "TOTAL_SALES_90D",
    "TRANSACTIONS_30D",
    "AVG_TRANSACTION_VALUE",
    "DAYS_SINCE_LAST_SALE",
]

PRED_LOG_PATH = os.path.join("logs", "predictions.csv")
OUT_DIR = "artifacts"
OUT_HTML = os.path.join(OUT_DIR, "drift_report.html")


def load_production_features(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(
        csv_path,
        engine="python",      # IMPORTANT: tolerant parser
        on_bad_lines="skip",  # IMPORTANT: skip malformed rows
    )

    # normalize headers
    df.columns = [c.strip().upper() for c in df.columns]

    # keep only features
    df = df[FEATURE_COLS].copy()

    # clean numeric formatting like "1,200"
    for c in FEATURE_COLS:
        df[c] = (
            df[c].astype(str)
                 .str.replace(",", "", regex=False)
        )
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df.dropna()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Reference (training) from Snowflake
    ref = load_data()
    ref.columns = [c.strip().upper() for c in ref.columns]
    ref = ref[FEATURE_COLS].copy()
    for c in FEATURE_COLS:
        ref[c] = pd.to_numeric(ref[c], errors="coerce")
    ref = ref.dropna()

    if not os.path.exists(PRED_LOG_PATH):
        raise FileNotFoundError(f"Production log not found: {PRED_LOG_PATH}")

    cur = load_production_features(PRED_LOG_PATH)

    if len(cur) < 2:
        print(f"Not enough production rows to check drift (need ~2+, got {len(cur)}).")
        return

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)

    report.save_html(OUT_HTML)
    print(f"Saved drift report: {OUT_HTML}")
    print(f"Reference rows: {len(ref)}, Current rows: {len(cur)}")
    print(f"Generated at: {datetime.utcnow().isoformat()}Z")


if __name__ == "__main__":
    main()