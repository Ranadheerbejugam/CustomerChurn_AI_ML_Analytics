import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.joblib"

FEATURE_COLS = [
    "DEVICE_COUNT",
    "TOTAL_SALES_30D",
    "TOTAL_SALES_90D",
    "TRANSACTIONS_30D",
    "AVG_TRANSACTION_VALUE",
    "DAYS_SINCE_LAST_SALE",
]

def main():
    model = joblib.load(MODEL_PATH)

    # sample customer-like row (edit values anytime)
    sample = pd.DataFrame([{
        "DEVICE_COUNT": 3,
        "TOTAL_SALES_30D": 1200.0,
        "TOTAL_SALES_90D": 6000.0,
        "TRANSACTIONS_30D": 140,
        "AVG_TRANSACTION_VALUE": 8.5,
        "DAYS_SINCE_LAST_SALE": 12,
    }], columns=FEATURE_COLS)

    proba = float(model.predict_proba(sample)[0, 1])
    pred = int(proba >= 0.5)

    print("Churn probability:", round(proba, 4))
    print("Churn prediction (0/1):", pred)

if __name__ == "__main__":
    main()