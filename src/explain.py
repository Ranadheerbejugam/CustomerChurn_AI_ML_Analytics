import json
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "DEVICE_COUNT",
    "TOTAL_SALES_30D",
    "TOTAL_SALES_90D",
    "TRANSACTIONS_30D",
    "AVG_TRANSACTION_VALUE",
    "DAYS_SINCE_LAST_SALE",
]


def compute_reference_stats(training_df: pd.DataFrame) -> dict:
    """
    Compute simple reference stats from training data for driver detection.
    """
    ref = {}
    for c in FEATURE_COLS:
        s = pd.to_numeric(training_df[c], errors="coerce")
        ref[c] = {
            "mean": float(s.mean()),
            "std": float(s.std(ddof=0) if s.std(ddof=0) and not np.isnan(s.std(ddof=0)) else 1.0),
        }
    return ref


def top_drivers(input_row: dict, ref_stats: dict, k: int = 3) -> list[dict]:
    """
    Returns top-k drivers based on absolute z-score vs training reference.
    """
    scored = []
    for c in FEATURE_COLS:
        x = float(input_row[c])
        mu = ref_stats[c]["mean"]
        sd = ref_stats[c]["std"] or 1.0
        z = (x - mu) / sd
        direction = "higher_than_usual" if z > 0 else "lower_than_usual"
        scored.append({"feature": c, "value": x, "z_score": float(z), "direction": direction})

    scored.sort(key=lambda d: abs(d["z_score"]), reverse=True)
    return scored[:k]


def build_llm_prompt(
    parent_customer: str,
    features: dict,
    churn_probability: float,
    churn_label: int,
    drivers: list[dict],
) -> str:
    """
    Prompt that forces the LLM to only use provided facts and produce structured output.
    """
    payload = {
        "context": "You are an analyst supporting 365 Retail Markets. The business revolves around customers, their devices, and sales over time.",
        "customer": parent_customer,
        "prediction": {"churn_probability": churn_probability, "churn_label": churn_label},
        "features": features,
        "top_drivers": drivers,
        "instructions": [
            "Use ONLY the fields provided. Do not assume missing info.",
            "Explain churn risk in 3-5 bullets, grounded in the numbers.",
            "Provide 3 recommended actions for a sales/support team.",
            "Return STRICT JSON with keys: summary, key_drivers, recommended_actions, caveats."
        ],
    }

    return (
        "You are a churn-risk assistant.\n"
        "Return STRICT JSON only (no markdown, no extra text).\n\n"
        f"INPUT:\n{json.dumps(payload, indent=2)}"
    )