import sys
from mlflow.tracking import MlflowClient

REGISTERED_MODEL_NAME = "customer-churn-365"

def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m src.promote <version_number> [alias]\nExample: python -m src.promote 3 champion")

    version = str(sys.argv[1])
    alias = sys.argv[2] if len(sys.argv) > 2 else "champion"

    client = MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=alias,
        version=version,
    )
    print(f"Promoted {REGISTERED_MODEL_NAME} v{version} to alias '{alias}'")

if __name__ == "__main__":
    main()