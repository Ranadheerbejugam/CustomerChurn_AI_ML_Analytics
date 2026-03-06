import os
from pathlib import Path

import pandas as pd
import snowflake.connector
from cryptography.hazmat.primitives import serialization
from dotenv import load_dotenv


# Load env vars from your file
ENV_PATH = r"C:\Users\Ranadheer.Bejugam\OneDrive - 365 Retail Markets\Documents\mlops-mini\info.env"
load_dotenv(ENV_PATH)


def load_private_key() -> bytes:
    key_path_env = os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH")
    if not key_path_env:
        raise ValueError(
            "SNOWFLAKE_PRIVATE_KEY_PATH is not set. Check info.env and ENV_PATH."
        )

    key_path = Path(key_path_env)

    # If your env file omits the extension but the real file is .pem, you can uncomment:
    # if key_path.suffix == "":
    #     key_path = key_path.with_suffix(".pem")

    if not key_path.exists():
        raise FileNotFoundError(f"Private key file not found: {key_path}")

    with open(key_path, "rb") as key_file:
        private_key = serialization.load_pem_private_key(
            key_file.read(),
            password=None  # set bytes password here if your key is encrypted
        )

    # Snowflake connector expects the private key in DER (PKCS8) format as bytes
    return private_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def get_connection():
    pkb = load_private_key()

    return snowflake.connector.connect(
        user=os.getenv("SNOWFLAKE_USER"),
        account=os.getenv("SNOWFLAKE_ACCOUNT"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
        database=os.getenv("SNOWFLAKE_DATABASE"),
        schema=os.getenv("SNOWFLAKE_SCHEMA"),
        private_key=pkb,
    )


def load_data() -> pd.DataFrame:
    conn = get_connection()
    try:
        query = """
            SELECT *
            FROM ML_CUSTOMER_CHURN_FEATURES
        """
        return pd.read_sql(query, conn)
    finally:
        conn.close()


if __name__ == "__main__":
    print("Loaded key path:", os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH"))
    df = load_data()
    print(df.head())