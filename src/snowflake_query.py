# src/snowflake_query.py

import pandas as pd
from src.data_loader import get_connection


def run_query(sql: str) -> pd.DataFrame:
    """
    Executes a SQL query in Snowflake and returns a pandas DataFrame.
    """
    conn = get_connection()

    try:
        df = pd.read_sql(sql, conn)
        return df
    finally:
        conn.close()