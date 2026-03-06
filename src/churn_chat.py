# src/churn_chat.py

import json
import os
import pandas as pd
from src.llm_client import client
from src.sql_guardrails import validate_sql

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


def generate_sql(question: str, allowed_table: str, allowed_columns: list[str]) -> str:
    """
    Uses OpenAI to generate a safe SQL query.
    """

    system_prompt = f"""
You are a data analyst.

Generate ONE Snowflake SQL query.

Rules:
- Output JSON ONLY: {{"sql": "SQL_QUERY"}}
- Only SELECT queries allowed
- Only use this table: {allowed_table}
- Only use these columns: {allowed_columns}
- Always include LIMIT 200
"""

    response = client.responses.create(
        model=DEFAULT_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_output_tokens=300,
    )

    text = response.output_text.strip()

    data = json.loads(text)

    return data["sql"]


def summarize_results(question: str, df: pd.DataFrame) -> str:
    """
    Summarize query results with the LLM.
    """

    payload = {
        "question": question,
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "sample_rows": df.head(20).to_dict(orient="records"),
    }

    system_prompt = """
You are a churn analytics assistant.

Explain the result in 4–6 bullet points and suggest 2 follow-up questions.
Do not invent numbers.
"""

    response = client.responses.create(
        model=DEFAULT_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload)},
        ],
        max_output_tokens=350,
    )

    return response.output_text


def ask_churn_question(question: str, allowed_tables: list[str], allowed_columns: list[str]):
    """
    Main entry point used by the API.
    """

    table = allowed_tables[0]

    sql = generate_sql(question, table, allowed_columns)

    ok, msg = validate_sql(sql, allowed_tables)

    if not ok:
        raise ValueError(f"SQL rejected: {msg}")

    return sql, msg