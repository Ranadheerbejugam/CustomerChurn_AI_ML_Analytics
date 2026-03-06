# src/sql_guardrails.py

import re
import sqlparse

FORBIDDEN_KEYWORDS = {
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "truncate",
    "create",
    "merge",
    "grant",
    "revoke",
}


def is_readonly_select(sql: str) -> bool:
    parsed = sqlparse.parse(sql)

    if not parsed:
        return False

    stmt = parsed[0]

    first = stmt.token_first(skip_cm=True)

    if not first:
        return False

    return first.value.lower() in {"select", "with"}


def contains_forbidden(sql: str) -> bool:
    sql_lower = sql.lower()

    return any(keyword in sql_lower for keyword in FORBIDDEN_KEYWORDS)


def references_only_allowed_tables(sql: str, allowed_tables: list[str]) -> bool:
    sql_lower = sql.lower()

    allowed_tables = [t.lower() for t in allowed_tables]

    return any(table in sql_lower for table in allowed_tables)


def validate_sql(sql: str, allowed_tables: list[str]):
    if contains_forbidden(sql):
        return False, "SQL contains forbidden keywords"

    if not is_readonly_select(sql):
        return False, "Only SELECT queries allowed"

    if not references_only_allowed_tables(sql, allowed_tables):
        return False, "Query references non-allowed table"

    return True, "ok"