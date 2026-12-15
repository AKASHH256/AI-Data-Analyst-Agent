
"""Data loading, schema inspection, and the two execution tools (SQL + Python)."""

import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

TABLE = "data"
MAX_ROWS = 100
MAX_CHARS = 4000

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma)\b",
    re.I
)


def ro_uri(db_path: str) -> str:
    """Read-only SQLite URI that also works with Windows paths."""
    return Path(db_path).resolve().as_uri() + "?mode=ro"


def load_csv(source, db_path: str) -> str:
    """Load CSV into SQLite table named data."""
    try:
        df = pd.read_csv(source, encoding="utf-8")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="latin-1")

    cols, seen = [], {}

    for c in df.columns:
        name = (
            re.sub(r"[^0-9a-zA-Z]+", "_", str(c))
            .strip("_")
            .lower()
            or "col"
        )

        seen[name] = seen.get(name, 0) + 1
        cols.append(name if seen[name] == 1 else f"{name}_{seen[name]}")

    df.columns = cols

    with sqlite3.connect(db_path) as con:
        df.to_sql(TABLE, con, if_exists="replace", index=False)

    return get_schema(db_path)


def get_schema(db_path: str) -> str:
    con = sqlite3.connect(ro_uri(db_path), uri=True)

    try:
        cols = con.execute(f"PRAGMA table_info({TABLE})").fetchall()
        n = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        sample = pd.read_sql_query(
            f"SELECT * FROM {TABLE} LIMIT 3", con
        )
    finally:
        con.close()

    col_lines = "\n".join(
        f"- {c[1]} ({c[2] or 'TEXT'})" for c in cols
    )

    return (
        f"Table `{TABLE}` ({n} rows)\nColumns:\n{col_lines}\n\n"
        f"Sample rows:\n{sample.to_csv(index=False)}"
    )


def run_sql(query: str, db_path: str) -> str:
    """Validate then run ONE read-only SELECT."""

    q = query.strip().rstrip(";").strip()

    if ";" in q:
        return "ERROR: only a single SQL statement is allowed."

    if not re.match(r"^(select|with)\b", q, re.I):
        return "ERROR: only SELECT queries are allowed."

    if FORBIDDEN.search(q):
        return "ERROR: query contains a forbidden keyword."

    try:
        con = sqlite3.connect(ro_uri(db_path), uri=True)

        try:
            df = pd.read_sql_query(q, con)
        finally:
            con.close()

    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"

    if df.empty:
        return f"(0 rows) columns: {', '.join(df.columns)}"

    result = df.head(MAX_ROWS).to_csv(index=False)

    if len(df) > MAX_ROWS:
        result += f"[showing first {MAX_ROWS} of {len(df)} rows]"

    return result[:MAX_CHARS]


def run_python(code: str, db_path: str, out_dir: str) -> str:
    """Run Python in a subprocess with a 30-second timeout."""

    os.makedirs(out_dir, exist_ok=True)

    uri = ro_uri(db_path)

    prelude = f'''
import sqlite3
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

OUT_DIR = {out_dir!r}


def sql(q):
    """Read-only SQL helper returning a DataFrame."""

    con = sqlite3.connect({uri!r}, uri=True)

    try:
        return pd.read_sql_query(q, con)
    finally:
        con.close()
'''

    path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".py",
            delete=False
        ) as f:

            f.write(prelude + "\n" + code)
            path = f.name

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=30,
            encoding="utf-8",
            errors="replace",
            env=env
        )

    except subprocess.TimeoutExpired:
        return "ERROR: execution timed out after 30 seconds."

    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"

    finally:
        if path and os.path.exists(path):
            os.unlink(path)

    if proc.returncode != 0:
        return "ERROR:\n" + proc.stderr[-1500:]

    return (proc.stdout or "(no output; use print())")[:MAX_CHARS]
