"""Superstore ETL: raw CSV -> cleaned CSV + SQLite table `data` + etl_report.json."""
import json
import re
import sqlite3
import sys

import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "superstore_sales.csv"

# ---------------- 1. EXTRACT ----------------
try:
    raw = pd.read_csv(SRC, encoding="utf-8", dtype={"Postal Code": "string"})
except UnicodeDecodeError:
    raw = pd.read_csv(SRC, encoding="latin-1", dtype={"Postal Code": "string"})
report = {"rows_extracted": len(raw), "columns_extracted": raw.shape[1]}
print("Extracted:", raw.shape)

# ---------------- 2. TRANSFORM ----------------
df = raw.copy()
df.columns = [re.sub(r"[^0-9a-zA-Z]+", "_", c).strip("_").lower() for c in df.columns]

for c in df.select_dtypes(include=["object", "string"]).columns:
    df[c] = df[c].str.strip()

report["missing_values"] = {k: int(v) for k, v in df.isna().sum().items() if v}

# This file mixes two date styles: "4/15/2017" and "11-08-2016". In BOTH the first number
# is the month (checked against the first rows of the original Superstore data), so we
# turn "-" into "/" and parse everything as month/day/year.
for c in [c for c in ("order_date", "ship_date") if c in df.columns]:
    s = df[c].astype("string").str.strip()
    report[f"{c}_dash_style_rows"] = int(s.str.contains("-", regex=False).sum())
    parsed = pd.to_datetime(s.str.replace("-", "/", regex=False), format="%m/%d/%Y", errors="coerce")
    bad = int(parsed.isna().sum())
    report[f"{c}_unparsed"] = bad
    if bad > 0.01 * len(df):
        sys.exit(f"{c}: {bad} values could not be parsed. Check the date styles.")
    df[c] = parsed.dt.strftime("%Y-%m-%d")
    report[f"{c}_min"], report[f"{c}_max"] = df[c].min(), df[c].max()

for c in ("sales", "quantity", "discount", "profit"):
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        report[f"{c}_non_numeric"] = int(df[c].isna().sum())

# No Order ID in this file, so identical rows may be genuine separate line items:
# we count them but do NOT delete them.
report["exact_duplicate_rows_kept"] = int(df.duplicated().sum())
df["order_month"] = df["order_date"].str[:7]  # YYYY-MM, easy to group by

# ---------------- 3. QUALITY CHECKS ----------------
if "ship_date" in df.columns:
    report["ship_before_order"] = int((df["ship_date"] < df["order_date"]).sum())
if "sales" in df.columns:
    report["negative_sales"] = int((df["sales"] < 0).sum())
if "profit" in df.columns:
    report["negative_profit_rows"] = int((df["profit"] < 0).sum())

# ---------------- 4. LOAD ----------------
df.to_csv("superstore_clean.csv", index=False)
with sqlite3.connect("superstore_clean.db") as con:
    df.to_sql("data", con, if_exists="replace", index=False)
report["rows_loaded"] = len(df)
with open("etl_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
