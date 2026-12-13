"""Load paysim.csv into the MySQL transactions table in chunks."""
import os
import time
import pandas as pd
from sqlalchemy import text
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.db import get_engine  # noqa: E402

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "paysim.csv")
CHUNK_SIZE = 20000

COLUMN_MAP = {
    "step": "step",
    "type": "type",
    "amount": "amount",
    "nameOrig": "name_orig",
    "oldbalanceOrg": "old_balance_org",
    "newbalanceOrig": "new_balance_org",
    "nameDest": "name_dest",
    "oldbalanceDest": "old_balance_dest",
    "newbalanceDest": "new_balance_dest",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
}


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found at {os.path.abspath(CSV_PATH)}")

    engine = get_engine()

    # Start clean so re-running never creates duplicates
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE transactions"))

    start = time.time()
    total = 0
    for chunk in pd.read_csv(CSV_PATH, chunksize=CHUNK_SIZE):
        chunk = chunk.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())]
        chunk.to_sql("transactions", engine, if_exists="append",
                     index=False, method="multi")
        total += len(chunk)
        print(f"Loaded {total:,} rows ({time.time() - start:.0f}s)", flush=True)

    print("Creating indexes...")
    index_sql = [
        "CREATE INDEX idx_orig_step ON transactions (name_orig, step)",
        "CREATE INDEX idx_dest ON transactions (name_dest)",
        "CREATE INDEX idx_type ON transactions (type)",
    ]
    with engine.begin() as conn:
        for stmt in index_sql:
            try:
                conn.execute(text(stmt))
            except Exception as e:
                print(f"Skipped (probably exists): {stmt}\n  {e}")

    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()
    print(f"Done. Total rows in table: {count:,} (expected 6,362,620)")


if __name__ == "__main__":
    main()

