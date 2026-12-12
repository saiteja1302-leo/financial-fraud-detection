
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

FILES = [
    ROOT / "data" / "test_scored_transactions.csv",
    ROOT / "data" / "flagged_transactions.csv",
]

for file in FILES:
    print("\n" + "=" * 65)
    print(f"FILE: {file.name}")
    print("=" * 65)

    if not file.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(file)
    print(f"Rows: {len(df):,}")
    print("\nColumns:")
    print(df.columns.tolist())

    score_cols = [
        col for col in df.columns
        if any(word in col.lower() for word in
               ["score", "prob", "risk", "prediction"])
    ]

    if not score_cols:
        print("\nNo obvious score columns found.")
        continue

    for col in score_cols:
        values = pd.to_numeric(df[col], errors="coerce").dropna()

        print(f"\n--- {col} ---")
        print(values.describe())
        print("Unique values:", values.nunique())

        print("\nMost common values:")
        print(values.value_counts().head(10).to_string())

        print("\nRisk bands:")
        print("Low (<0.40):", (values < 0.40).sum())
        print("Medium (0.40–0.69):", 
              ((values >= 0.40) & (values < 0.70)).sum())
        print("High (0.70–0.89):",
              ((values >= 0.70) & (values < 0.90)).sum())
        print("Critical (>=0.90):", (values >= 0.90).sum())

print("\nDIAGNOSTIC COMPLETE")

