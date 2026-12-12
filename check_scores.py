
import pandas as pd

df = pd.read_csv("data/flagged_transactions.csv")

print("\n--- SCORE DISTRIBUTION ---")
print(df["score"].describe())

print("\n--- UNIQUE SCORES ---")
print(df["score"].nunique())

print("\n--- TOP 20 SCORES ---")
print(df["score"].head(20).to_string(index=False))

print("\n--- SCORE COUNTS ---")
print(df["score"].value_counts().head(10))
