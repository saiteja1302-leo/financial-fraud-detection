# Fraud / Anomaly Detection with SQL + ML + LLM

Detect fraudulent mobile-money transactions (PaySim dataset) using MySQL for
feature engineering, XGBoost / Isolation Forest for detection, and (planned) an
LLM to explain flagged transactions in plain English.

## Project structure
```
data/        raw CSV and flagged transactions (CSV not tracked by git)
models/      saved XGBoost models
notebooks/   optional notebooks
reports/     metrics, precision-recall curves, feature importance plots
sql/         numbered SQL scripts (run in order)
src/         Python code (db connection, data loader, model training)
```

## Setup
1. Install MySQL 8.0+, Python 3.10+, VS Code, Git. On a Mac also run `brew install libomp` (needed by XGBoost).
2. Create the environment:
   ```
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in your MySQL password and API key.
4. Download PaySim from Kaggle ("Synthetic Financial Datasets For Fraud Detection"),
   rename it `paysim.csv`, and place it in `data/`.

## How to run
```
# 1. Create the database and table
/usr/local/mysql/bin/mysql -u root -p < sql/01_create_tables.sql

# 2. Load the CSV (about 10 minutes)
python src/load_data.py

# 3. Explore the data
/usr/local/mysql/bin/mysql -t -u root -p < sql/03_explore.sql

# 4. Build the features table in SQL
/usr/local/mysql/bin/mysql -t -u root -p < sql/04_feature_engineering.sql

# 5. Train and evaluate the models (about 1 minute)
python src/train_models.py
```

## Roadmap
- [x] Load data and verify row count (6,362,620 rows)
- [x] Explore data in SQL
- [x] Engineer features in SQL
- [x] Time-based train/validation/test split
- [x] Train logistic regression, XGBoost, Isolation Forest
- [x] Evaluate (precision, recall, PR-AUC) and tune threshold
- [ ] SHAP feature importance plots
- [ ] LLM explanation layer
- [ ] Streamlit dashboard

## Data exploration findings
- 8,213 fraud cases out of 6,362,620 transactions (0.13%).
- Fraud occurs only in TRANSFER and CASH_OUT; TRANSFER is about 4x riskier (0.77% vs 0.18%).
- Average fraud amount is about 1.47M vs 178K for normal transactions.
- 98% of fraud empties the sender's account (8,012 of 8,213).
- Transactions to a receiver whose balance stays at zero are 70% fraud.
- Fraud counts are flat across hours, but normal volume drops at night, so the fraud rate peaks at 3-5 AM.

## Results

Time-based split: train on steps 1-500, validate on 501-600, test on 601-743
(1,600 fraud cases in the test set). Decision thresholds were tuned on the
validation set to target about 90% recall.

| Model | PR-AUC | Precision | Recall | Caught | Missed | False alarms |
|---|---|---|---|---|---|---|
| LogReg (full) | 0.9985 | 1.00 | 0.82 | 1,310 | 290 | 0 |
| XGBoost (full) | 0.9996 | 1.00 | 0.96 | 1,538 | 62 | 0 |
| LogReg (realtime) | 0.9215 | 0.74 | 0.91 | 1,448 | 152 | 513 |
| XGBoost (realtime) | 0.9953 | 0.98 | 0.89 | 1,424 | 176 | 23 |
| Isolation Forest | 0.1480 | 0.05 | 0.89 | 1,428 | 172 | 25,864 |

**Key findings**
- XGBoost beats logistic regression on both feature sets.
- "full" uses balances after the transaction, so its scores are optimistic. "realtime" uses only pre-transaction information: XGBoost catches 89% of fraud (1,424 of 1,600) with 23 false alarms.
- Isolation Forest (no labels) is weak: PR-AUC 0.148 and about 25,900 false alarms.

## Limitations
- PaySim is synthetic and its fraud follows simple patterns, so real-world performance would be lower.
- The "full" feature set uses post-transaction balances, which would not be available in a real-time system.
- Sender history features are nearly empty (only 1,779 rows have a repeat sender).
- One time-based split was used; results were not checked across multiple time windows.
- The threshold targets 90% recall; real business costs of missed fraud vs false alarms were not modeled.