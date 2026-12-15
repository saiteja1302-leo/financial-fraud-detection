# Fraud / Anomaly Detection with SQL + ML + LLM

Detects fraudulent mobile-money transactions in PaySim (a synthetic dataset). MySQL
does the feature engineering, Logistic Regression / XGBoost / Isolation Forest do the
detection, SHAP shows what drives the model, an explanation step turns each flagged
transaction into plain English (template mode by default, Claude optional), and a
Streamlit dashboard presents the results.

## Project structure
```
app.py       Streamlit dashboard
data/        raw dataset (not tracked) and model output CSVs used by the dashboard
models/      saved XGBoost models
reports/     metrics, charts, sample explanations
sql/         numbered SQL scripts (run in order)
src/         Python code: database connection, data loader, training, explanations
```

## Setup
1. Install MySQL 8.0+, Python 3.10+, VS Code, Git. On a Mac also run `brew install libomp` (needed by XGBoost).
2. Create the environment:
   ```
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements-full.txt
   ```
3. Copy `.env.example` to `.env` and fill in your MySQL password (the API key is optional).
4. Download PaySim from Kaggle ("Synthetic Financial Datasets For Fraud Detection"),
   rename it `paysim.csv`, and place it in `data/`. It is not included in the repo (about 470 MB).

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

# 6. Explain flagged transactions
python src/explain_flagged.py

# 7. Launch the dashboard
streamlit run app.py
```

## Data exploration findings
- 8,213 fraud cases out of 6,362,620 transactions (0.13%).
- Fraud occurs only in TRANSFER and CASH_OUT; TRANSFER is about 4x riskier (0.77% vs 0.18%).
- Average fraud amount is about 1.47M vs 178K for normal transactions.
- 98% of fraud empties the sender's account (8,012 of 8,213).
- Transactions to a receiver whose balance stays at zero are 70% fraud.
- Fraud counts are flat across hours, but normal volume drops at night, so the fraud rate peaks at 3-5 AM.

## Results

Only TRANSFER and CASH_OUT transactions are modelled. The split is by time, never random:

| Split | Steps | Transactions | Fraud | Fraud rate |
|---|---|---|---|---|
| Train | 1-500 | 2,645,779 | 5,561 | 0.21% |
| Validation | 501-600 | 81,080 | 1,052 | 1.30% |
| Test | 601-743 | 43,550 | 1,600 | 3.67% |

Decision thresholds were tuned on the validation set to target about 90% recall.

| Model | PR-AUC | Precision | Recall | Caught | Missed | False alarms |
|---|---|---|---|---|---|---|
| LogReg (full) | 0.9985 | 1.00 | 0.82 | 1,310 | 290 | 0 |
| XGBoost (full) | 0.9996 | 1.00 | 0.96 | 1,538 | 62 | 0 |
| LogReg (realtime) | 0.9215 | 0.74 | 0.91 | 1,448 | 152 | 513 |
| XGBoost (realtime) | 0.9953 | 0.98 | 0.89 | 1,424 | 176 | 23 |
| Isolation Forest | 0.1480 | 0.05 | 0.89 | 1,428 | 172 | 25,864 |

![Precision-recall curves](reports/pr_curves.png)
![Feature importance (mean absolute SHAP value)](reports/shap_summary.png)

**Key findings**
- XGBoost beats logistic regression on both feature sets; the gap is largest on "realtime" (PR-AUC 0.995 vs 0.92).
- "full" uses balances after the transaction, so it is optimistic. "realtime" uses only pre-transaction information: XGBoost catches 89% of fraud (1,424 of 1,600) with 23 false alarms.
- Isolation Forest (no labels) is weak: PR-AUC 0.148, and its curve ends near 0.04, which is the test fraud rate (what random guessing would give).
- The model leans heavily on one feature. `error_balance_orig` has a mean |SHAP| of about 2.4, roughly 3x the next feature. In the test set, 1,592 of 1,600 frauds have it at 0, but so do about 11% of normal transactions (4,649 of 41,950).

## LLM explanations

`src/explain_flagged.py` turns each flagged transaction into two plain-English sentences.
The explanation is built only from the transaction's own facts (amounts, balances) and
its top SHAP factors, and the true fraud label is never shown to the model.

- Without an API key it uses a rule-based template (this is how the sample file in
  `reports/explanations.csv` was generated).
- With `ANTHROPIC_API_KEY` set in `.env`, Claude writes the explanations instead.

Example (template mode):
> This transfer of 6,575,903 was flagged because it emptied the sender's account (6,575,903 down to 0); the receiver's balance stayed at zero; the receiver had no earlier incoming transactions. The model's risk score for it was 0.55.

## Dashboard

```
streamlit run app.py
```

Pages: Overview, Model Performance, Fraud Analytics, Transaction Explorer, Explanations.
It reads the CSVs in `data/` and `reports/` produced by `train_models.py` and
`explain_flagged.py`; it does not connect to MySQL. The output CSVs are included in the
repo, so the dashboard runs without MySQL or the PaySim download.

## Limitations
- PaySim is synthetic and its fraud follows simple patterns, so real-world performance would be lower.
- The "full" feature set uses post-transaction balances, which would not be available in a real-time system.
- Fraud prevalence rises over time (0.21% in training, 1.30% in validation, 3.67% in test) because PaySim's normal volume shrinks while fraud does not. Precision and false-alarm counts are therefore measured at a higher fraud rate than in training. At the overall 0.30% rate, my rough estimate is that XGBoost (realtime) precision would be about 83%, not 98%.
- Scores are tightly clustered: XGBoost (full) gives almost the same score (about 0.5498) to 1,584 of 1,600 test frauds, so recall is 96% at the validation-tuned threshold but 99% with a slightly lower cutoff.
- Scores are not calibrated probabilities, because the model is trained with class weighting.
- The model relies on balance-bookkeeping patterns (`error_balance_orig`) that are likely simulator artifacts.
- Sender history features are nearly empty (only 1,779 rows have a repeat sender).
- One time-based split was used; results were not checked across multiple time windows.
- The threshold targets 90% recall; the real costs of missed fraud versus false alarms were not modelled.
- Explanations restate model inputs and top factors; they were not independently validated.

## Roadmap
- [x] Load data and verify row count (6,362,620 rows)
- [x] Explore data in SQL
- [x] Engineer features in SQL
- [x] Time-based train/validation/test split
- [x] Train logistic regression, XGBoost, Isolation Forest
- [x] Evaluate (precision, recall, PR-AUC) and tune the threshold
- [x] SHAP feature importance
- [x] Plain-English explanation layer
- [x] Streamlit dashboard
