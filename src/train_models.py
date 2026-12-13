"""Train, evaluate and explain fraud-detection models on the SQL `features` table.

Run from the project root:
    python src/train_models.py

Models: Logistic Regression (baseline), XGBoost (main), Isolation Forest (unsupervised).
Two feature sets are compared:
    full     - uses everything, including balances AFTER the transaction
    realtime - only information known BEFORE the transaction completes

Split is by TIME (step), never random: train <= 500 < validation <= 600 < test.
"""

# %% Imports and settings
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")  # save plots to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, DMatrix


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

REPORTS = os.path.join(ROOT, "reports")
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")

for directory in (REPORTS, MODELS, DATA):
    os.makedirs(directory, exist_ok=True)

TRAIN_END, VAL_END = 500, 600  # time-based split on `step`
TARGET_RECALL = 0.90  # business goal: catch ~90% of fraud
RANDOM_STATE = 42

FULL = [
    "hour_of_day", "is_transfer", "amount", "old_balance_org",
    "new_balance_org", "old_balance_dest", "new_balance_dest",
    "orig_drained", "error_balance_orig", "error_balance_dest",
    "amount_ratio", "dest_zero_balance", "orig_tx_count_prev",
    "orig_hours_since_last", "dest_tx_count_prev",
    "dest_hours_since_last",
]

REALTIME = [
    "hour_of_day", "is_transfer", "amount", "old_balance_org",
    "old_balance_dest", "amount_ratio", "amount_ge_balance",
    "dest_old_zero", "orig_tx_count_prev", "orig_hours_since_last",
    "dest_tx_count_prev", "dest_hours_since_last",
]

SKEWED = [
    "amount", "old_balance_org", "new_balance_org", "old_balance_dest",
    "new_balance_dest", "error_balance_orig", "error_balance_dest",
    "amount_ratio",
]

QUERY = """
SELECT
    tx_id,
    step,
    hour_of_day,
    is_transfer,
    CAST(amount AS DOUBLE) AS amount,
    CAST(old_balance_org AS DOUBLE) AS old_balance_org,
    CAST(new_balance_org AS DOUBLE) AS new_balance_org,
    CAST(old_balance_dest AS DOUBLE) AS old_balance_dest,
    CAST(new_balance_dest AS DOUBLE) AS new_balance_dest,
    orig_drained,
    CAST(error_balance_orig AS DOUBLE) AS error_balance_orig,
    CAST(error_balance_dest AS DOUBLE) AS error_balance_dest,
    CAST(amount_ratio AS DOUBLE) AS amount_ratio,
    dest_zero_balance,
    orig_tx_count_prev,
    orig_hours_since_last,
    dest_tx_count_prev,
    dest_hours_since_last,
    is_fraud
FROM features
"""


def load_features():
    """Load the engineered feature table from MySQL."""
    if __package__:
        from .db import get_engine
    else:
        from src.db import get_engine

    df = pd.read_sql(QUERY, get_engine())

    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df


# %% Load data
t0 = time.time()
df = load_features()

df["amount_ge_balance"] = (
    df["amount"] >= df["old_balance_org"]
).astype(int)
df["dest_old_zero"] = (df["old_balance_dest"] == 0).astype(int)
df = df.fillna(-1)

print(f"Loaded {len(df):,} rows in {time.time() - t0:.0f}s")

train = df[df["step"] <= TRAIN_END]
val = df[(df["step"] > TRAIN_END) & (df["step"] <= VAL_END)]
test = df[df["step"] > VAL_END]

for name, part in (("train", train), ("val", val), ("test", test)):
    print(
        f"{name:5s}: {len(part):>9,} rows, "
        f"{int(part['is_fraud'].sum()):>5,} fraud"
    )

y_tr, y_va, y_te = (
    part["is_fraud"].astype(int).values
    for part in (train, val, test)
)


# %% Helpers
def signed_log(X):
    """Apply signed log transformation to highly skewed features."""
    X = X.copy()

    for column in SKEWED:
        if column in X.columns:
            X[column] = np.sign(X[column]) * np.log1p(np.abs(X[column]))

    return X


def pick_threshold(y_true, scores, target_recall=TARGET_RECALL):
    """Highest threshold (best precision) that still reaches target recall."""
    _, recall, thresholds = precision_recall_curve(y_true, scores)
    acceptable = np.where(recall[:-1] >= target_recall)[0]

    return thresholds[acceptable[-1]] if len(acceptable) else thresholds[0]


def evaluate(name, s_val, s_test):
    threshold = pick_threshold(y_va, s_val)  # chosen on VALIDATION only
    predictions = s_test >= threshold

    tn, fp, fn, tp = confusion_matrix(
        y_te, predictions, labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "pr_auc": average_precision_score(y_te, s_test),
        "roc_auc": roc_auc_score(y_te, s_test),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "caught": int(tp),
        "missed": int(fn),
        "false_alarms": int(fp),
        "threshold": float(threshold),
    }


results, curves, models = [], {}, {}


def record(name, s_val, s_test):
    results.append(evaluate(name, s_val, s_test))
    precision, recall, _ = precision_recall_curve(y_te, s_test)
    curves[name] = (recall, precision)

    print(
        f"  done: {name} (PR-AUC {results[-1]['pr_auc']:.3f})",
        flush=True,
    )


# %% Train all models
for set_name, columns in (("full", FULL), ("realtime", REALTIME)):
    Xtr, Xva, Xte = train[columns], val[columns], test[columns]

    print(f"\n[{set_name}] Logistic Regression ...", flush=True)

    logistic_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=300),
    )
    logistic_model.fit(signed_log(Xtr), y_tr)

    record(
        f"LogReg ({set_name})",
        logistic_model.predict_proba(signed_log(Xva))[:, 1],
        logistic_model.predict_proba(signed_log(Xte))[:, 1],
    )

    print(f"[{set_name}] XGBoost ...", flush=True)

    scale_pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    xgb_model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=30,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    xgb_model.fit(
        Xtr,
        y_tr,
        eval_set=[(Xva, y_va)],
        verbose=False,
    )

    record(
        f"XGBoost ({set_name})",
        xgb_model.predict_proba(Xva)[:, 1],
        xgb_model.predict_proba(Xte)[:, 1],
    )

    xgb_model.save_model(
        os.path.join(MODELS, f"xgb_{set_name}.json")
    )
    models[set_name] = xgb_model


print("\n[full] Isolation Forest (unsupervised, no labels used) ...", flush=True)

sample = train[FULL].sample(
    n=min(300_000, len(train)),
    random_state=RANDOM_STATE,
)

isolation_model = IsolationForest(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1,
).fit(sample)

record(
    "IsolationForest (full)",
    -isolation_model.score_samples(val[FULL]),
    -isolation_model.score_samples(test[FULL]),
)


# %% Report
res = pd.DataFrame(results).round(4)
res.to_csv(os.path.join(REPORTS, "metrics.csv"), index=False)

print("\n=== TEST RESULTS (threshold tuned on validation for ~90% recall) ===")
print(res.drop(columns="threshold").to_string(index=False))

plt.figure(figsize=(8, 6))
for name, (recall, precision) in curves.items():
    plt.plot(recall, precision, label=name)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall curves (test set)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS, "pr_curves.png"), dpi=150)
plt.close()


# %% Explain with native XGBoost SHAP contributions
print("\nGenerating SHAP feature explanations...", flush=True)

# Get the threshold selected using validation data
# Use the exact (unrounded) threshold from `results`; `res` is rounded to 4
# decimals, which shifted the cutoff inside a cluster of near-identical scores.
threshold = next(
    r["threshold"] for r in results if r["model"] == "XGBoost (full)"
)

# Calculate fraud probabilities
scores = models["full"].predict_proba(test[FULL])[:, 1]

# Save scores for ALL test transactions
scored_test = test.assign(score=scores)
scored_test.to_csv(
    os.path.join(DATA, "test_scored_transactions.csv"),
    index=False,
)

print(f"Saved scores for {len(scored_test):,} test transactions")

# Select flagged transactions
flagged = scored_test[scored_test["score"] >= threshold].copy()
flagged = flagged.sort_values("score", ascending=False)

# Calculate SHAP contributions using XGBoost directly
booster = models["full"].get_booster()

# Calculate contributions for flagged transactions
if len(flagged) > 0:
    dmatrix = DMatrix(flagged[FULL], feature_names=FULL)
    contributions = booster.predict(dmatrix, pred_contribs=True)

    # Last column is the bias term, not a feature
    feature_contributions = contributions[:, :-1]

    # Top 3 features pushing each transaction TOWARD fraud (positive SHAP only)
    def get_top_factors(values, contribs, k=3):
        parts = [
            f"{FULL[i]}={values[i]:g} ({contribs[i]:+.2f})"
            for i in np.argsort(-contribs)[:k]
            if contribs[i] > 0
        ]
        return "; ".join(parts)

    flagged["top_factors"] = [
        get_top_factors(values, row)
        for values, row in zip(flagged[FULL].values, feature_contributions)
    ]
else:
    flagged["top_factors"] = pd.Series(dtype=str)

# Save flagged transactions
flagged.to_csv(
    os.path.join(DATA, "flagged_transactions.csv"),
    index=False,
)

print(
    f"Saved {len(flagged):,} flagged transactions "
    "with SHAP top factors."
)


# Generate global SHAP feature importance plot
sample_test = test[FULL].sample(
    n=min(5000, len(test)),
    random_state=RANDOM_STATE,
)

if len(sample_test) > 0:
    sample_matrix = DMatrix(sample_test, feature_names=FULL)

    sample_contributions = booster.predict(
        sample_matrix,
        pred_contribs=True,
    )

    mean_importance = np.abs(
        sample_contributions[:, :-1]
    ).mean(axis=0)

    order = np.argsort(mean_importance)

    plt.figure(figsize=(9, 7))
    plt.barh(
        np.array(FULL)[order],
        mean_importance[order],
    )
    plt.xlabel("Mean absolute SHAP contribution")
    plt.title("XGBoost SHAP Feature Importance")
    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORTS, "shap_summary.png"),
        dpi=150,
    )
    plt.close()

    print("Saved reports/shap_summary.png")

print(f"Total time: {time.time() - t0:.0f}s")