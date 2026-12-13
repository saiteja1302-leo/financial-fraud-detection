"""Explain flagged transactions in plain English.

Run from the project root:   python src/explain_flagged.py

- With a real ANTHROPIC_API_KEY in .env  -> Claude writes the explanations.
- Without a key (or if the API call fails) -> a rule-based template writes them,
  so the script always works.

Grounding: the model only sees facts from the data (amounts, balances, the top
SHAP factors). It is told to use ONLY those facts, and it is never shown the
true fraud label.
"""
import os
import re

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
IN_PATH = os.path.join(ROOT, "data", "flagged_transactions.csv")
OUT_PATH = os.path.join(ROOT, "reports", "explanations.csv")

N_EXPLAIN = 10                  # how many flagged transactions to explain
MODEL = "claude-haiku-5-5"      # fast and cheap; change if you like
RANDOM_STATE = 42

SYSTEM_PROMPT = (
    "You are a fraud analyst assistant. Using ONLY the facts provided, write exactly "
    "two plain-English sentences explaining why this transaction was flagged as "
    "suspicious. Mention the amount and the strongest factors. Do not invent any "
    "details such as names, places, motives or events that are not in the facts. "
    "Do not say the transaction is definitely fraud; say it was flagged. "
    "Never describe a factor whose value is 0 as a mismatch or discrepancy."
)

GLOSSARY = {
    "orig_drained": "the sender's account was emptied to zero by this transaction",
    "dest_zero_balance": "the receiver's balance was zero before and after the transaction",
    "error_balance_orig": "difference between the sender's balance change and the amount sent; "
                          "0 means the balance change matched the amount exactly (in this dataset "
                          "a value of 0 is more typical of fraud than of normal transactions)",
    "error_balance_dest": "amount that did not show up in the receiver's balance "
                          "(a large number means the money did not arrive as expected)",
    "amount_ratio": "amount as a fraction of the sender's balance before the transaction",
    "amount": "the transaction amount",
    "is_transfer": "1 means a transfer, 0 means a cash-out",
    "hour_of_day": "hour of day in the simulation clock (0-23)",
    "old_balance_org": "sender's balance before the transaction",
    "new_balance_org": "sender's balance after the transaction",
    "old_balance_dest": "receiver's balance before the transaction",
    "new_balance_dest": "receiver's balance after the transaction",
    "dest_tx_count_prev": "number of earlier transactions received by this receiver",
    "dest_hours_since_last": "hours since the receiver last received a transaction (-1 = never)",
    "orig_tx_count_prev": "number of earlier transactions by this sender",
    "orig_hours_since_last": "hours since the sender's previous transaction (-1 = none)",
}


def facts_for(row):
    tx_type = "TRANSFER" if row["is_transfer"] == 1 else "CASH_OUT"
    lines = [
        f"Transaction type: {tx_type}",
        f"Amount: {row['amount']:,.2f}",
        f"Hour of day: {int(row['hour_of_day'])}",
        f"Sender balance before -> after: {row['old_balance_org']:,.2f} -> {row['new_balance_org']:,.2f}",
        f"Receiver balance before -> after: {row['old_balance_dest']:,.2f} -> {row['new_balance_dest']:,.2f}",
        f"Sender balance discrepancy (error_balance_orig): {row['error_balance_orig']:,.2f}",
        f"Sender account emptied: {'yes' if row['orig_drained'] == 1 else 'no'}",
        f"Receiver balance stayed at zero: {'yes' if row['dest_zero_balance'] == 1 else 'no'}",
        f"Earlier transactions received by this receiver: {int(row['dest_tx_count_prev'])}",
        f"Model risk score (0-1): {row['score']:.2f}",
        f"Top factors pushing toward fraud (feature=value (strength)): {row['top_factors']}",
    ]
    used = [f for f in GLOSSARY if re.search(rf"\b{f}\b", str(row["top_factors"]))]
    if used:
        lines.append("Factor meanings: " + "; ".join(f"{f} = {GLOSSARY[f]}" for f in used))
    return "\n".join(lines)


def template_explanation(row):
    tx_type = "transfer" if row["is_transfer"] == 1 else "cash-out"
    reasons = []
    if row["orig_drained"] == 1:
        reasons.append(f"it emptied the sender's account "
                       f"({row['old_balance_org']:,.0f} down to {row['new_balance_org']:,.0f})")
    if row["dest_zero_balance"] == 1:
        reasons.append("the receiver's balance stayed at zero")
    elif abs(row["error_balance_dest"]) > 0.01:
        reasons.append(f"{abs(row['error_balance_dest']):,.0f} of the amount did not appear "
                       f"in the receiver's balance")
    if row["dest_tx_count_prev"] == 0:
        reasons.append("the receiver had no earlier incoming transactions")
    if not reasons:
        reasons.append("the model's combined risk factors were high")
    first = (f"This {tx_type} of {row['amount']:,.0f} was flagged because "
             f"{'; '.join(reasons[:3])}.")
    second = f"The model's risk score for it was {row['score']:.2f}."
    return f"{first} {second}"


def make_llm_explainer():
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key or key.startswith("your_api_key"):
        return None
    try:
        import anthropic
        return anthropic.Anthropic(api_key=key)
    except Exception as e:
        print("Could not start the Anthropic client:", e)
        return None


def main():
    if not os.path.exists(IN_PATH):
        raise SystemExit("data/flagged_transactions.csv not found. Run src/train_models.py first.")
    flagged = pd.read_csv(IN_PATH)
    if "top_factors" not in flagged.columns:
        raise SystemExit("flagged_transactions.csv has no 'top_factors' column. "
                         "Re-run src/train_models.py with the updated version.")

    sample = flagged.sample(n=min(N_EXPLAIN, len(flagged)), random_state=RANDOM_STATE)
    client = make_llm_explainer()
    print("Mode:", f"Claude ({MODEL})" if client else "template (no API key found)", "\n")

    rows = []
    for _, row in sample.iterrows():
        text, source = None, "template"
        if client:
            try:
                msg = client.messages.create(
                    model=MODEL, max_tokens=250, system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": facts_for(row)}])
                text, source = msg.content[0].text.strip(), "claude"
            except Exception as e:
                print(f"API call failed ({type(e).__name__}: {e}); using template instead.")
                client = None
        if text is None:
            text = template_explanation(row)
        rows.append({"tx_id": int(row["tx_id"]), "score": round(float(row["score"]), 3),
                     "actually_fraud": int(row["is_fraud"]), "source": source,
                     "explanation": text})
        print(f"tx {int(row['tx_id'])} (score {row['score']:.2f}, "
              f"actually fraud: {int(row['is_fraud'])})\n  {text}\n")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_PATH, index=False)
    print(f"Saved {len(rows)} explanations to reports/explanations.csv")


if __name__ == "__main__":
    main()

