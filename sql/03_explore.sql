USE paysim_fraud;

-- 1. Overall fraud rate (expect ~0.13%)
SELECT COUNT(*) AS total_tx,
       SUM(is_fraud) AS fraud_tx,
       ROUND(100 * AVG(is_fraud), 4) AS fraud_pct
FROM transactions;

-- 2. Fraud by transaction type (fraud only in TRANSFER and CASH_OUT)
SELECT type,
       COUNT(*) AS total_tx,
       SUM(is_fraud) AS fraud_tx,
       ROUND(100 * AVG(is_fraud), 4) AS fraud_pct
FROM transactions
GROUP BY type
ORDER BY fraud_tx DESC;

-- 3. Amount: fraud vs non-fraud
SELECT is_fraud,
       ROUND(AVG(amount), 2) AS avg_amount,
       MAX(amount)           AS max_amount
FROM transactions
GROUP BY is_fraud;

-- 4. Fraud by hour of day (1 step = 1 hour)
SELECT step % 24 AS hour_of_day,
       COUNT(*) AS total_tx,
       SUM(is_fraud) AS fraud_tx,
       ROUND(100 * AVG(is_fraud), 4) AS fraud_pct
FROM transactions
GROUP BY step % 24
ORDER BY hour_of_day;

-- 5. How many sender accounts transact more than once?
SELECT SUM(tx_count > 1) AS repeat_senders,
       COUNT(*)          AS total_senders
FROM (
    SELECT name_orig, COUNT(*) AS tx_count
    FROM transactions
    GROUP BY name_orig
) t;

-- 6. Performance of the built-in rule (is_flagged_fraud)
SELECT is_flagged_fraud, is_fraud, COUNT(*) AS n
FROM transactions
GROUP BY is_flagged_fraud, is_fraud;
