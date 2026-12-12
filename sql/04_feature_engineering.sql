-- Step 2: Feature engineering (MySQL 8.0+)
-- Builds the `features` table from TRANSFER and CASH_OUT rows only
-- (all fraud in PaySim lives in these two types).
-- Run time on a MacBook Air: expect roughly 3-10 minutes.

USE paysim_fraud;

DROP TABLE IF EXISTS features;

CREATE TABLE features AS
WITH base AS (
    SELECT tx_id, step, type, amount, name_orig, name_dest,
           old_balance_org, new_balance_org,
           old_balance_dest, new_balance_dest,
           is_fraud
    FROM transactions
    WHERE type IN ('TRANSFER', 'CASH_OUT')
),
windowed AS (
    SELECT b.*,
           -- Sender history (earlier transactions only, so no future leakage)
           ROW_NUMBER() OVER (PARTITION BY name_orig ORDER BY step, tx_id) - 1
               AS orig_tx_count_prev,
           step - LAG(step) OVER (PARTITION BY name_orig ORDER BY step, tx_id)
               AS orig_hours_since_last,
           -- Receiver history
           ROW_NUMBER() OVER (PARTITION BY name_dest ORDER BY step, tx_id) - 1
               AS dest_tx_count_prev,
           step - LAG(step) OVER (PARTITION BY name_dest ORDER BY step, tx_id)
               AS dest_hours_since_last
    FROM base b
)
SELECT
    tx_id,
    step,
    step % 24                                                   AS hour_of_day,
    CASE WHEN type = 'TRANSFER' THEN 1 ELSE 0 END               AS is_transfer,
    amount,
    old_balance_org,
    new_balance_org,
    old_balance_dest,
    new_balance_dest,
    -- Origin account fully emptied by this transaction
    CASE WHEN old_balance_org > 0 AND new_balance_org = 0
         THEN 1 ELSE 0 END                                      AS orig_drained,
    -- Balance should change by exactly `amount`; non-zero means anomaly
    ROUND(new_balance_org + amount - old_balance_org, 2)        AS error_balance_orig,
    ROUND(old_balance_dest + amount - new_balance_dest, 2)      AS error_balance_dest,
    -- Share of the sender's balance being moved
    ROUND(amount / NULLIF(old_balance_org, 0), 4)               AS amount_ratio,
    -- Receiver balance untouched before and after (common in PaySim fraud)
    CASE WHEN old_balance_dest = 0 AND new_balance_dest = 0
         THEN 1 ELSE 0 END                                      AS dest_zero_balance,
    orig_tx_count_prev,
    COALESCE(orig_hours_since_last, -1)                         AS orig_hours_since_last,
    dest_tx_count_prev,
    COALESCE(dest_hours_since_last, -1)                         AS dest_hours_since_last,
    is_fraud
FROM windowed;

ALTER TABLE features ADD PRIMARY KEY (tx_id);
CREATE INDEX idx_features_step ON features (step);

-- ---------- Sanity checks ----------
-- Expect 2,770,409 rows and 8,213 fraud
SELECT COUNT(*) AS total_rows, SUM(is_fraud) AS fraud_rows FROM features;

-- Does each flag separate fraud from normal?
SELECT 'orig_drained' AS feature, orig_drained AS value,
       COUNT(*) AS n, SUM(is_fraud) AS fraud, ROUND(100*AVG(is_fraud),3) AS fraud_pct
FROM features GROUP BY orig_drained
UNION ALL
SELECT 'dest_zero_balance', dest_zero_balance,
       COUNT(*), SUM(is_fraud), ROUND(100*AVG(is_fraud),3)
FROM features GROUP BY dest_zero_balance
UNION ALL
SELECT 'is_transfer', is_transfer,
       COUNT(*), SUM(is_fraud), ROUND(100*AVG(is_fraud),3)
FROM features GROUP BY is_transfer;

-- How often do senders / receivers repeat? (tells you which history features carry signal)
SELECT SUM(orig_tx_count_prev > 0) AS repeat_sender_rows,
       SUM(dest_tx_count_prev > 0) AS repeat_dest_rows,
       COUNT(*)                    AS total_rows
FROM features;

