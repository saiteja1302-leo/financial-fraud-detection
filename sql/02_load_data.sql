-- Step 1: enable local file loading on the server (run once)
SET GLOBAL local_infile = 1;

-- Step 2: connect your client with local infile enabled
--   mysql CLI:  mysql --local-infile=1 -u root -p
--   DBeaver:    driver property allowLoadLocalInfile=true
--   Workbench:  Advanced tab -> OPT_LOCAL_INFILE=1

USE paysim_fraud;

-- Step 3: EDIT THE PATH below to where your CSV is (use forward slashes)
-- If you get line-ending errors on Windows, change '\n' to '\r\n'
LOAD DATA LOCAL INFILE 'C:/path/to/fraud-detection-project/data/paysim.csv'
INTO TABLE transactions
FIELDS TERMINATED BY ','
LINES TERMINATED BY '\n'
IGNORE 1 LINES
(step, type, amount, name_orig, old_balance_org, new_balance_org,
 name_dest, old_balance_dest, new_balance_dest, is_fraud, is_flagged_fraud);

-- Step 4: indexes AFTER loading (much faster)
CREATE INDEX idx_orig_step ON transactions (name_orig, step);
CREATE INDEX idx_dest      ON transactions (name_dest);
CREATE INDEX idx_type      ON transactions (type);

-- Sanity check: expect 6,362,620
SELECT COUNT(*) AS total_rows FROM transactions;
