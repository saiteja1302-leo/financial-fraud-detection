-- Requires MySQL 8.0+ (window functions and CTEs)
CREATE DATABASE IF NOT EXISTS paysim_fraud;
USE paysim_fraud;

DROP TABLE IF EXISTS transactions;

CREATE TABLE transactions (
    tx_id            BIGINT AUTO_INCREMENT PRIMARY KEY,
    step             INT,
    type             VARCHAR(20),
    amount           DECIMAL(14,2),
    name_orig        VARCHAR(20),
    old_balance_org  DECIMAL(14,2),
    new_balance_org  DECIMAL(14,2),
    name_dest        VARCHAR(20),
    old_balance_dest DECIMAL(14,2),
    new_balance_dest DECIMAL(14,2),
    is_fraud         TINYINT,
    is_flagged_fraud TINYINT
);
