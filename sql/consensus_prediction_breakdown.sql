-- ====================================================================================
-- TABLE 5: S. aureus INTERNAL — Consensus vs Average Prediction Metrics
-- ====================================================================================
-- Only SA has individual_predictions stored in the database.
-- EC and CA do NOT have individual model predictions — cannot compute consensus.
--
-- Consensus = ALL 5 models individually predict active (prob > 0.416)
-- Average   = mean(prob) > 0.416 (= ensemble_prediction in compounds table)
--
-- Run in DBeaver against the fragments analysis database.
-- ====================================================================================


-- ============================================================
-- SECTION 1: Verify individual_predictions exist for SA only
-- ============================================================
SELECT pathogen_id, COUNT(DISTINCT compound_id) AS n_compounds, COUNT(*) AS n_rows
FROM individual_predictions
GROUP BY pathogen_id;


-- ============================================================
-- SECTION 2: SA Internal — Average Prediction confusion matrix
-- (verification of Table 4 values)
-- ============================================================
SELECT
    'AVERAGE_PREDICTION' AS method,
    COUNT(*) AS n_total,
    SUM(CASE WHEN target = 1 THEN 1 ELSE 0 END) AS n_active,
    SUM(CASE WHEN target = 0 THEN 1 ELSE 0 END) AS n_inactive,
    SUM(CASE WHEN prediction = 1 AND target = 1 THEN 1 ELSE 0 END) AS TP,
    SUM(CASE WHEN prediction = 1 AND target = 0 THEN 1 ELSE 0 END) AS FP,
    SUM(CASE WHEN prediction = 0 AND target = 0 THEN 1 ELSE 0 END) AS TN,
    SUM(CASE WHEN prediction = 0 AND target = 1 THEN 1 ELSE 0 END) AS FN
FROM compounds
WHERE pathogen_id = 's_aureus';


-- ============================================================
-- SECTION 3: SA Internal — Consensus Prediction confusion matrix
-- ============================================================
WITH consensus AS (
    SELECT
        ip.compound_id,
        COUNT(*) AS n_models,
        SUM(CASE WHEN ip.prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active_models
    FROM individual_predictions ip
    WHERE ip.pathogen_id = 's_aureus'
    GROUP BY ip.compound_id
    HAVING COUNT(*) = 5
)
SELECT
    'CONSENSUS_PREDICTION' AS method,
    COUNT(*) AS n_total,
    SUM(CASE WHEN c.target = 1 THEN 1 ELSE 0 END) AS n_active,
    SUM(CASE WHEN c.target = 0 THEN 1 ELSE 0 END) AS n_inactive,
    SUM(CASE WHEN con.n_active_models = 5 AND c.target = 1 THEN 1 ELSE 0 END) AS TP,
    SUM(CASE WHEN con.n_active_models = 5 AND c.target = 0 THEN 1 ELSE 0 END) AS FP,
    SUM(CASE WHEN con.n_active_models < 5 AND c.target = 0 THEN 1 ELSE 0 END) AS TN,
    SUM(CASE WHEN con.n_active_models < 5 AND c.target = 1 THEN 1 ELSE 0 END) AS FN,
    SUM(CASE WHEN con.n_active_models = 5 THEN 1 ELSE 0 END) AS n_pred_active_consensus
FROM consensus con
JOIN compounds c ON con.compound_id = c.compound_id AND c.pathogen_id = 's_aureus';


-- ============================================================
-- SECTION 4: SA Internal — Full metrics for both methods
-- ============================================================
WITH
avg_pred AS (
    SELECT
        SUM(CASE WHEN prediction = 1 AND target = 1 THEN 1 ELSE 0 END) AS tp,
        SUM(CASE WHEN prediction = 1 AND target = 0 THEN 1 ELSE 0 END) AS fp,
        SUM(CASE WHEN prediction = 0 AND target = 0 THEN 1 ELSE 0 END) AS tn,
        SUM(CASE WHEN prediction = 0 AND target = 1 THEN 1 ELSE 0 END) AS fn
    FROM compounds
    WHERE pathogen_id = 's_aureus'
),
consensus_pred AS (
    SELECT
        ip.compound_id,
        SUM(CASE WHEN ip.prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active_models
    FROM individual_predictions ip
    WHERE ip.pathogen_id = 's_aureus'
    GROUP BY ip.compound_id
    HAVING COUNT(*) = 5
),
con_metrics AS (
    SELECT
        SUM(CASE WHEN cp.n_active_models = 5 AND c.target = 1 THEN 1 ELSE 0 END) AS tp,
        SUM(CASE WHEN cp.n_active_models = 5 AND c.target = 0 THEN 1 ELSE 0 END) AS fp,
        SUM(CASE WHEN cp.n_active_models < 5 AND c.target = 0 THEN 1 ELSE 0 END) AS tn,
        SUM(CASE WHEN cp.n_active_models < 5 AND c.target = 1 THEN 1 ELSE 0 END) AS fn
    FROM consensus_pred cp
    JOIN compounds c ON cp.compound_id = c.compound_id AND c.pathogen_id = 's_aureus'
)
SELECT
    'AVERAGE' AS method,
    ap.tp, ap.fp, ap.tn, ap.fn,
    ROUND(ap.tp::numeric / NULLIF(ap.tp + ap.fn, 0), 3) AS recall,
    ROUND(ap.tp::numeric / NULLIF(ap.tp + ap.fp, 0), 3) AS precision,
    ROUND(ap.tn::numeric / NULLIF(ap.tn + ap.fp, 0), 3) AS specificity,
    ROUND((ap.tp * ap.tn - ap.fp * ap.fn)::numeric /
        NULLIF(SQRT((ap.tp + ap.fp)::numeric * (ap.tp + ap.fn) * (ap.tn + ap.fp) * (ap.tn + ap.fn)), 0), 3) AS mcc,
    ROUND((2.0 * ap.tp) / NULLIF(2.0 * ap.tp + ap.fp + ap.fn, 0), 3) AS f1
FROM avg_pred ap

UNION ALL

SELECT
    'CONSENSUS' AS method,
    cm.tp, cm.fp, cm.tn, cm.fn,
    ROUND(cm.tp::numeric / NULLIF(cm.tp + cm.fn, 0), 3) AS recall,
    ROUND(cm.tp::numeric / NULLIF(cm.tp + cm.fp, 0), 3) AS precision,
    ROUND(cm.tn::numeric / NULLIF(cm.tn + cm.fp, 0), 3) AS specificity,
    ROUND((cm.tp * cm.tn - cm.fp * cm.fn)::numeric /
        NULLIF(SQRT((cm.tp + cm.fp)::numeric * (cm.tp + cm.fn) * (cm.tn + cm.fp) * (cm.tn + cm.fn)), 0), 3) AS mcc,
    ROUND((2.0 * cm.tp) / NULLIF(2.0 * cm.tp + cm.fp + cm.fn, 0), 3) AS f1
FROM con_metrics cm;
