-- ====================================================================================
-- VERIFY: How was the reliable_compounds table built?
-- ====================================================================================
-- Goal: Understand the definition of "reliable" by examining the table structure
-- and cross-referencing with the compounds table to determine what criteria
-- were used (prediction_std? XAI alignment? prediction correctness?)
-- ====================================================================================


-- ============================================================
-- SECTION 1: reliable_compounds table structure
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'reliable_compounds' AND table_schema = 'public'
ORDER BY ordinal_position;


-- ============================================================
-- SECTION 2: Sample rows — what does the data look like?
-- ============================================================
SELECT * FROM reliable_compounds LIMIT 10;


-- ============================================================
-- SECTION 3: Counts per pathogen x reliability_level x has_mismatch
-- ============================================================
SELECT
    pathogen_id,
    reliability_level,
    has_mismatch,
    COUNT(*) AS n_compounds,
    COUNT(CASE WHEN target = 1 THEN 1 END) AS n_active,
    COUNT(CASE WHEN target = 0 THEN 1 END) AS n_inactive
FROM reliable_compounds
GROUP BY pathogen_id, reliability_level, has_mismatch
ORDER BY pathogen_id, reliability_level, has_mismatch;


-- ============================================================
-- SECTION 4: Total reliable vs total compounds per pathogen
-- How many compounds are in reliable_compounds vs compounds?
-- ============================================================
SELECT
    c.pathogen_id,
    COUNT(DISTINCT c.compound_id) AS total_compounds,
    COUNT(DISTINCT rc.compound_id) AS in_reliable_table,
    ROUND(COUNT(DISTINCT rc.compound_id)::numeric / COUNT(DISTINCT c.compound_id) * 100, 1) AS pct_in_reliable
FROM compounds c
LEFT JOIN reliable_compounds rc
    ON c.compound_id = rc.compound_id AND c.pathogen_id = rc.pathogen_id
GROUP BY c.pathogen_id
ORDER BY c.pathogen_id;


-- ============================================================
-- SECTION 5: What distinguishes reliable from non-reliable?
-- Compare prediction_std between compounds IN vs NOT IN reliable_compounds
-- ============================================================
SELECT
    c.pathogen_id,
    CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END AS status,
    COUNT(*) AS n,
    AVG(c.prediction_std) AS avg_pred_std,
    MIN(c.prediction_std) AS min_pred_std,
    MAX(c.prediction_std) AS max_pred_std,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY c.prediction_std) AS median_pred_std
FROM compounds c
LEFT JOIN reliable_compounds rc
    ON c.compound_id = rc.compound_id AND c.pathogen_id = rc.pathogen_id
GROUP BY c.pathogen_id, CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END
ORDER BY c.pathogen_id, status;


-- ============================================================
-- SECTION 6: What distinguishes reliable from non-reliable?
-- Compare prediction_correctness
-- ============================================================
SELECT
    c.pathogen_id,
    CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END AS status,
    c.prediction_correctness,
    COUNT(*) AS n
FROM compounds c
LEFT JOIN reliable_compounds rc
    ON c.compound_id = rc.compound_id AND c.pathogen_id = rc.pathogen_id
GROUP BY c.pathogen_id,
         CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END,
         c.prediction_correctness
ORDER BY c.pathogen_id, status, c.prediction_correctness;


-- ============================================================
-- SECTION 7: Are ALL reliable compounds correct predictions?
-- If yes, this confirms reliable = correct prediction + something else
-- ============================================================
SELECT
    rc.pathogen_id,
    rc.reliability_level,
    rc.has_mismatch,
    c.prediction_correctness,
    COUNT(*) AS n
FROM reliable_compounds rc
JOIN compounds c ON rc.compound_id = c.compound_id AND rc.pathogen_id = c.pathogen_id
GROUP BY rc.pathogen_id, rc.reliability_level, rc.has_mismatch, c.prediction_correctness
ORDER BY rc.pathogen_id, rc.reliability_level, rc.has_mismatch, c.prediction_correctness;


-- ============================================================
-- SECTION 8: Check if prediction_std threshold separates reliable
-- Is there a clean std cutoff? (e.g., all reliable have std < X)
-- ============================================================
SELECT
    c.pathogen_id,
    CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END AS status,
    CASE
        WHEN c.prediction_std < 0.05 THEN 'std<0.05'
        WHEN c.prediction_std < 0.10 THEN 'std<0.10'
        WHEN c.prediction_std < 0.15 THEN 'std<0.15'
        WHEN c.prediction_std < 0.20 THEN 'std<0.20'
        ELSE 'std>=0.20'
    END AS std_bucket,
    COUNT(*) AS n
FROM compounds c
LEFT JOIN reliable_compounds rc
    ON c.compound_id = rc.compound_id AND c.pathogen_id = rc.pathogen_id
GROUP BY c.pathogen_id,
         CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END,
         CASE
            WHEN c.prediction_std < 0.05 THEN 'std<0.05'
            WHEN c.prediction_std < 0.10 THEN 'std<0.10'
            WHEN c.prediction_std < 0.15 THEN 'std<0.15'
            WHEN c.prediction_std < 0.20 THEN 'std<0.20'
            ELSE 'std>=0.20'
         END
ORDER BY c.pathogen_id, status, std_bucket;


-- ============================================================
-- SECTION 9: Check XAI alignment in reliable compounds
-- Do all reliable compounds have consistent fragment attributions?
-- ============================================================
WITH frag_stats AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        COUNT(*) AS n_fragments,
        COUNT(CASE WHEN cf.attribution_score >= 0.1 THEN 1 END) AS n_pos,
        COUNT(CASE WHEN cf.attribution_score <= -0.1 THEN 1 END) AS n_neg,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id, cf.pathogen_id
)
SELECT
    rc.pathogen_id,
    rc.reliability_level,
    rc.has_mismatch,
    -- XAI alignment: >=70% fragments consistent OR mean > 0.1
    CASE
        WHEN c.prediction = 1 AND (
            fs.n_pos::numeric / NULLIF(fs.n_fragments, 0) >= 0.70
            OR fs.mean_attr > 0.1
        ) THEN 'XAI_ALIGNED'
        WHEN c.prediction = 0 AND (
            fs.n_neg::numeric / NULLIF(fs.n_fragments, 0) >= 0.70
            OR fs.mean_attr < -0.1
        ) THEN 'XAI_ALIGNED'
        WHEN fs.compound_id IS NULL THEN 'NO_FRAGMENTS'
        ELSE 'XAI_NOT_ALIGNED'
    END AS xai_status,
    COUNT(*) AS n
FROM reliable_compounds rc
JOIN compounds c ON rc.compound_id = c.compound_id AND rc.pathogen_id = c.pathogen_id
LEFT JOIN frag_stats fs ON rc.compound_id = fs.compound_id AND rc.pathogen_id = fs.pathogen_id
GROUP BY rc.pathogen_id, rc.reliability_level, rc.has_mismatch,
         CASE
            WHEN c.prediction = 1 AND (
                fs.n_pos::numeric / NULLIF(fs.n_fragments, 0) >= 0.70
                OR fs.mean_attr > 0.1
            ) THEN 'XAI_ALIGNED'
            WHEN c.prediction = 0 AND (
                fs.n_neg::numeric / NULLIF(fs.n_fragments, 0) >= 0.70
                OR fs.mean_attr < -0.1
            ) THEN 'XAI_ALIGNED'
            WHEN fs.compound_id IS NULL THEN 'NO_FRAGMENTS'
            ELSE 'XAI_NOT_ALIGNED'
         END
ORDER BY rc.pathogen_id, rc.reliability_level, rc.has_mismatch, xai_status;


-- ============================================================
-- SECTION 10: FOR SA ONLY — cross-check with individual_predictions
-- Does reliable = unanimous agreement?
-- ============================================================
WITH sa_votes AS (
    SELECT
        compound_id,
        COUNT(*) AS n_models,
        SUM(CASE WHEN prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active
    FROM individual_predictions
    WHERE pathogen_id = 's_aureus'
    GROUP BY compound_id
)
SELECT
    CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END AS reliable_status,
    rc.reliability_level,
    sv.n_active AS models_predicting_active,
    sv.n_models,
    CASE WHEN sv.n_active = sv.n_models OR sv.n_active = 0 THEN 'UNANIMOUS' ELSE 'SPLIT' END AS agreement,
    COUNT(*) AS n
FROM sa_votes sv
LEFT JOIN reliable_compounds rc
    ON sv.compound_id = rc.compound_id AND rc.pathogen_id = 's_aureus'
GROUP BY
    CASE WHEN rc.compound_id IS NOT NULL THEN 'IN_RELIABLE' ELSE 'NOT_IN_RELIABLE' END,
    rc.reliability_level,
    sv.n_active, sv.n_models,
    CASE WHEN sv.n_active = sv.n_models OR sv.n_active = 0 THEN 'UNANIMOUS' ELSE 'SPLIT' END
ORDER BY reliable_status, reliability_level, models_predicting_active;
