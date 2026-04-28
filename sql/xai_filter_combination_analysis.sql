-- ====================================================================================
-- XAI FILTER COMBINATION ANALYSIS — FULL DATASET
-- ====================================================================================
-- Uses compounds table (full dataset: SA=54,277, EC=44,920, CA=28,476)
--
-- Filter components:
--   A = Ensemble prediction (compounds.prediction, already thresholded)
--   B = Model agreement:
--       - SA: actual unanimous from individual_predictions
--       - ALL: low prediction_std as proxy (available for all 3 pathogens)
--   C = XAI attribution alignment (from compound_fragments: scaffolds + substituents)
--
-- Thresholds: SA=0.416, EC=0.461, CA=0.523
-- ====================================================================================


-- ====================================================================================
-- QUERY 1: MAIN FILTER COMBINATION ANALYSIS
-- ====================================================================================

WITH
-- ---------------------------------------------------------
-- Unanimous agreement from individual_predictions (SA only)
-- ---------------------------------------------------------
model_agreement AS (
    SELECT
        compound_id,
        pathogen_id,
        COUNT(*) AS n_models,
        SUM(CASE WHEN prediction_value >
            CASE pathogen_id
                WHEN 's_aureus' THEN 0.416
                WHEN 'e_coli' THEN 0.461
                WHEN 'c_albicans' THEN 0.523
            END
        THEN 1 ELSE 0 END) AS n_pos
    FROM individual_predictions
    GROUP BY compound_id, pathogen_id
),

-- ---------------------------------------------------------
-- XAI fragment alignment (ALL fragments: scaffolds + substituents)
-- ---------------------------------------------------------
xai_fragments AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        COUNT(*) AS n_fragments,
        COUNT(CASE WHEN cf.attribution_score >= 0.1 THEN 1 END) AS n_pos_aligned,
        COUNT(CASE WHEN cf.attribution_score <= -0.1 THEN 1 END) AS n_neg_aligned,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id, cf.pathogen_id
),

-- ---------------------------------------------------------
-- Combined: full dataset with all filter flags
-- ---------------------------------------------------------
combined AS (
    SELECT
        c.compound_id,
        c.pathogen_id,
        c.target,
        c.prediction,
        c.prediction_correctness,
        c.prediction_std,

        -- A: ensemble predicted active
        c.prediction AS filter_A,

        -- B_unan: unanimous positive (SA only, from individual_predictions)
        CASE WHEN ma.n_pos = ma.n_models AND ma.n_models > 0 THEN 1 ELSE 0 END AS filter_B_unan_pos,

        -- B_std: low prediction_std = high model agreement (ALL pathogens)
        -- prediction_std < 0.1 means models tightly agree
        CASE WHEN c.prediction_std < 0.1 THEN 1 ELSE 0 END AS filter_B_low_std,

        -- C_pos: XAI supports active (>=70% fragments positive OR mean > 0.1)
        CASE WHEN xf.n_fragments > 0 AND (
            (xf.n_pos_aligned::numeric / xf.n_fragments >= 0.70) OR
            (xf.mean_attr > 0.1)
        ) THEN 1 ELSE 0 END AS filter_C_xai_pos,

        -- C_neg: XAI supports inactive (>=70% fragments negative OR mean < -0.1)
        CASE WHEN xf.n_fragments > 0 AND (
            (xf.n_neg_aligned::numeric / xf.n_fragments >= 0.70) OR
            (xf.mean_attr < -0.1)
        ) THEN 1 ELSE 0 END AS filter_C_xai_neg,

        -- C_aligned: XAI agrees with whatever the prediction is
        CASE
            WHEN c.prediction = 1 AND xf.n_fragments > 0 AND (
                (xf.n_pos_aligned::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr > 0.1)
            ) THEN 1
            WHEN c.prediction = 0 AND xf.n_fragments > 0 AND (
                (xf.n_neg_aligned::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr < -0.1)
            ) THEN 1
            ELSE 0
        END AS filter_C_xai_aligned

    FROM compounds c
    LEFT JOIN model_agreement ma
        ON c.compound_id = ma.compound_id AND c.pathogen_id = ma.pathogen_id
    LEFT JOIN xai_fragments xf
        ON c.compound_id = xf.compound_id AND c.pathogen_id = xf.pathogen_id
),

baselines AS (
    SELECT
        pathogen_id,
        COUNT(*) AS total,
        SUM(target) AS total_actives,
        SUM(target)::numeric / COUNT(*) AS base_rate
    FROM combined
    GROUP BY pathogen_id
),

filters AS (

    -- 0. Baseline: all compounds
    SELECT pathogen_id, '00_Baseline_all' AS fname,
        COUNT(*) AS n, SUM(target) AS tp, SUM(1-target) AS fp
    FROM combined GROUP BY pathogen_id

    UNION ALL

    -- 1. A: Ensemble predicted active
    SELECT pathogen_id, '01_A_Ensemble_active',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 GROUP BY pathogen_id

    UNION ALL

    -- 2. B_unan: Unanimous positive (SA only)
    SELECT pathogen_id, '02_B_Unanimous_pos',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_B_unan_pos = 1 GROUP BY pathogen_id

    UNION ALL

    -- 3. B_std: Low prediction_std (all pathogens)
    SELECT pathogen_id, '03_B_LowStd_agreement',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_B_low_std = 1 GROUP BY pathogen_id

    UNION ALL

    -- 4. C: XAI positive alignment only
    SELECT pathogen_id, '04_C_XAI_pos_only',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_C_xai_pos = 1 GROUP BY pathogen_id

    UNION ALL

    -- 5. A+B_unan: Ensemble + Unanimous (SA only)
    SELECT pathogen_id, '05_AB_Ensemble_Unanimous',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_unan_pos = 1 GROUP BY pathogen_id

    UNION ALL

    -- 6. A+B_std: Ensemble + Low Std (all pathogens)
    SELECT pathogen_id, '06_AB_Ensemble_LowStd',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_low_std = 1 GROUP BY pathogen_id

    UNION ALL

    -- 7. A+C: Ensemble + XAI  *** KEY COMPARISON ***
    SELECT pathogen_id, '07_AC_Ensemble_XAI',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_C_xai_pos = 1 GROUP BY pathogen_id

    UNION ALL

    -- 8. A+B_std+C: Ensemble + LowStd + XAI (all pathogens)
    SELECT pathogen_id, '08_ABC_Ensemble_LowStd_XAI',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_low_std = 1 AND filter_C_xai_pos = 1
    GROUP BY pathogen_id

    UNION ALL

    -- 9. A+B_unan+C: Ensemble + Unanimous + XAI (SA only)
    SELECT pathogen_id, '09_ABC_Ensemble_Unan_XAI',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_unan_pos = 1 AND filter_C_xai_pos = 1
    GROUP BY pathogen_id

    UNION ALL

    -- 10. B_std but NOT C: Low std, XAI disagrees
    --     Lower precision here vs #8 = XAI catches errors
    SELECT pathogen_id, '10_AB_LowStd_NO_XAI',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_low_std = 1 AND filter_C_xai_pos = 0
    GROUP BY pathogen_id

    UNION ALL

    -- 11. B_unan but NOT C: Unanimous, XAI disagrees (SA only)
    SELECT pathogen_id, '11_AB_Unan_NO_XAI',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_unan_pos = 1 AND filter_C_xai_pos = 0
    GROUP BY pathogen_id

    UNION ALL

    -- 12. A+C but NOT B_std: XAI agrees, models disagree (high std)
    SELECT pathogen_id, '12_AC_XAI_HighStd',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_C_xai_pos = 1 AND filter_B_low_std = 0
    GROUP BY pathogen_id

    UNION ALL

    -- 13. A but NOT B_std and NOT C: worst quality
    SELECT pathogen_id, '13_A_HighStd_noXAI_worst',
        COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_low_std = 0 AND filter_C_xai_pos = 0
    GROUP BY pathogen_id
)

SELECT
    CASE f.pathogen_id
        WHEN 's_aureus' THEN 'SA'
        WHEN 'e_coli' THEN 'EC'
        WHEN 'c_albicans' THEN 'CA'
    END AS pathogen,
    f.fname AS filter_combination,
    f.n AS n_compounds,
    f.tp AS true_positives,
    f.fp AS false_positives,
    ROUND((f.tp::numeric / NULLIF(f.n, 0)) * 100, 2) AS precision_pct,
    ROUND((f.tp::numeric / NULLIF(b.total_actives::numeric, 0)) * 100, 2) AS recall_pct,
    ROUND((f.tp::numeric / NULLIF(f.n::numeric, 0)) / NULLIF(b.base_rate, 0), 2) AS enrichment_x,
    b.total AS dataset_total,
    b.total_actives,
    ROUND((b.base_rate * 100)::numeric, 2) AS baseline_rate_pct
FROM filters f
JOIN baselines b ON f.pathogen_id = b.pathogen_id
ORDER BY f.pathogen_id, f.fname;


-- ====================================================================================
-- QUERY 2: 2x2 ACCURACY TABLE — XAI aligned vs not × Model agreement vs not
-- ====================================================================================
-- Uses prediction_std < 0.1 as agreement proxy (available for all 3 pathogens)
-- ====================================================================================

WITH
xai_fragments AS (
    SELECT cf.compound_id, cf.pathogen_id,
        COUNT(*) AS n_fragments,
        COUNT(CASE WHEN cf.attribution_score >= 0.1 THEN 1 END) AS n_pos_aligned,
        COUNT(CASE WHEN cf.attribution_score <= -0.1 THEN 1 END) AS n_neg_aligned,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id, cf.pathogen_id
),
combined AS (
    SELECT c.compound_id, c.pathogen_id, c.target, c.prediction,
        CASE WHEN c.prediction = c.target THEN 1 ELSE 0 END AS is_correct,

        -- Model agreement via prediction_std
        CASE WHEN c.prediction_std < 0.1 THEN 1 ELSE 0 END AS models_agree,

        -- XAI agrees with prediction direction
        CASE
            WHEN c.prediction = 1 AND xf.n_fragments > 0 AND (
                (xf.n_pos_aligned::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr > 0.1)
            ) THEN 1
            WHEN c.prediction = 0 AND xf.n_fragments > 0 AND (
                (xf.n_neg_aligned::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr < -0.1)
            ) THEN 1
            ELSE 0
        END AS xai_agrees

    FROM compounds c
    LEFT JOIN xai_fragments xf ON c.compound_id = xf.compound_id AND c.pathogen_id = xf.pathogen_id
)

SELECT
    CASE pathogen_id WHEN 's_aureus' THEN 'SA' WHEN 'e_coli' THEN 'EC' WHEN 'c_albicans' THEN 'CA' END AS pathogen,
    models_agree AS low_pred_std,
    xai_agrees,
    COUNT(*) AS n_compounds,
    SUM(is_correct) AS n_correct,
    ROUND((SUM(is_correct)::numeric / COUNT(*)::numeric) * 100, 2) AS accuracy_pct,
    SUM(CASE WHEN target = 1 AND prediction = 1 THEN 1 ELSE 0 END) AS TP,
    SUM(CASE WHEN target = 0 AND prediction = 1 THEN 1 ELSE 0 END) AS FP,
    SUM(CASE WHEN target = 0 AND prediction = 0 THEN 1 ELSE 0 END) AS TN,
    SUM(CASE WHEN target = 1 AND prediction = 0 THEN 1 ELSE 0 END) AS FN
FROM combined
GROUP BY pathogen_id, models_agree, xai_agrees
ORDER BY pathogen_id, models_agree, xai_agrees;


-- ====================================================================================
-- QUERY 3: prediction_std DISTRIBUTION CHECK
-- ====================================================================================
-- Understand what prediction_std looks like so we know if 0.1 is reasonable
-- ====================================================================================

SELECT
    CASE pathogen_id WHEN 's_aureus' THEN 'SA' WHEN 'e_coli' THEN 'EC' WHEN 'c_albicans' THEN 'CA' END AS pathogen,
    COUNT(*) AS total,
    ROUND(AVG(prediction_std)::numeric, 4) AS mean_std,
    ROUND(MIN(prediction_std)::numeric, 4) AS min_std,
    ROUND((PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY prediction_std))::numeric, 4) AS q25,
    ROUND((PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY prediction_std))::numeric, 4) AS median,
    ROUND((PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY prediction_std))::numeric, 4) AS q75,
    ROUND(MAX(prediction_std)::numeric, 4) AS max_std,
    SUM(CASE WHEN prediction_std < 0.05 THEN 1 ELSE 0 END) AS n_below_005,
    SUM(CASE WHEN prediction_std < 0.10 THEN 1 ELSE 0 END) AS n_below_010,
    SUM(CASE WHEN prediction_std < 0.15 THEN 1 ELSE 0 END) AS n_below_015,
    SUM(CASE WHEN prediction_std < 0.20 THEN 1 ELSE 0 END) AS n_below_020
FROM compounds
GROUP BY pathogen_id
ORDER BY pathogen_id;


-- ====================================================================================
-- QUERY 4: DATA COVERAGE CHECK (updated for fragments)
-- ====================================================================================

SELECT
    CASE c.pathogen_id WHEN 's_aureus' THEN 'SA' WHEN 'e_coli' THEN 'EC' WHEN 'c_albicans' THEN 'CA' END AS pathogen,
    COUNT(*) AS total_compounds,
    SUM(CASE WHEN ma.n_models IS NOT NULL THEN 1 ELSE 0 END) AS has_indiv_predictions,
    SUM(CASE WHEN xf.n_fragments IS NOT NULL THEN 1 ELSE 0 END) AS has_fragment_data,
    SUM(CASE WHEN c.prediction_std IS NOT NULL THEN 1 ELSE 0 END) AS has_prediction_std
FROM compounds c
LEFT JOIN (
    SELECT compound_id, pathogen_id, COUNT(*) AS n_models
    FROM individual_predictions GROUP BY compound_id, pathogen_id
) ma ON c.compound_id = ma.compound_id AND c.pathogen_id = ma.pathogen_id
LEFT JOIN (
    SELECT cf.compound_id, cf.pathogen_id, COUNT(*) AS n_fragments
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id, cf.pathogen_id
) xf ON c.compound_id = xf.compound_id AND c.pathogen_id = xf.pathogen_id
GROUP BY c.pathogen_id
ORDER BY c.pathogen_id;
