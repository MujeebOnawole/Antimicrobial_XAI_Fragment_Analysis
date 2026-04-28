-- ====================================================================================
-- S. AUREUS ONLY — XAI FILTER ANALYSIS WITH ACTUAL UNANIMOUS AGREEMENT
-- ====================================================================================
-- Uses individual_predictions (available for SA only) for TRUE unanimous agreement
-- NOT prediction_std proxy — actual per-model thresholded predictions
--
-- This is the definitive analysis: does XAI improve prediction quality
-- beyond model consensus, using real per-model data?
--
-- Threshold: SA = 0.416
-- ====================================================================================


-- ====================================================================================
-- QUERY 1: FULL FILTER COMBINATION TABLE
-- ====================================================================================

WITH
-- Per-compound: how many of 5 models predict active?
model_votes AS (
    SELECT
        compound_id,
        COUNT(*) AS n_models,
        SUM(CASE WHEN prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active,
        SUM(CASE WHEN prediction_value <= 0.416 THEN 1 ELSE 0 END) AS n_inactive,
        AVG(prediction_value) AS avg_pred,
        STDDEV(prediction_value) AS std_pred,
        MIN(prediction_value) AS min_pred,
        MAX(prediction_value) AS max_pred
    FROM individual_predictions
    WHERE pathogen_id = 's_aureus'
    GROUP BY compound_id
),

-- XAI alignment from ALL fragments (scaffolds + substituents)
xai_frags AS (
    SELECT
        cf.compound_id,
        COUNT(*) AS n_fragments,
        COUNT(CASE WHEN cf.attribution_score >= 0.1 THEN 1 END) AS n_pos,
        COUNT(CASE WHEN cf.attribution_score <= -0.1 THEN 1 END) AS n_neg,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE cf.pathogen_id = 's_aureus'
      AND f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id
),

-- Combined
combined AS (
    SELECT
        c.compound_id,
        c.target,
        c.prediction,
        c.prediction_correctness,
        c.ensemble_prediction,

        -- A: ensemble predicted active
        c.prediction AS filter_A,

        -- B: unanimous agreement levels
        mv.n_active,
        mv.n_models,
        CASE WHEN mv.n_active = mv.n_models THEN 1 ELSE 0 END AS filter_B_5of5,
        CASE WHEN mv.n_active >= 4 THEN 1 ELSE 0 END AS filter_B_4of5,
        CASE WHEN mv.n_active >= 3 THEN 1 ELSE 0 END AS filter_B_3of5,

        -- C: XAI alignment (for predicted actives)
        CASE WHEN xf.n_fragments > 0 AND (
            (xf.n_pos::numeric / xf.n_fragments >= 0.70) OR
            (xf.mean_attr > 0.1)
        ) THEN 1 ELSE 0 END AS filter_C_xai_pos,

        -- C: XAI alignment matching prediction direction
        CASE
            WHEN c.prediction = 1 AND xf.n_fragments > 0 AND (
                (xf.n_pos::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr > 0.1)
            ) THEN 1
            WHEN c.prediction = 0 AND xf.n_fragments > 0 AND (
                (xf.n_neg::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr < -0.1)
            ) THEN 1
            ELSE 0
        END AS filter_C_xai_aligned

    FROM compounds c
    JOIN model_votes mv ON c.compound_id = mv.compound_id
    LEFT JOIN xai_frags xf ON c.compound_id = xf.compound_id
    WHERE c.pathogen_id = 's_aureus'
),

baseline AS (
    SELECT
        COUNT(*) AS total,
        SUM(target) AS actives,
        SUM(target)::numeric / COUNT(*) AS base_rate
    FROM combined
),

filters AS (

    -- 0. Baseline
    SELECT '00_Baseline' AS fname, COUNT(*) AS n, SUM(target) AS tp, SUM(1-target) AS fp
    FROM combined

    UNION ALL

    -- 1. A: Ensemble predicted active
    SELECT '01_A_Ensemble', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1

    UNION ALL

    -- 2. A + 3/5 models active
    SELECT '02_A+3of5', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_3of5 = 1

    UNION ALL

    -- 3. A + 4/5 models active
    SELECT '03_A+4of5', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_4of5 = 1

    UNION ALL

    -- 4. A + 5/5 unanimous
    SELECT '04_A+5of5_unanimous', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_5of5 = 1

    UNION ALL

    -- 5. A + XAI (no agreement filter)
    SELECT '05_A+XAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_C_xai_pos = 1

    UNION ALL

    -- 6. A + 3/5 + XAI
    SELECT '06_A+3of5+XAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_3of5 = 1 AND filter_C_xai_pos = 1

    UNION ALL

    -- 7. A + 4/5 + XAI
    SELECT '07_A+4of5+XAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_4of5 = 1 AND filter_C_xai_pos = 1

    UNION ALL

    -- 8. A + 5/5 + XAI (full reliable)
    SELECT '08_A+5of5+XAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_5of5 = 1 AND filter_C_xai_pos = 1

    UNION ALL

    -- 9. A + 5/5 but XAI DISAGREES — the smoking gun
    SELECT '09_A+5of5_noXAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_5of5 = 1 AND filter_C_xai_pos = 0

    UNION ALL

    -- 10. A + 4/5 but XAI DISAGREES
    SELECT '10_A+4of5_noXAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_4of5 = 1 AND filter_C_xai_pos = 0

    UNION ALL

    -- 11. A + 3/5 but XAI DISAGREES
    SELECT '11_A+3of5_noXAI', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_3of5 = 1 AND filter_C_xai_pos = 0

    UNION ALL

    -- 12. A + XAI but NOT unanimous (models split, XAI says active)
    SELECT '12_A+XAI_not5of5', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_C_xai_pos = 1 AND filter_B_5of5 = 0

    UNION ALL

    -- 13. A only, no agreement, no XAI (worst)
    SELECT '13_A_only_worst', COUNT(*), SUM(target), SUM(1-target)
    FROM combined WHERE filter_A = 1 AND filter_B_3of5 = 0 AND filter_C_xai_pos = 0
)

SELECT
    f.fname AS filter_combination,
    f.n AS n_compounds,
    f.tp AS true_positives,
    f.fp AS false_positives,
    ROUND((f.tp::numeric / NULLIF(f.n, 0)) * 100, 2) AS precision_pct,
    ROUND((f.tp::numeric / NULLIF(b.actives, 0)) * 100, 2) AS recall_pct,
    ROUND((f.tp::numeric / NULLIF(f.n::numeric, 0)) / NULLIF(b.base_rate, 0), 2) AS enrichment_x,
    b.total AS dataset_total,
    b.actives AS total_actives,
    ROUND((b.base_rate * 100)::numeric, 2) AS baseline_rate_pct
FROM filters f
CROSS JOIN baseline b
ORDER BY f.fname;


-- ====================================================================================
-- QUERY 2: 2x2 ACCURACY TABLE — Unanimous × XAI (actual agreement)
-- ====================================================================================

WITH
model_votes AS (
    SELECT compound_id,
        COUNT(*) AS n_models,
        SUM(CASE WHEN prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active
    FROM individual_predictions
    WHERE pathogen_id = 's_aureus'
    GROUP BY compound_id
),
xai_frags AS (
    SELECT cf.compound_id,
        COUNT(*) AS n_fragments,
        COUNT(CASE WHEN cf.attribution_score >= 0.1 THEN 1 END) AS n_pos,
        COUNT(CASE WHEN cf.attribution_score <= -0.1 THEN 1 END) AS n_neg,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE cf.pathogen_id = 's_aureus'
      AND f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id
),
combined AS (
    SELECT c.compound_id, c.target, c.prediction,
        CASE WHEN c.prediction = c.target THEN 1 ELSE 0 END AS is_correct,

        -- Unanimous in predicted direction (actual)
        CASE WHEN c.prediction = 1 AND mv.n_active = mv.n_models THEN 1
             WHEN c.prediction = 0 AND mv.n_active = 0 THEN 1
             ELSE 0 END AS unanimous_agrees,

        -- XAI agrees with prediction direction
        CASE
            WHEN c.prediction = 1 AND xf.n_fragments > 0 AND (
                (xf.n_pos::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr > 0.1)
            ) THEN 1
            WHEN c.prediction = 0 AND xf.n_fragments > 0 AND (
                (xf.n_neg::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr < -0.1)
            ) THEN 1
            ELSE 0
        END AS xai_agrees

    FROM compounds c
    JOIN model_votes mv ON c.compound_id = mv.compound_id
    LEFT JOIN xai_frags xf ON c.compound_id = xf.compound_id
    WHERE c.pathogen_id = 's_aureus'
)

SELECT
    unanimous_agrees,
    xai_agrees,
    COUNT(*) AS n_compounds,
    SUM(is_correct) AS n_correct,
    ROUND((SUM(is_correct)::numeric / COUNT(*)::numeric) * 100, 2) AS accuracy_pct,
    SUM(CASE WHEN target = 1 AND prediction = 1 THEN 1 ELSE 0 END) AS TP,
    SUM(CASE WHEN target = 0 AND prediction = 1 THEN 1 ELSE 0 END) AS FP,
    SUM(CASE WHEN target = 0 AND prediction = 0 THEN 1 ELSE 0 END) AS TN,
    SUM(CASE WHEN target = 1 AND prediction = 0 THEN 1 ELSE 0 END) AS FN
FROM combined
GROUP BY unanimous_agrees, xai_agrees
ORDER BY unanimous_agrees, xai_agrees;


-- ====================================================================================
-- QUERY 3: MODEL VOTE DISTRIBUTION
-- How many compounds have 5/5, 4/5, 3/5 etc model agreement?
-- ====================================================================================

WITH
model_votes AS (
    SELECT compound_id,
        SUM(CASE WHEN prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active
    FROM individual_predictions
    WHERE pathogen_id = 's_aureus'
    GROUP BY compound_id
)

SELECT
    mv.n_active AS models_predicting_active,
    COUNT(*) AS n_compounds,
    SUM(c.target) AS n_truly_active,
    SUM(1 - c.target) AS n_truly_inactive,
    ROUND((SUM(c.target)::numeric / COUNT(*)) * 100, 2) AS pct_truly_active
FROM compounds c
JOIN model_votes mv ON c.compound_id = mv.compound_id
WHERE c.pathogen_id = 's_aureus'
GROUP BY mv.n_active
ORDER BY mv.n_active;


-- ====================================================================================
-- QUERY 4: AMONG PREDICTED ACTIVES — Granular vote count × XAI
-- ====================================================================================
-- Shows precision at each agreement level, with and without XAI

WITH
model_votes AS (
    SELECT compound_id,
        SUM(CASE WHEN prediction_value > 0.416 THEN 1 ELSE 0 END) AS n_active
    FROM individual_predictions
    WHERE pathogen_id = 's_aureus'
    GROUP BY compound_id
),
xai_frags AS (
    SELECT cf.compound_id,
        COUNT(*) AS n_fragments,
        COUNT(CASE WHEN cf.attribution_score >= 0.1 THEN 1 END) AS n_pos,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE cf.pathogen_id = 's_aureus'
      AND f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.compound_id
)

SELECT
    mv.n_active AS models_active,
    CASE WHEN xf.n_fragments > 0 AND (
        (xf.n_pos::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr > 0.1)
    ) THEN 'XAI_agrees' ELSE 'XAI_disagrees' END AS xai_status,
    COUNT(*) AS n_compounds,
    SUM(c.target) AS true_positives,
    SUM(1 - c.target) AS false_positives,
    ROUND((SUM(c.target)::numeric / COUNT(*)) * 100, 2) AS precision_pct
FROM compounds c
JOIN model_votes mv ON c.compound_id = mv.compound_id
LEFT JOIN xai_frags xf ON c.compound_id = xf.compound_id
WHERE c.pathogen_id = 's_aureus'
  AND c.prediction = 1  -- predicted actives only
GROUP BY mv.n_active,
    CASE WHEN xf.n_fragments > 0 AND (
        (xf.n_pos::numeric / xf.n_fragments >= 0.70) OR (xf.mean_attr > 0.1)
    ) THEN 'XAI_agrees' ELSE 'XAI_disagrees' END
ORDER BY mv.n_active, xai_status;
