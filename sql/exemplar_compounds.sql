-- ====================================================================================
-- PERFECT EXEMPLARS v26: Find compounds where inactive models look DIFFERENT
-- ====================================================================================
-- Johannes wants:
--   Active model:   mostly cyan, maybe some orange (nuance)
--   Inactive model 1: mix of cyan + orange
--   Inactive model 2: DIFFERENT mix of cyan + orange (not identical to model 1)
--
-- Metrics per compound × model:
--   n_pos  = fragments with attribution >= 0.1
--   n_neg  = fragments with attribution <= -0.1
--   n_neut = fragments with |attribution| < 0.1
--
-- "Differentiation score" between two inactive models:
--   |n_pos_model1 - n_pos_model2| + |n_neg_model1 - n_neg_model2|
--   Higher = models disagree more about which fragments matter
--
-- "Nuance score" for inactive models:
--   MIN(n_pos across inactive models) > 0   (at least some cyan in both)
--   OR at least one inactive model has some positive fragments
-- ====================================================================================


-- ============================================================
-- QUERY 1: SA-ONLY compounds (active SA, inactive EC + CA)
-- Find where EC and CA models disagree about fragment scores
-- ============================================================
WITH tri_tested AS (
    SELECT
        sa.compound_id,
        c.smiles AS compound_smiles,
        sa.target AS sa_active, ec.target AS ec_active, ca.target AS ca_active,
        ROUND(sa.ensemble_prediction::numeric, 3) AS sa_pred,
        ROUND(ec.ensemble_prediction::numeric, 3) AS ec_pred,
        ROUND(ca.ensemble_prediction::numeric, 3) AS ca_pred
    FROM reliable_compounds sa
    JOIN reliable_compounds ec ON sa.compound_id = ec.compound_id AND ec.pathogen_id = 'e_coli'
    JOIN reliable_compounds ca ON sa.compound_id = ca.compound_id AND ca.pathogen_id = 'c_albicans'
    JOIN compounds c ON sa.compound_id = c.compound_id AND c.pathogen_id = 's_aureus'
    WHERE sa.pathogen_id = 's_aureus'
      AND sa.reliability_level = 'RELIABLE' AND sa.has_mismatch = 0
      AND ec.reliability_level = 'RELIABLE' AND ec.has_mismatch = 0
      AND ca.reliability_level = 'RELIABLE' AND ca.has_mismatch = 0
      -- SA-only: active against SA, inactive against EC and CA
      AND sa.target = 1 AND ec.target = 0 AND ca.target = 0
      -- Strong SA prediction, weak EC/CA
      AND sa.ensemble_prediction > 0.7
      AND ec.ensemble_prediction < 0.4
      AND ca.ensemble_prediction < 0.4
),

-- Per compound × model: count pos/neg/neutral fragments
frag_profile AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        COUNT(*) AS n_total,
        COUNT(*) FILTER (WHERE cf.attribution_score >= 0.1)  AS n_pos,
        COUNT(*) FILTER (WHERE cf.attribution_score <= -0.1) AS n_neg,
        COUNT(*) FILTER (WHERE cf.attribution_score > -0.1 AND cf.attribution_score < 0.1) AS n_neut,
        ROUND(MAX(cf.attribution_score)::numeric, 3) AS max_attr,
        ROUND(MIN(cf.attribution_score)::numeric, 3) AS min_attr,
        ROUND(AVG(cf.attribution_score)::numeric, 3) AS avg_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.compound_id IN (SELECT compound_id FROM tri_tested)
      AND f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
    GROUP BY cf.compound_id, cf.pathogen_id
),

-- Pivot: one row per compound with all 3 model profiles
pivoted AS (
    SELECT
        t.compound_id,
        t.compound_smiles,
        t.sa_pred, t.ec_pred, t.ca_pred,

        -- SA model (active)
        sa_fp.n_total AS sa_total, sa_fp.n_pos AS sa_pos, sa_fp.n_neg AS sa_neg, sa_fp.n_neut AS sa_neut,
        sa_fp.max_attr AS sa_max, sa_fp.min_attr AS sa_min,

        -- EC model (inactive)
        ec_fp.n_total AS ec_total, ec_fp.n_pos AS ec_pos, ec_fp.n_neg AS ec_neg, ec_fp.n_neut AS ec_neut,
        ec_fp.max_attr AS ec_max, ec_fp.min_attr AS ec_min,

        -- CA model (inactive)
        ca_fp.n_total AS ca_total, ca_fp.n_pos AS ca_pos, ca_fp.n_neg AS ca_neg, ca_fp.n_neut AS ca_neut,
        ca_fp.max_attr AS ca_max, ca_fp.min_attr AS ca_min

    FROM tri_tested t
    LEFT JOIN frag_profile sa_fp ON t.compound_id = sa_fp.compound_id AND sa_fp.pathogen_id = 's_aureus'
    LEFT JOIN frag_profile ec_fp ON t.compound_id = ec_fp.compound_id AND ec_fp.pathogen_id = 'e_coli'
    LEFT JOIN frag_profile ca_fp ON t.compound_id = ca_fp.compound_id AND ca_fp.pathogen_id = 'c_albicans'
)

SELECT
    compound_id,
    compound_smiles,
    sa_pred, ec_pred, ca_pred,

    -- SA model (should be mostly positive)
    sa_total, sa_pos, sa_neg, sa_neut, sa_max, sa_min,

    -- EC model (want SOME positive = some cyan)
    ec_total, ec_pos, ec_neg, ec_neut, ec_max, ec_min,

    -- CA model (want DIFFERENT pattern from EC)
    ca_total, ca_pos, ca_neg, ca_neut, ca_max, ca_min,

    -- SCORES for ranking:
    -- 1. Differentiation: how different are EC vs CA profiles?
    ABS(ec_pos - ca_pos) + ABS(ec_neg - ca_neg) AS differentiation_score,

    -- 2. Inactive nuance: at least one inactive model has some positive frags
    GREATEST(COALESCE(ec_pos, 0), COALESCE(ca_pos, 0)) AS max_inactive_pos,

    -- 3. Active nuance: SA model has some negative frags (not all cyan)
    COALESCE(sa_neg, 0) AS active_neg_count,

    -- 4. Combined desirability score (higher = better exemplar for Johannes)
    -- Reward: differentiation between inactive models
    -- Reward: some positive frags in inactive models (visible cyan)
    -- Reward: some negative frags in active model (nuance)
    -- Penalise: if both inactive models have 0 positive (both all-orange)
    (ABS(ec_pos - ca_pos) + ABS(ec_neg - ca_neg))  -- differentiation
    + GREATEST(COALESCE(ec_pos, 0), COALESCE(ca_pos, 0)) * 2  -- inactive cyan bonus
    + LEAST(COALESCE(ec_pos, 0), COALESCE(ca_pos, 0)) * 3     -- BOTH inactive have cyan = big bonus
    + COALESCE(sa_neg, 0)                                       -- active nuance
    AS desirability_score

FROM pivoted
WHERE sa_pos IS NOT NULL AND ec_pos IS NOT NULL AND ca_pos IS NOT NULL
  -- Must have enough fragments to be visually interesting
  AND sa_total >= 5
ORDER BY
    -- Primary: both inactive models have at least some positive fragments
    LEAST(COALESCE(ec_pos, 0), COALESCE(ca_pos, 0)) DESC,
    -- Secondary: differentiation between the two inactive models
    ABS(ec_pos - ca_pos) + ABS(ec_neg - ca_neg) DESC,
    -- Tertiary: overall desirability
    (ABS(ec_pos - ca_pos) + ABS(ec_neg - ca_neg))
    + GREATEST(COALESCE(ec_pos, 0), COALESCE(ca_pos, 0)) * 2
    + LEAST(COALESCE(ec_pos, 0), COALESCE(ca_pos, 0)) * 3
    + COALESCE(sa_neg, 0) DESC
LIMIT 20;


-- ============================================================
-- QUERY 2: EC-ONLY compounds (active EC, inactive SA + CA)
-- Find where SA and CA models disagree
-- ============================================================
WITH tri_tested AS (
    SELECT
        sa.compound_id,
        c.smiles AS compound_smiles,
        sa.target AS sa_active, ec.target AS ec_active, ca.target AS ca_active,
        ROUND(sa.ensemble_prediction::numeric, 3) AS sa_pred,
        ROUND(ec.ensemble_prediction::numeric, 3) AS ec_pred,
        ROUND(ca.ensemble_prediction::numeric, 3) AS ca_pred
    FROM reliable_compounds sa
    JOIN reliable_compounds ec ON sa.compound_id = ec.compound_id AND ec.pathogen_id = 'e_coli'
    JOIN reliable_compounds ca ON sa.compound_id = ca.compound_id AND ca.pathogen_id = 'c_albicans'
    JOIN compounds c ON sa.compound_id = c.compound_id AND c.pathogen_id = 's_aureus'
    WHERE sa.pathogen_id = 's_aureus'
      AND sa.reliability_level = 'RELIABLE' AND sa.has_mismatch = 0
      AND ec.reliability_level = 'RELIABLE' AND ec.has_mismatch = 0
      AND ca.reliability_level = 'RELIABLE' AND ca.has_mismatch = 0
      AND sa.target = 0 AND ec.target = 1 AND ca.target = 0
      AND ec.ensemble_prediction > 0.7
      AND sa.ensemble_prediction < 0.4
      AND ca.ensemble_prediction < 0.4
),
frag_profile AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        COUNT(*) AS n_total,
        COUNT(*) FILTER (WHERE cf.attribution_score >= 0.1)  AS n_pos,
        COUNT(*) FILTER (WHERE cf.attribution_score <= -0.1) AS n_neg,
        COUNT(*) FILTER (WHERE cf.attribution_score > -0.1 AND cf.attribution_score < 0.1) AS n_neut,
        ROUND(MAX(cf.attribution_score)::numeric, 3) AS max_attr,
        ROUND(MIN(cf.attribution_score)::numeric, 3) AS min_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.compound_id IN (SELECT compound_id FROM tri_tested)
      AND f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
    GROUP BY cf.compound_id, cf.pathogen_id
),
pivoted AS (
    SELECT
        t.compound_id, t.compound_smiles,
        t.sa_pred, t.ec_pred, t.ca_pred,
        -- EC model (active)
        ec_fp.n_total AS ec_total, ec_fp.n_pos AS ec_pos, ec_fp.n_neg AS ec_neg, ec_fp.n_neut AS ec_neut,
        ec_fp.max_attr AS ec_max, ec_fp.min_attr AS ec_min,
        -- SA model (inactive)
        sa_fp.n_total AS sa_total, sa_fp.n_pos AS sa_pos, sa_fp.n_neg AS sa_neg, sa_fp.n_neut AS sa_neut,
        sa_fp.max_attr AS sa_max, sa_fp.min_attr AS sa_min,
        -- CA model (inactive)
        ca_fp.n_total AS ca_total, ca_fp.n_pos AS ca_pos, ca_fp.n_neg AS ca_neg, ca_fp.n_neut AS ca_neut,
        ca_fp.max_attr AS ca_max, ca_fp.min_attr AS ca_min
    FROM tri_tested t
    LEFT JOIN frag_profile sa_fp ON t.compound_id = sa_fp.compound_id AND sa_fp.pathogen_id = 's_aureus'
    LEFT JOIN frag_profile ec_fp ON t.compound_id = ec_fp.compound_id AND ec_fp.pathogen_id = 'e_coli'
    LEFT JOIN frag_profile ca_fp ON t.compound_id = ca_fp.compound_id AND ca_fp.pathogen_id = 'c_albicans'
)
SELECT
    compound_id, compound_smiles,
    sa_pred, ec_pred, ca_pred,
    ec_total, ec_pos, ec_neg, ec_neut, ec_max, ec_min,
    sa_total, sa_pos, sa_neg, sa_neut, sa_max, sa_min,
    ca_total, ca_pos, ca_neg, ca_neut, ca_max, ca_min,
    -- Differentiation between SA and CA inactive models
    ABS(sa_pos - ca_pos) + ABS(sa_neg - ca_neg) AS differentiation_score,
    GREATEST(COALESCE(sa_pos, 0), COALESCE(ca_pos, 0)) AS max_inactive_pos,
    COALESCE(ec_neg, 0) AS active_neg_count,
    (ABS(sa_pos - ca_pos) + ABS(sa_neg - ca_neg))
    + GREATEST(COALESCE(sa_pos, 0), COALESCE(ca_pos, 0)) * 2
    + LEAST(COALESCE(sa_pos, 0), COALESCE(ca_pos, 0)) * 3
    + COALESCE(ec_neg, 0) AS desirability_score
FROM pivoted
WHERE ec_pos IS NOT NULL AND sa_pos IS NOT NULL AND ca_pos IS NOT NULL
  AND ec_total >= 5
ORDER BY
    LEAST(COALESCE(sa_pos, 0), COALESCE(ca_pos, 0)) DESC,
    ABS(sa_pos - ca_pos) + ABS(sa_neg - ca_neg) DESC,
    (ABS(sa_pos - ca_pos) + ABS(sa_neg - ca_neg))
    + GREATEST(COALESCE(sa_pos, 0), COALESCE(ca_pos, 0)) * 2
    + LEAST(COALESCE(sa_pos, 0), COALESCE(ca_pos, 0)) * 3
    + COALESCE(ec_neg, 0) DESC
LIMIT 20;


-- ============================================================
-- QUERY 3: CA-ONLY compounds (active CA, inactive SA + EC)
-- Find where SA and EC models disagree
-- ============================================================
WITH tri_tested AS (
    SELECT
        sa.compound_id,
        c.smiles AS compound_smiles,
        sa.target AS sa_active, ec.target AS ec_active, ca.target AS ca_active,
        ROUND(sa.ensemble_prediction::numeric, 3) AS sa_pred,
        ROUND(ec.ensemble_prediction::numeric, 3) AS ec_pred,
        ROUND(ca.ensemble_prediction::numeric, 3) AS ca_pred
    FROM reliable_compounds sa
    JOIN reliable_compounds ec ON sa.compound_id = ec.compound_id AND ec.pathogen_id = 'e_coli'
    JOIN reliable_compounds ca ON sa.compound_id = ca.compound_id AND ca.pathogen_id = 'c_albicans'
    JOIN compounds c ON sa.compound_id = c.compound_id AND c.pathogen_id = 's_aureus'
    WHERE sa.pathogen_id = 's_aureus'
      AND sa.reliability_level = 'RELIABLE' AND sa.has_mismatch = 0
      AND ec.reliability_level = 'RELIABLE' AND ec.has_mismatch = 0
      AND ca.reliability_level = 'RELIABLE' AND ca.has_mismatch = 0
      AND sa.target = 0 AND ec.target = 0 AND ca.target = 1
      AND ca.ensemble_prediction > 0.7
      AND sa.ensemble_prediction < 0.4
      AND ec.ensemble_prediction < 0.4
),
frag_profile AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        COUNT(*) AS n_total,
        COUNT(*) FILTER (WHERE cf.attribution_score >= 0.1)  AS n_pos,
        COUNT(*) FILTER (WHERE cf.attribution_score <= -0.1) AS n_neg,
        COUNT(*) FILTER (WHERE cf.attribution_score > -0.1 AND cf.attribution_score < 0.1) AS n_neut,
        ROUND(MAX(cf.attribution_score)::numeric, 3) AS max_attr,
        ROUND(MIN(cf.attribution_score)::numeric, 3) AS min_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.compound_id IN (SELECT compound_id FROM tri_tested)
      AND f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
    GROUP BY cf.compound_id, cf.pathogen_id
),
pivoted AS (
    SELECT
        t.compound_id, t.compound_smiles,
        t.sa_pred, t.ec_pred, t.ca_pred,
        -- CA model (active)
        ca_fp.n_total AS ca_total, ca_fp.n_pos AS ca_pos, ca_fp.n_neg AS ca_neg, ca_fp.n_neut AS ca_neut,
        ca_fp.max_attr AS ca_max, ca_fp.min_attr AS ca_min,
        -- SA model (inactive)
        sa_fp.n_total AS sa_total, sa_fp.n_pos AS sa_pos, sa_fp.n_neg AS sa_neg, sa_fp.n_neut AS sa_neut,
        sa_fp.max_attr AS sa_max, sa_fp.min_attr AS sa_min,
        -- EC model (inactive)
        ec_fp.n_total AS ec_total, ec_fp.n_pos AS ec_pos, ec_fp.n_neg AS ec_neg, ec_fp.n_neut AS ec_neut,
        ec_fp.max_attr AS ec_max, ec_fp.min_attr AS ec_min
    FROM tri_tested t
    LEFT JOIN frag_profile sa_fp ON t.compound_id = sa_fp.compound_id AND sa_fp.pathogen_id = 's_aureus'
    LEFT JOIN frag_profile ec_fp ON t.compound_id = ec_fp.compound_id AND ec_fp.pathogen_id = 'e_coli'
    LEFT JOIN frag_profile ca_fp ON t.compound_id = ca_fp.compound_id AND ca_fp.pathogen_id = 'c_albicans'
)
SELECT
    compound_id, compound_smiles,
    sa_pred, ec_pred, ca_pred,
    ca_total, ca_pos, ca_neg, ca_neut, ca_max, ca_min,
    sa_total, sa_pos, sa_neg, sa_neut, sa_max, sa_min,
    ec_total, ec_pos, ec_neg, ec_neut, ec_max, ec_min,
    ABS(sa_pos - ec_pos) + ABS(sa_neg - ec_neg) AS differentiation_score,
    GREATEST(COALESCE(sa_pos, 0), COALESCE(ec_pos, 0)) AS max_inactive_pos,
    COALESCE(ca_neg, 0) AS active_neg_count,
    (ABS(sa_pos - ec_pos) + ABS(sa_neg - ec_neg))
    + GREATEST(COALESCE(sa_pos, 0), COALESCE(ec_pos, 0)) * 2
    + LEAST(COALESCE(sa_pos, 0), COALESCE(ec_pos, 0)) * 3
    + COALESCE(ca_neg, 0) AS desirability_score
FROM pivoted
WHERE ca_pos IS NOT NULL AND sa_pos IS NOT NULL AND ec_pos IS NOT NULL
  AND ca_total >= 5
ORDER BY
    LEAST(COALESCE(sa_pos, 0), COALESCE(ec_pos, 0)) DESC,
    ABS(sa_pos - ec_pos) + ABS(sa_neg - ec_neg) DESC,
    (ABS(sa_pos - ec_pos) + ABS(sa_neg - ec_neg))
    + GREATEST(COALESCE(sa_pos, 0), COALESCE(ec_pos, 0)) * 2
    + LEAST(COALESCE(sa_pos, 0), COALESCE(ec_pos, 0)) * 3
    + COALESCE(ca_neg, 0) DESC
LIMIT 20;


-- ============================================================
-- QUERY 4: ECBD PAN-ACTIVES — Profile all 10 for mixed attribution
-- ============================================================
-- Note: ECBD fragment data is in CSVs, not in this database.
-- This query finds pan-actives from the ECBD prediction tables if loaded,
-- otherwise use the Python script below.
--
-- The 10 pan-active ECBD compound IDs (from v24 analysis):
-- Run the Python script: scripts/revision_v9/profile_ecbd_pan_actives.py
-- to scan all 10 and find ones with mixed (pos + neg) attribution.
-- ============================================================
