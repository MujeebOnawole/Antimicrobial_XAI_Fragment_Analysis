-- ====================================================================================
-- EXEMPLAR COMPOUNDS: One flat output table for CSV export
-- ====================================================================================
-- Each row = one compound with:
--   compound_id, smiles, activity pattern, predictions (SA/EC/CA),
--   activity (SA/EC/CA), top fragment SMILES + attribution per pathogen model,
--   and the specificity-defining fragment (the one that explains selectivity)
--
-- TWO STEPS:
--   Step 1: Run Section 3 to see counts per pattern
--   Step 2: Run Section 4 (single query) to get top 5 candidates per pattern
--           with their fragments — export this one CSV
-- ====================================================================================


-- ============================================================
-- SECTION 3: Count compounds per activity pattern (run first)
-- ============================================================
WITH tri_tested AS (
    SELECT
        sa.compound_id,
        sa.target AS sa_active, ec.target AS ec_active, ca.target AS ca_active
    FROM reliable_compounds sa
    JOIN reliable_compounds ec ON sa.compound_id = ec.compound_id AND ec.pathogen_id = 'e_coli'
    JOIN reliable_compounds ca ON sa.compound_id = ca.compound_id AND ca.pathogen_id = 'c_albicans'
    WHERE sa.pathogen_id = 's_aureus'
      AND sa.reliability_level = 'RELIABLE' AND sa.has_mismatch = 0
      AND ec.reliability_level = 'RELIABLE' AND ec.has_mismatch = 0
      AND ca.reliability_level = 'RELIABLE' AND ca.has_mismatch = 0
)
SELECT
    CASE
        WHEN sa_active = 1 AND ec_active = 0 AND ca_active = 0 THEN 'SA_only'
        WHEN sa_active = 0 AND ec_active = 1 AND ca_active = 0 THEN 'EC_only'
        WHEN sa_active = 0 AND ec_active = 0 AND ca_active = 1 THEN 'CA_only'
        WHEN sa_active = 1 AND ec_active = 1 AND ca_active = 0 THEN 'SA_EC_dual'
        WHEN sa_active = 1 AND ec_active = 0 AND ca_active = 1 THEN 'SA_CA_dual'
        WHEN sa_active = 0 AND ec_active = 1 AND ca_active = 1 THEN 'EC_CA_dual'
        WHEN sa_active = 1 AND ec_active = 1 AND ca_active = 1 THEN 'Triple_active'
        WHEN sa_active = 0 AND ec_active = 0 AND ca_active = 0 THEN 'Triple_inactive'
    END AS activity_pattern,
    COUNT(*) AS n_compounds
FROM tri_tested
GROUP BY 1
ORDER BY n_compounds DESC;


-- ====================================================================================
-- SECTION 4: SINGLE OUTPUT TABLE — Top 5 per pattern + fragments
-- ====================================================================================
-- Export this as CSV. One row per compound per fragment (sorted by compound then attribution).
-- The "specificity_defining" column flags the fragment that best explains the selectivity.
-- ====================================================================================

WITH
-- Base: all tri-tested reliable compounds
tri_tested AS (
    SELECT
        sa.compound_id,
        c.smiles AS compound_smiles,
        sa.target AS sa_active,
        ec.target AS ec_active,
        ca.target AS ca_active,
        ROUND(sa.ensemble_prediction::numeric, 3) AS sa_pred,
        ROUND(ec.ensemble_prediction::numeric, 3) AS ec_pred,
        ROUND(ca.ensemble_prediction::numeric, 3) AS ca_pred,
        CASE
            WHEN sa.target = 1 AND ec.target = 0 AND ca.target = 0 THEN 'SA_only'
            WHEN sa.target = 0 AND ec.target = 1 AND ca.target = 0 THEN 'EC_only'
            WHEN sa.target = 0 AND ec.target = 0 AND ca.target = 1 THEN 'CA_only'
            WHEN sa.target = 1 AND ec.target = 1 AND ca.target = 0 THEN 'SA_EC_dual'
            WHEN sa.target = 1 AND ec.target = 0 AND ca.target = 1 THEN 'SA_CA_dual'
            WHEN sa.target = 0 AND ec.target = 1 AND ca.target = 1 THEN 'EC_CA_dual'
            WHEN sa.target = 1 AND ec.target = 1 AND ca.target = 1 THEN 'Triple_active'
        END AS activity_pattern
    FROM reliable_compounds sa
    JOIN reliable_compounds ec ON sa.compound_id = ec.compound_id AND ec.pathogen_id = 'e_coli'
    JOIN reliable_compounds ca ON sa.compound_id = ca.compound_id AND ca.pathogen_id = 'c_albicans'
    JOIN compounds c ON sa.compound_id = c.compound_id AND c.pathogen_id = 's_aureus'
    WHERE sa.pathogen_id = 's_aureus'
      AND sa.reliability_level = 'RELIABLE' AND sa.has_mismatch = 0
      AND ec.reliability_level = 'RELIABLE' AND ec.has_mismatch = 0
      AND ca.reliability_level = 'RELIABLE' AND ca.has_mismatch = 0
),

-- Rank compounds per pattern by selectivity score
ranked AS (
    SELECT *,
        CASE activity_pattern
            WHEN 'SA_only'       THEN sa_pred - ec_pred - ca_pred
            WHEN 'EC_only'       THEN ec_pred - sa_pred - ca_pred
            WHEN 'CA_only'       THEN ca_pred - sa_pred - ec_pred
            WHEN 'SA_EC_dual'    THEN sa_pred + ec_pred - ca_pred
            WHEN 'SA_CA_dual'    THEN sa_pred + ca_pred - ec_pred
            WHEN 'EC_CA_dual'    THEN ec_pred + ca_pred - sa_pred
            WHEN 'Triple_active' THEN sa_pred + ec_pred + ca_pred
        END AS selectivity_score,
        ROW_NUMBER() OVER (
            PARTITION BY activity_pattern
            ORDER BY
                CASE activity_pattern
                    WHEN 'SA_only'       THEN sa_pred - ec_pred - ca_pred
                    WHEN 'EC_only'       THEN ec_pred - sa_pred - ca_pred
                    WHEN 'CA_only'       THEN ca_pred - sa_pred - ec_pred
                    WHEN 'SA_EC_dual'    THEN sa_pred + ec_pred - ca_pred
                    WHEN 'SA_CA_dual'    THEN sa_pred + ca_pred - ec_pred
                    WHEN 'EC_CA_dual'    THEN ec_pred + ca_pred - sa_pred
                    WHEN 'Triple_active' THEN sa_pred + ec_pred + ca_pred
                END DESC
        ) AS rank_in_pattern
    FROM tri_tested
    WHERE activity_pattern IS NOT NULL  -- exclude triple_inactive
      -- Minimum prediction thresholds for active pathogens
      AND CASE activity_pattern
            WHEN 'SA_only'       THEN sa_pred > 0.7 AND ec_pred < 0.4 AND ca_pred < 0.4
            WHEN 'EC_only'       THEN ec_pred > 0.7 AND sa_pred < 0.4 AND ca_pred < 0.4
            WHEN 'CA_only'       THEN ca_pred > 0.7 AND sa_pred < 0.4 AND ec_pred < 0.4
            WHEN 'SA_EC_dual'    THEN sa_pred > 0.6 AND ec_pred > 0.6 AND ca_pred < 0.4
            WHEN 'SA_CA_dual'    THEN sa_pred > 0.6 AND ca_pred > 0.6 AND ec_pred < 0.4
            WHEN 'EC_CA_dual'    THEN ec_pred > 0.6 AND ca_pred > 0.6 AND sa_pred < 0.4
            WHEN 'Triple_active' THEN sa_pred > 0.6 AND ec_pred > 0.6 AND ca_pred > 0.6
            ELSE FALSE
          END
),

-- Top 5 per pattern
top_compounds AS (
    SELECT * FROM ranked WHERE rank_in_pattern <= 5
),

-- All fragments for these compounds across all 3 pathogen models
all_frags AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        cf.fragment_id,
        f.smiles AS fragment_smiles,
        f.fragment_type,
        ROUND(cf.attribution_score::numeric, 4) AS attribution
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id
                               AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.compound_id IN (SELECT compound_id FROM top_compounds)
      AND f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE'
      AND rc.has_mismatch = 0
),

-- Fragment specificity: which pathogens is this fragment XAI-positive in (population-level)?
frag_pop AS (
    SELECT
        cf.fragment_id,
        STRING_AGG(DISTINCT
            CASE cf.pathogen_id
                WHEN 's_aureus'   THEN 'SA'
                WHEN 'e_coli'     THEN 'EC'
                WHEN 'c_albicans' THEN 'CA'
            END, '+' ORDER BY
            CASE cf.pathogen_id
                WHEN 's_aureus'   THEN 'SA'
                WHEN 'e_coli'     THEN 'EC'
                WHEN 'c_albicans' THEN 'CA'
            END
        ) AS positive_in_pathogens,
        COUNT(DISTINCT cf.pathogen_id) AS n_pathogens_positive
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.fragment_id IN (SELECT DISTINCT fragment_id FROM all_frags)
      AND f.fragment_type IN ('scaffold', 'substituent')
      AND cf.attribution_score >= 0.1
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
    GROUP BY cf.fragment_id
    HAVING COUNT(CASE WHEN rc.target = 1 THEN 1 END) >= 5
)

-- ============================================================
-- FINAL OUTPUT: One row per compound × pathogen × fragment
-- ============================================================
SELECT
    tc.activity_pattern,
    tc.rank_in_pattern,
    tc.compound_id,
    tc.compound_smiles,
    tc.sa_active, tc.ec_active, tc.ca_active,
    tc.sa_pred, tc.ec_pred, tc.ca_pred,
    ROUND(tc.selectivity_score::numeric, 3) AS selectivity_score,

    -- Fragment info (per pathogen model)
    CASE af.pathogen_id
        WHEN 's_aureus'   THEN 'SA'
        WHEN 'e_coli'     THEN 'EC'
        WHEN 'c_albicans' THEN 'CA'
    END AS model,
    af.fragment_id,
    af.fragment_smiles,
    af.fragment_type,
    af.attribution,
    COALESCE(fp.positive_in_pathogens, 'below_threshold') AS fragment_specificity,
    COALESCE(fp.n_pathogens_positive, 0) AS frag_n_pathogens,

    -- Flag: is this the specificity-defining fragment?
    -- For SA_only: fragment is SA-specific (only positive in SA) with highest attribution
    -- For dual: fragment is dual-specific, etc.
    CASE
        WHEN tc.activity_pattern = 'SA_only'       AND fp.positive_in_pathogens = 'SA'       THEN 'YES'
        WHEN tc.activity_pattern = 'EC_only'       AND fp.positive_in_pathogens = 'EC'       THEN 'YES'
        WHEN tc.activity_pattern = 'CA_only'       AND fp.positive_in_pathogens = 'CA'       THEN 'YES'
        WHEN tc.activity_pattern = 'SA_EC_dual'    AND fp.positive_in_pathogens = 'EC+SA'    THEN 'YES'
        WHEN tc.activity_pattern = 'SA_CA_dual'    AND fp.positive_in_pathogens = 'CA+SA'    THEN 'YES'
        WHEN tc.activity_pattern = 'EC_CA_dual'    AND fp.positive_in_pathogens = 'CA+EC'    THEN 'YES'
        WHEN tc.activity_pattern = 'Triple_active' AND fp.positive_in_pathogens = 'CA+EC+SA' THEN 'YES'
        ELSE 'no'
    END AS specificity_defining

FROM top_compounds tc
JOIN all_frags af ON tc.compound_id = af.compound_id
LEFT JOIN frag_pop fp ON af.fragment_id = fp.fragment_id

ORDER BY
    tc.activity_pattern,
    tc.rank_in_pattern,
    tc.compound_id,
    af.pathogen_id,
    af.attribution DESC;
