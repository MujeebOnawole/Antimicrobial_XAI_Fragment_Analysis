-- ====================================================================================
-- Figure 6: Substituent Fragment Analysis for CHEMBL1290465 vs CHEMBL120427
-- ====================================================================================
-- Purpose: For each substituent fragment in these two compounds, determine:
--   1. Which pathogens it appears in (across ALL compounds in the dataset)
--   2. Its attribution score in each pathogen model
--   3. Whether it is SA-specific, SA+EC dual, or pan-pathogen
--
-- NO support threshold (>= 5 TP) applied — we want to see ALL fragments.
-- Reliability filter still applied (has_mismatch = 0, RELIABLE).
-- ====================================================================================

-- Step 1: Extract all substituent fragments from the two compounds
WITH target_compound_fragments AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        cf.fragment_id,
        f.smiles AS fragment_smiles,
        f.fragment_type,
        cf.attribution_score,
        rc.target,
        rc.ensemble_prediction
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.compound_id IN ('CHEMBL1290465', 'CHEMBL120427')
      AND f.fragment_type = 'substituent'
),

-- Step 2: For EACH fragment found above, check which pathogens it appears in
-- across the ENTIRE dataset (not just these two compounds), with positive attribution
-- NO support threshold — just attribution >= 0.1 in reliable compounds
fragment_pathogen_presence AS (
    SELECT
        cf.fragment_id,
        f.smiles AS fragment_smiles,
        cf.pathogen_id,
        COUNT(*) AS n_compounds,
        COUNT(CASE WHEN rc.target = 1 THEN 1 END) AS n_tp,
        COUNT(CASE WHEN rc.target = 0 THEN 1 END) AS n_tn,
        ROUND(AVG(cf.attribution_score)::numeric, 4) AS mean_attribution,
        ROUND(MIN(cf.attribution_score)::numeric, 4) AS min_attribution,
        ROUND(MAX(cf.attribution_score)::numeric, 4) AS max_attribution
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.fragment_id IN (SELECT DISTINCT fragment_id FROM target_compound_fragments)
      AND f.fragment_type = 'substituent'
      AND cf.attribution_score >= 0.1
      AND rc.has_mismatch = 0
      AND rc.reliability_level = 'RELIABLE'
    GROUP BY cf.fragment_id, f.smiles, cf.pathogen_id
),

-- Step 3: Aggregate pathogen presence per fragment
fragment_specificity AS (
    SELECT
        fragment_id,
        fragment_smiles,
        COUNT(DISTINCT pathogen_id) AS n_pathogens,
        STRING_AGG(DISTINCT
            CASE
                WHEN pathogen_id = 's_aureus' THEN 'SA'
                WHEN pathogen_id = 'e_coli' THEN 'EC'
                WHEN pathogen_id = 'c_albicans' THEN 'CA'
            END,
            '+' ORDER BY
            CASE
                WHEN pathogen_id = 's_aureus' THEN 'SA'
                WHEN pathogen_id = 'e_coli' THEN 'EC'
                WHEN pathogen_id = 'c_albicans' THEN 'CA'
            END
        ) AS pathogens_present,
        CASE
            WHEN COUNT(DISTINCT pathogen_id) = 1 AND MAX(pathogen_id) = 's_aureus'
                THEN 'SA-SPECIFIC'
            WHEN COUNT(DISTINCT pathogen_id) = 1 AND MAX(pathogen_id) = 'e_coli'
                THEN 'EC-SPECIFIC'
            WHEN COUNT(DISTINCT pathogen_id) = 1 AND MAX(pathogen_id) = 'c_albicans'
                THEN 'CA-SPECIFIC'
            WHEN COUNT(DISTINCT pathogen_id) = 2
                AND BOOL_OR(pathogen_id = 's_aureus')
                AND BOOL_OR(pathogen_id = 'e_coli')
                THEN 'SA+EC DUAL'
            WHEN COUNT(DISTINCT pathogen_id) = 2
                AND BOOL_OR(pathogen_id = 's_aureus')
                AND BOOL_OR(pathogen_id = 'c_albicans')
                THEN 'SA+CA DUAL'
            WHEN COUNT(DISTINCT pathogen_id) = 2
                AND BOOL_OR(pathogen_id = 'e_coli')
                AND BOOL_OR(pathogen_id = 'c_albicans')
                THEN 'EC+CA DUAL'
            WHEN COUNT(DISTINCT pathogen_id) = 3
                THEN 'PAN-PATHOGEN'
            ELSE 'UNKNOWN'
        END AS specificity_category
    FROM fragment_pathogen_presence
    GROUP BY fragment_id, fragment_smiles
),

-- Step 4: Also check fragments with NO positive attribution anywhere (below 0.1 threshold)
fragment_any_presence AS (
    SELECT
        cf.fragment_id,
        cf.pathogen_id,
        COUNT(*) AS n_all_compounds
    FROM compound_fragments cf
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.fragment_id IN (SELECT DISTINCT fragment_id FROM target_compound_fragments)
      AND rc.has_mismatch = 0
      AND rc.reliability_level = 'RELIABLE'
    GROUP BY cf.fragment_id, cf.pathogen_id
)

-- Final output: Per-compound, per-fragment results
SELECT
    tcf.compound_id,
    CASE
        WHEN tcf.compound_id = 'CHEMBL1290465' THEN 'SA-active only (ORANGE substituents)'
        WHEN tcf.compound_id = 'CHEMBL120427' THEN 'Dual SA+EC active (CYAN substituents)'
    END AS compound_label,
    tcf.pathogen_id AS model_pathogen,
    tcf.fragment_id,
    tcf.fragment_smiles,
    ROUND(tcf.attribution_score::numeric, 4) AS attribution_in_compound,
    tcf.target AS compound_activity,
    ROUND(tcf.ensemble_prediction::numeric, 4) AS compound_prediction,

    -- Specificity from population-level analysis (NO support threshold)
    COALESCE(fs.specificity_category, 'NOT POSITIVE IN ANY PATHOGEN') AS specificity_no_threshold,
    COALESCE(fs.pathogens_present, 'none') AS pathogens_with_positive_attr,
    COALESCE(fs.n_pathogens, 0) AS n_pathogens_positive,

    -- Per-pathogen support counts (how many compounds have this fragment with attr >= 0.1)
    (SELECT n_tp FROM fragment_pathogen_presence fpp
     WHERE fpp.fragment_id = tcf.fragment_id AND fpp.pathogen_id = 's_aureus') AS sa_tp_support,
    (SELECT n_tp FROM fragment_pathogen_presence fpp
     WHERE fpp.fragment_id = tcf.fragment_id AND fpp.pathogen_id = 'e_coli') AS ec_tp_support,
    (SELECT n_tp FROM fragment_pathogen_presence fpp
     WHERE fpp.fragment_id = tcf.fragment_id AND fpp.pathogen_id = 'c_albicans') AS ca_tp_support,

    -- Total presence (regardless of attribution threshold)
    (SELECT n_all_compounds FROM fragment_any_presence fap
     WHERE fap.fragment_id = tcf.fragment_id AND fap.pathogen_id = 's_aureus') AS sa_total_presence,
    (SELECT n_all_compounds FROM fragment_any_presence fap
     WHERE fap.fragment_id = tcf.fragment_id AND fap.pathogen_id = 'e_coli') AS ec_total_presence,
    (SELECT n_all_compounds FROM fragment_any_presence fap
     WHERE fap.fragment_id = tcf.fragment_id AND fap.pathogen_id = 'c_albicans') AS ca_total_presence

FROM target_compound_fragments tcf
LEFT JOIN fragment_specificity fs ON tcf.fragment_id = fs.fragment_id
ORDER BY
    tcf.compound_id,
    tcf.pathogen_id,
    tcf.attribution_score DESC;
