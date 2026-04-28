-- ====================================================================================
-- EXTRACT PERFECT EXEMPLARS v26: Full fragment data for 3 best candidates
-- ====================================================================================
-- CS000268449  — SA-only (SA active, EC/CA inactive)
-- CHEMBL1783387 — EC-only (EC active, SA/CA inactive)
-- CS000064143  — CA-only (CA active, SA/EC inactive)
--
-- Output: one row per compound × model × fragment
-- Export as CSV: perfect_exemplars_v26_fragments.csv
-- ====================================================================================

WITH target_compounds AS (
    SELECT compound_id,
           CASE
               WHEN compound_id = 'CS000268449'  THEN 'SA_only'
               WHEN compound_id = 'CHEMBL1783387' THEN 'EC_only'
               WHEN compound_id = 'CS000064143'   THEN 'CA_only'
           END AS activity_pattern
    FROM (VALUES ('CS000268449'), ('CHEMBL1783387'), ('CS000064143')) AS v(compound_id)
),

-- Compound metadata from all 3 pathogen models
compound_meta AS (
    SELECT
        rc.compound_id,
        rc.pathogen_id,
        c.smiles AS compound_smiles,
        rc.target AS is_active,
        ROUND(rc.ensemble_prediction::numeric, 4) AS ensemble_prediction,
        rc.prediction_class,
        rc.reliability_level
    FROM reliable_compounds rc
    JOIN compounds c ON rc.compound_id = c.compound_id AND rc.pathogen_id = c.pathogen_id
    WHERE rc.compound_id IN (SELECT compound_id FROM target_compounds)
      AND rc.reliability_level = 'RELIABLE'
      AND rc.has_mismatch = 0
),

-- All fragments for these compounds
all_frags AS (
    SELECT
        cf.compound_id,
        cf.pathogen_id,
        cf.fragment_id,
        f.smiles AS fragment_smiles,
        f.fragment_type,
        f.num_heavy_atoms,
        ROUND(cf.attribution_score::numeric, 4) AS attribution
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id
                               AND cf.pathogen_id = rc.pathogen_id
    WHERE cf.compound_id IN (SELECT compound_id FROM target_compounds)
      AND f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE'
      AND rc.has_mismatch = 0
)

SELECT
    tc.activity_pattern,
    cm.compound_id,
    cm.compound_smiles,
    CASE cm.pathogen_id
        WHEN 's_aureus'   THEN 'SA'
        WHEN 'e_coli'     THEN 'EC'
        WHEN 'c_albicans' THEN 'CA'
    END AS model,
    cm.is_active,
    cm.ensemble_prediction,
    cm.prediction_class,
    af.fragment_id,
    af.fragment_smiles,
    af.fragment_type,
    af.num_heavy_atoms,
    af.attribution,
    CASE
        WHEN af.attribution >= 0.1  THEN 'POSITIVE'
        WHEN af.attribution <= -0.1 THEN 'NEGATIVE'
        ELSE 'NEUTRAL'
    END AS attribution_class

FROM target_compounds tc
JOIN compound_meta cm ON tc.compound_id = cm.compound_id
JOIN all_frags af ON cm.compound_id = af.compound_id AND cm.pathogen_id = af.pathogen_id

ORDER BY
    tc.activity_pattern,
    cm.compound_id,
    cm.pathogen_id,
    af.attribution DESC;
