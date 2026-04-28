-- ====================================================================================
-- Figure 6: Detailed Conversion Tables for CHEMBL1290465 → CHEMBL120427
-- ====================================================================================
-- Generates three tables for the SA-only → SA+EC dual conversion story:
--   Table A: CHEMBL1290465 (SA-active only) — all fragments with SA + EC attributions
--   Table B: CHEMBL120427 (dual active) — SA model attributions
--   Table C: CHEMBL120427 (dual active) — EC model attributions
--
-- Key question answered: Where does CHEMBL120427 get EC=0.913?
--   Answer: Not from any single high-EC fragment, but from REMOVING the strongly
--   EC-negative fragments present in CHEMBL1290465 (-0.381) and replacing with
--   fragments that are at worst -0.169 in EC. The net fragment landscape shifts
--   from EC-hostile to EC-permissive.
-- ====================================================================================

-- ==========================================
-- TABLE A: CHEMBL1290465 — SA-only compound
-- Shows SA and EC attributions side-by-side
-- ==========================================
SELECT
    'Table A: CHEMBL1290465 (SA-active only)' AS table_label,
    cf_sa.fragment_id,
    f.smiles AS fragment_smiles,
    f.fragment_type,
    ROUND(cf_sa.attribution_score::numeric, 4) AS sa_attribution,
    ROUND(cf_ec.attribution_score::numeric, 4) AS ec_attribution,

    -- Population-level specificity (no support threshold)
    COALESCE(
        (SELECT
            CASE
                WHEN COUNT(DISTINCT fpp.pathogen_id) = 3 THEN 'PAN-PATHOGEN'
                WHEN COUNT(DISTINCT fpp.pathogen_id) = 2
                    AND BOOL_OR(fpp.pathogen_id = 's_aureus')
                    AND BOOL_OR(fpp.pathogen_id = 'e_coli') THEN 'SA+EC DUAL'
                WHEN COUNT(DISTINCT fpp.pathogen_id) = 1
                    AND MAX(fpp.pathogen_id) = 's_aureus' THEN 'SA-SPECIFIC'
                WHEN COUNT(DISTINCT fpp.pathogen_id) = 1
                    AND MAX(fpp.pathogen_id) = 'e_coli' THEN 'EC-SPECIFIC'
                ELSE 'OTHER'
            END
        FROM compound_fragments fpp
        JOIN reliable_compounds rp ON fpp.compound_id = rp.compound_id AND fpp.pathogen_id = rp.pathogen_id
        WHERE fpp.fragment_id = cf_sa.fragment_id
          AND fpp.attribution_score >= 0.1
          AND rp.has_mismatch = 0
          AND rp.reliability_level = 'RELIABLE'
          AND rp.target = 1
        ),
        'NOT POSITIVE'
    ) AS population_specificity,

    -- SA TP support count
    (SELECT COUNT(*)
     FROM compound_fragments fpp
     JOIN reliable_compounds rp ON fpp.compound_id = rp.compound_id AND fpp.pathogen_id = rp.pathogen_id
     WHERE fpp.fragment_id = cf_sa.fragment_id
       AND fpp.pathogen_id = 's_aureus'
       AND fpp.attribution_score >= 0.1
       AND rp.has_mismatch = 0 AND rp.reliability_level = 'RELIABLE' AND rp.target = 1
    ) AS sa_tp_support,

    -- EC TP support count
    (SELECT COUNT(*)
     FROM compound_fragments fpp
     JOIN reliable_compounds rp ON fpp.compound_id = rp.compound_id AND fpp.pathogen_id = rp.pathogen_id
     WHERE fpp.fragment_id = cf_sa.fragment_id
       AND fpp.pathogen_id = 'e_coli'
       AND fpp.attribution_score >= 0.1
       AND rp.has_mismatch = 0 AND rp.reliability_level = 'RELIABLE' AND rp.target = 1
    ) AS ec_tp_support

FROM compound_fragments cf_sa
JOIN fragments f ON cf_sa.fragment_id = f.fragment_id
JOIN reliable_compounds rc_sa ON cf_sa.compound_id = rc_sa.compound_id AND cf_sa.pathogen_id = rc_sa.pathogen_id
-- Join EC model for same compound
LEFT JOIN compound_fragments cf_ec ON cf_ec.compound_id = cf_sa.compound_id
    AND cf_ec.fragment_id = cf_sa.fragment_id
    AND cf_ec.pathogen_id = 'e_coli'
WHERE cf_sa.compound_id = 'CHEMBL1290465'
  AND cf_sa.pathogen_id = 's_aureus'
  AND f.fragment_type = 'substituent'
ORDER BY cf_sa.attribution_score DESC;


-- ==========================================
-- TABLE B: CHEMBL120427 — SA model view
-- ==========================================
SELECT
    'Table B: CHEMBL120427 SA model' AS table_label,
    cf.fragment_id,
    f.smiles AS fragment_smiles,
    f.fragment_type,
    ROUND(cf.attribution_score::numeric, 4) AS sa_attribution,
    ROUND(rc.ensemble_prediction::numeric, 4) AS sa_prediction,
    rc.target AS sa_true_activity
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
WHERE cf.compound_id = 'CHEMBL120427'
  AND cf.pathogen_id = 's_aureus'
  AND f.fragment_type = 'substituent'
ORDER BY cf.attribution_score DESC;


-- ==========================================
-- TABLE C: CHEMBL120427 — EC model view
-- ==========================================
SELECT
    'Table C: CHEMBL120427 EC model' AS table_label,
    cf.fragment_id,
    f.smiles AS fragment_smiles,
    f.fragment_type,
    ROUND(cf.attribution_score::numeric, 4) AS ec_attribution,
    ROUND(rc.ensemble_prediction::numeric, 4) AS ec_prediction,
    rc.target AS ec_true_activity
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
WHERE cf.compound_id = 'CHEMBL120427'
  AND cf.pathogen_id = 'e_coli'
  AND f.fragment_type = 'substituent'
ORDER BY cf.attribution_score DESC;
