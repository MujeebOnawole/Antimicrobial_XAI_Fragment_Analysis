-- ====================================================================================
-- EXTRACT PERFECT EXEMPLARS v26 (FAST VERSION)
-- Split into 3 small queries — one per compound — to avoid slow query plans
-- ====================================================================================

-- ============================================================
-- 1. CS000268449 (SA-only)
-- ============================================================
SELECT
    'SA_only' AS activity_pattern,
    cf.compound_id,
    c.smiles AS compound_smiles,
    CASE cf.pathogen_id
        WHEN 's_aureus'   THEN 'SA'
        WHEN 'e_coli'     THEN 'EC'
        WHEN 'c_albicans' THEN 'CA'
    END AS model,
    rc.target AS is_active,
    ROUND(rc.ensemble_prediction::numeric, 4) AS ensemble_prediction,
    rc.prediction_class,
    cf.fragment_id,
    f.smiles AS fragment_smiles,
    f.fragment_type,
    f.num_heavy_atoms,
    ROUND(cf.attribution_score::numeric, 4) AS attribution,
    CASE
        WHEN cf.attribution_score >= 0.1  THEN 'POSITIVE'
        WHEN cf.attribution_score <= -0.1 THEN 'NEGATIVE'
        ELSE 'NEUTRAL'
    END AS attribution_class
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
JOIN compounds c ON cf.compound_id = c.compound_id AND cf.pathogen_id = c.pathogen_id
WHERE cf.compound_id = 'CS000268449'
  AND f.fragment_type IN ('scaffold', 'substituent')
  AND rc.reliability_level = 'RELIABLE'
  AND rc.has_mismatch = 0
ORDER BY cf.pathogen_id, cf.attribution_score DESC;


-- ============================================================
-- 2. CHEMBL1783387 (EC-only)
-- ============================================================
SELECT
    'EC_only' AS activity_pattern,
    cf.compound_id,
    c.smiles AS compound_smiles,
    CASE cf.pathogen_id
        WHEN 's_aureus'   THEN 'SA'
        WHEN 'e_coli'     THEN 'EC'
        WHEN 'c_albicans' THEN 'CA'
    END AS model,
    rc.target AS is_active,
    ROUND(rc.ensemble_prediction::numeric, 4) AS ensemble_prediction,
    rc.prediction_class,
    cf.fragment_id,
    f.smiles AS fragment_smiles,
    f.fragment_type,
    f.num_heavy_atoms,
    ROUND(cf.attribution_score::numeric, 4) AS attribution,
    CASE
        WHEN cf.attribution_score >= 0.1  THEN 'POSITIVE'
        WHEN cf.attribution_score <= -0.1 THEN 'NEGATIVE'
        ELSE 'NEUTRAL'
    END AS attribution_class
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
JOIN compounds c ON cf.compound_id = c.compound_id AND cf.pathogen_id = c.pathogen_id
WHERE cf.compound_id = 'CHEMBL1783387'
  AND f.fragment_type IN ('scaffold', 'substituent')
  AND rc.reliability_level = 'RELIABLE'
  AND rc.has_mismatch = 0
ORDER BY cf.pathogen_id, cf.attribution_score DESC;


-- ============================================================
-- 3. CS000064143 (CA-only)
-- ============================================================
SELECT
    'CA_only' AS activity_pattern,
    cf.compound_id,
    c.smiles AS compound_smiles,
    CASE cf.pathogen_id
        WHEN 's_aureus'   THEN 'SA'
        WHEN 'e_coli'     THEN 'EC'
        WHEN 'c_albicans' THEN 'CA'
    END AS model,
    rc.target AS is_active,
    ROUND(rc.ensemble_prediction::numeric, 4) AS ensemble_prediction,
    rc.prediction_class,
    cf.fragment_id,
    f.smiles AS fragment_smiles,
    f.fragment_type,
    f.num_heavy_atoms,
    ROUND(cf.attribution_score::numeric, 4) AS attribution,
    CASE
        WHEN cf.attribution_score >= 0.1  THEN 'POSITIVE'
        WHEN cf.attribution_score <= -0.1 THEN 'NEGATIVE'
        ELSE 'NEUTRAL'
    END AS attribution_class
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
JOIN compounds c ON cf.compound_id = c.compound_id AND cf.pathogen_id = c.pathogen_id
WHERE cf.compound_id = 'CS000064143'
  AND f.fragment_type IN ('scaffold', 'substituent')
  AND rc.reliability_level = 'RELIABLE'
  AND rc.has_mismatch = 0
ORDER BY cf.pathogen_id, cf.attribution_score DESC;
