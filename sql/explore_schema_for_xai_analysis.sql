-- ====================================================================================
-- SCHEMA EXPLORATION: Understanding tables for XAI filter decomposition
-- ====================================================================================
-- Run each section separately in DBeaver (highlight + Ctrl+Enter)
-- Goal: understand what columns we have to independently test:
--   1. Ensemble average prediction
--   2. Unanimous model agreement
--   3. XAI attribution alignment
--   4. All combinations of the above
-- ====================================================================================


-- ============================================================
-- SECTION 1: COMPOUNDS table — columns and sample data
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'compounds' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM compounds LIMIT 5;

-- How many compounds per pathogen?
SELECT pathogen_id, COUNT(*) AS n_compounds
FROM compounds
GROUP BY pathogen_id
ORDER BY pathogen_id;


-- ============================================================
-- SECTION 2: COMPOUND_PATTERNS table — columns and sample data
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'compound_patterns' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM compound_patterns LIMIT 5;

-- Row counts per pathogen
SELECT pathogen_id, COUNT(*) AS n
FROM compound_patterns
GROUP BY pathogen_id;


-- ============================================================
-- SECTION 3: INDIVIDUAL_PREDICTIONS table — columns and sample
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'individual_predictions' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM individual_predictions LIMIT 5;

-- How many models per pathogen?
SELECT pathogen_id, COUNT(DISTINCT model_number) AS n_models,
       COUNT(*) AS n_rows
FROM individual_predictions
GROUP BY pathogen_id;


-- ============================================================
-- SECTION 4: RELIABLE_COMPOUNDS table — columns and sample
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'reliable_compounds' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM reliable_compounds LIMIT 5;

-- Reliability level breakdown per pathogen
SELECT pathogen_id, reliability_level, has_mismatch,
       COUNT(*) AS n,
       COUNT(CASE WHEN target = 1 THEN 1 END) AS n_active,
       COUNT(CASE WHEN target = 0 THEN 1 END) AS n_inactive
FROM reliable_compounds
GROUP BY pathogen_id, reliability_level, has_mismatch
ORDER BY pathogen_id, reliability_level, has_mismatch;


-- ============================================================
-- SECTION 5: S_AUREUS_MODEL_PREDICTIONS — columns and sample
-- (Individual model-level predictions with reliability info)
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 's_aureus_model_predictions' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM s_aureus_model_predictions LIMIT 5;


-- ============================================================
-- SECTION 6: S_AUREUS_MODEL_ATTRIBUTIONS — columns and sample
-- (Per-model attribution scores)
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 's_aureus_model_attributions' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM s_aureus_model_attributions LIMIT 5;


-- ============================================================
-- SECTION 7: COMPOUND_FRAGMENTS — columns and sample
-- ============================================================
SELECT column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_name = 'compound_fragments' AND table_schema = 'public'
ORDER BY ordinal_position;

-- Sample rows
SELECT * FROM compound_fragments LIMIT 5;


-- ============================================================
-- SECTION 8: Quick cross-reference — same compound across tables
-- Pick one SA compound and see what data exists in each table
-- ============================================================
-- Find a compound that exists in multiple tables
SELECT c.compound_id, c.pathogen_id
FROM compounds c
WHERE c.pathogen_id = 's_aureus'
LIMIT 1;

-- Then for that compound (replace COMPOUND_ID_HERE with actual ID):
-- SELECT * FROM compounds WHERE compound_id = 'COMPOUND_ID_HERE' AND pathogen_id = 's_aureus';
-- SELECT * FROM compound_patterns WHERE compound_id = 'COMPOUND_ID_HERE' AND pathogen_id = 's_aureus';
-- SELECT * FROM individual_predictions WHERE compound_id = 'COMPOUND_ID_HERE' AND pathogen_id = 's_aureus';
-- SELECT * FROM reliable_compounds WHERE compound_id = 'COMPOUND_ID_HERE' AND pathogen_id = 's_aureus';
-- SELECT * FROM s_aureus_model_predictions WHERE compound_id = 'COMPOUND_ID_HERE';
-- SELECT * FROM compound_fragments WHERE compound_id = 'COMPOUND_ID_HERE' AND pathogen_id = 's_aureus';
