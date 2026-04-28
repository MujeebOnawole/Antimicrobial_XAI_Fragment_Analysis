-- ====================================================================================
-- DIAGNOSTIC: Did substituent attributions use the 0.5x heuristic or full SME?
-- ====================================================================================
-- If heuristic: substituent_attr / scaffold_attr = exactly 0.5
-- If full SME:  the ratio varies freely
--
-- We pair scaffolds and substituents within the same compound+pathogen.
-- A compound may have multiple scaffolds, so we check if the substituent
-- attribution matches 0.5 * ANY scaffold attribution in that compound.
-- ====================================================================================

-- PART 1: Raw examples — eyeball the ratios (20 rows per pathogen)
WITH scaffolds AS (
    SELECT cf.compound_id, cf.pathogen_id, cf.fragment_id, cf.attribution_score AS scaffold_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type = 'scaffold'
      AND cf.attribution_score IS NOT NULL
      AND ABS(cf.attribution_score) > 0.05
),
substituents AS (
    SELECT cf.compound_id, cf.pathogen_id, cf.fragment_id, cf.attribution_score AS sub_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type = 'substituent'
      AND cf.attribution_score IS NOT NULL
)
SELECT
    s.pathogen_id,
    s.compound_id,
    s.fragment_id AS scaffold_frag_id,
    ROUND(s.scaffold_attr::numeric, 4) AS scaffold_attr,
    sub.fragment_id AS sub_frag_id,
    ROUND(sub.sub_attr::numeric, 4) AS sub_attr,
    ROUND((sub.sub_attr / s.scaffold_attr)::numeric, 6) AS ratio
FROM scaffolds s
JOIN substituents sub
    ON s.compound_id = sub.compound_id
    AND s.pathogen_id = sub.pathogen_id
WHERE ABS(s.scaffold_attr) > 0.05
ORDER BY s.pathogen_id, s.compound_id
LIMIT 60;


-- PART 2: Summary — does the ratio cluster at 0.5 or spread out?
WITH scaffolds AS (
    SELECT cf.compound_id, cf.pathogen_id, cf.fragment_id, cf.attribution_score AS scaffold_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type = 'scaffold'
      AND cf.attribution_score IS NOT NULL
      AND ABS(cf.attribution_score) > 0.05
),
substituents AS (
    SELECT cf.compound_id, cf.pathogen_id, cf.fragment_id, cf.attribution_score AS sub_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    WHERE f.fragment_type = 'substituent'
      AND cf.attribution_score IS NOT NULL
),
ratios AS (
    SELECT
        s.pathogen_id,
        s.compound_id,
        sub.fragment_id AS sub_frag_id,
        s.fragment_id AS scaffold_frag_id,
        sub.sub_attr,
        s.scaffold_attr,
        (sub.sub_attr / s.scaffold_attr) AS ratio
    FROM scaffolds s
    JOIN substituents sub
        ON s.compound_id = sub.compound_id
        AND s.pathogen_id = sub.pathogen_id
    WHERE ABS(s.scaffold_attr) > 0.05
)
SELECT
    pathogen_id,
    COUNT(*) AS n_pairs,
    ROUND(AVG(ratio)::numeric, 4) AS mean_ratio,
    ROUND(STDDEV(ratio)::numeric, 4) AS std_ratio,
    ROUND(MIN(ratio)::numeric, 4) AS min_ratio,
    ROUND(PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY ratio)::numeric, 4) AS q25,
    ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY ratio)::numeric, 4) AS median,
    ROUND(PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY ratio)::numeric, 4) AS q75,
    ROUND(MAX(ratio)::numeric, 4) AS max_ratio,
    -- How many are exactly 0.5 (within floating point tolerance)?
    COUNT(CASE WHEN ABS(ratio - 0.5) < 0.001 THEN 1 END) AS n_exact_half,
    ROUND(
        COUNT(CASE WHEN ABS(ratio - 0.5) < 0.001 THEN 1 END)::numeric
        / COUNT(*)::numeric * 100, 1
    ) AS pct_exact_half
FROM ratios
GROUP BY pathogen_id
ORDER BY pathogen_id;


-- PART 3: Check compound_fragments schema for reference
SELECT column_name, data_type
FROM information_schema.columns
WHERE table_name = 'compound_fragments'
ORDER BY ordinal_position;
