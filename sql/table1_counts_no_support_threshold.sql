-- ====================================================================================
-- Table 1: Fragment Counts WITH and WITHOUT Support Threshold
-- ====================================================================================
-- Purpose: Compare the effect of the >= 5 TP support threshold on fragment counts.
-- Shows: baseline, cheminfo_active, xai_prioritized (with threshold), xai_no_threshold
--
-- This helps reconcile Figure 4 numbers with the category-specific fragment CSVs.
-- ====================================================================================

-- Count 1: Baseline — all unique fragments per pathogen
WITH baseline AS (
    SELECT
        CASE
            WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
            WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
            WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        f.fragment_type,
        COUNT(DISTINCT cf.fragment_id) AS n_fragments
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
    GROUP BY cf.pathogen_id, f.fragment_type
),

-- Count 2: ChemInf-Active — fragments in active compounds only
cheminfo_active AS (
    SELECT
        CASE
            WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
            WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
            WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        f.fragment_type,
        COUNT(DISTINCT cf.fragment_id) AS n_fragments
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.target = 1
    GROUP BY cf.pathogen_id, f.fragment_type
),

-- Count 3: XAI-prioritized WITHOUT support threshold
-- Only: reliable + attribution >= 0.1 + mean attribution >= 0.1
xai_no_threshold AS (
    SELECT
        CASE
            WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
            WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
            WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        f.fragment_type,
        COUNT(DISTINCT cf.fragment_id) AS n_fragments
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.has_mismatch = 0
      AND rc.reliability_level = 'RELIABLE'
      AND cf.attribution_score >= 0.1
    GROUP BY cf.pathogen_id, f.fragment_type
    -- NOTE: no HAVING clause — no TP >= 5 threshold
),

-- Count 4: XAI-prioritized WITH support threshold (>= 5 TP, mean attr >= 0.1)
-- This matches the extract_fragment_story_sets.sql numbers (Figure 4)
xai_with_threshold AS (
    SELECT
        sub.pathogen,
        sub.fragment_type,
        COUNT(*) AS n_fragments
    FROM (
        SELECT
            CASE
                WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
                WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
                WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
            END AS pathogen,
            f.fragment_type,
            cf.fragment_id,
            COUNT(CASE WHEN rc.target = 1 THEN 1 END) AS tp_count,
            AVG(cf.attribution_score) AS mean_attr
        FROM compound_fragments cf
        JOIN fragments f ON cf.fragment_id = f.fragment_id
        JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
        WHERE f.fragment_type IN ('scaffold', 'substituent')
          AND rc.has_mismatch = 0
          AND rc.reliability_level = 'RELIABLE'
          AND cf.attribution_score >= 0.1
        GROUP BY cf.pathogen_id, f.fragment_type, cf.fragment_id
        HAVING COUNT(CASE WHEN rc.target = 1 THEN 1 END) >= 5
           AND AVG(cf.attribution_score) >= 0.1
    ) sub
    GROUP BY sub.pathogen, sub.fragment_type
),

-- Count 5: XAI-prioritized with lower thresholds (>= 1 TP, >= 2 TP, >= 3 TP)
xai_threshold_sweep AS (
    SELECT
        sub.pathogen,
        sub.fragment_type,
        sub.tp_count AS individual_tp,
        sub.mean_attr,
        sub.fragment_id
    FROM (
        SELECT
            CASE
                WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
                WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
                WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
            END AS pathogen,
            f.fragment_type,
            cf.fragment_id,
            COUNT(CASE WHEN rc.target = 1 THEN 1 END) AS tp_count,
            AVG(cf.attribution_score) AS mean_attr
        FROM compound_fragments cf
        JOIN fragments f ON cf.fragment_id = f.fragment_id
        JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
        WHERE f.fragment_type IN ('scaffold', 'substituent')
          AND rc.has_mismatch = 0
          AND rc.reliability_level = 'RELIABLE'
          AND cf.attribution_score >= 0.1
        GROUP BY cf.pathogen_id, f.fragment_type, cf.fragment_id
        HAVING AVG(cf.attribution_score) >= 0.1
    ) sub
)

-- Final summary table
SELECT
    b.pathogen,
    b.fragment_type,
    b.n_fragments AS baseline,
    ca.n_fragments AS cheminfo_active,
    xnt.n_fragments AS xai_no_support_filter,
    xwt.n_fragments AS xai_with_5tp_filter,

    -- Threshold sweep counts
    (SELECT COUNT(*) FROM xai_threshold_sweep xts
     WHERE xts.pathogen = b.pathogen AND xts.fragment_type = b.fragment_type
       AND xts.individual_tp >= 1) AS xai_tp_ge_1,
    (SELECT COUNT(*) FROM xai_threshold_sweep xts
     WHERE xts.pathogen = b.pathogen AND xts.fragment_type = b.fragment_type
       AND xts.individual_tp >= 2) AS xai_tp_ge_2,
    (SELECT COUNT(*) FROM xai_threshold_sweep xts
     WHERE xts.pathogen = b.pathogen AND xts.fragment_type = b.fragment_type
       AND xts.individual_tp >= 3) AS xai_tp_ge_3,
    (SELECT COUNT(*) FROM xai_threshold_sweep xts
     WHERE xts.pathogen = b.pathogen AND xts.fragment_type = b.fragment_type
       AND xts.individual_tp >= 5) AS xai_tp_ge_5,
    (SELECT COUNT(*) FROM xai_threshold_sweep xts
     WHERE xts.pathogen = b.pathogen AND xts.fragment_type = b.fragment_type
       AND xts.individual_tp >= 10) AS xai_tp_ge_10

FROM baseline b
LEFT JOIN cheminfo_active ca ON b.pathogen = ca.pathogen AND b.fragment_type = ca.fragment_type
LEFT JOIN xai_no_threshold xnt ON b.pathogen = xnt.pathogen AND b.fragment_type = xnt.fragment_type
LEFT JOIN xai_with_threshold xwt ON b.pathogen = xwt.pathogen AND b.fragment_type = xwt.fragment_type
ORDER BY b.pathogen, b.fragment_type;
