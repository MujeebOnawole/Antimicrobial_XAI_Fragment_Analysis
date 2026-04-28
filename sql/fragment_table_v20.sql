-- ====================================================================================
-- FRAGMENT TABLE v20: Complete funnel for Johannes's manuscript table
-- ====================================================================================
-- Ground truth from database (reliable_compounds + compound_fragments).
-- Rows:
--   1. Reliable compounds count
--   2. Total Fragments (all unique in reliable compounds)
--   3. ChemoInf Active (fragments in active reliable compounds, target=1)
--   4. ChemoInf Inactive (fragments in inactive reliable compounds, target=0)
--   5. ChemoInf Both (fragments appearing in BOTH active and inactive)
--   6. XAI Total Positive (attribution >= 0.1, >=5 TP, mean attr >= 0.1)
--   7. XAI Total Negative (attribution <= -0.1, >=5 TN, mean attr <= -0.1)
-- ====================================================================================


-- ============================================================
-- SECTION 1: Reliable compound counts
-- ============================================================
SELECT
    CASE
        WHEN pathogen_id = 's_aureus' THEN 'SA'
        WHEN pathogen_id = 'e_coli' THEN 'EC'
        WHEN pathogen_id = 'c_albicans' THEN 'CA'
    END AS pathogen,
    COUNT(*) AS reliable_compounds,
    COUNT(CASE WHEN target = 1 THEN 1 END) AS active,
    COUNT(CASE WHEN target = 0 THEN 1 END) AS inactive
FROM reliable_compounds
WHERE reliability_level = 'RELIABLE'
  AND has_mismatch = 0
GROUP BY pathogen_id
ORDER BY pathogen;


-- ============================================================
-- SECTION 2: Total unique fragments per pathogen
-- (from reliable compounds with RELIABLE level + no mismatch)
-- ============================================================
SELECT
    CASE
        WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
        WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
        WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
    END AS pathogen,
    COUNT(DISTINCT cf.fragment_id) AS total_fragments
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
WHERE f.fragment_type IN ('scaffold', 'substituent')
  AND rc.reliability_level = 'RELIABLE'
  AND rc.has_mismatch = 0
GROUP BY cf.pathogen_id
ORDER BY pathogen;


-- ============================================================
-- SECTION 3: ChemoInf Active — fragments in active compounds
-- ============================================================
SELECT
    CASE
        WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
        WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
        WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
    END AS pathogen,
    COUNT(DISTINCT cf.fragment_id) AS chemoinf_active
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
WHERE f.fragment_type IN ('scaffold', 'substituent')
  AND rc.reliability_level = 'RELIABLE'
  AND rc.has_mismatch = 0
  AND rc.target = 1
GROUP BY cf.pathogen_id
ORDER BY pathogen;


-- ============================================================
-- SECTION 4: ChemoInf Inactive — fragments in inactive compounds
-- ============================================================
SELECT
    CASE
        WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
        WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
        WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
    END AS pathogen,
    COUNT(DISTINCT cf.fragment_id) AS chemoinf_inactive
FROM compound_fragments cf
JOIN fragments f ON cf.fragment_id = f.fragment_id
JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
WHERE f.fragment_type IN ('scaffold', 'substituent')
  AND rc.reliability_level = 'RELIABLE'
  AND rc.has_mismatch = 0
  AND rc.target = 0
GROUP BY cf.pathogen_id
ORDER BY pathogen;


-- ============================================================
-- SECTION 5: ChemoInf Both — fragments in BOTH active AND inactive
-- ============================================================
SELECT
    sub.pathogen,
    COUNT(*) AS chemoinf_both_active_and_inactive
FROM (
    SELECT
        CASE
            WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
            WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
            WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        cf.fragment_id,
        COUNT(DISTINCT CASE WHEN rc.target = 1 THEN rc.compound_id END) AS n_active_compounds,
        COUNT(DISTINCT CASE WHEN rc.target = 0 THEN rc.compound_id END) AS n_inactive_compounds
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE'
      AND rc.has_mismatch = 0
    GROUP BY cf.pathogen_id, cf.fragment_id
    HAVING COUNT(DISTINCT CASE WHEN rc.target = 1 THEN rc.compound_id END) > 0
       AND COUNT(DISTINCT CASE WHEN rc.target = 0 THEN rc.compound_id END) > 0
) sub
GROUP BY sub.pathogen
ORDER BY sub.pathogen;


-- ============================================================
-- SECTION 6: XAI Total Positive — positive fragments per pathogen
-- (attribution >= 0.1, >= 5 TP, mean attribution >= 0.1)
-- ============================================================
SELECT
    sub.pathogen,
    COUNT(*) AS xai_total_positive
FROM (
    SELECT
        CASE
            WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
            WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
            WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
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
    GROUP BY cf.pathogen_id, cf.fragment_id
    HAVING COUNT(CASE WHEN rc.target = 1 THEN 1 END) >= 5
       AND AVG(cf.attribution_score) >= 0.1
) sub
GROUP BY sub.pathogen
ORDER BY sub.pathogen;


-- ============================================================
-- SECTION 7: XAI Total Negative — negative fragments per pathogen
-- (attribution <= -0.1, >= 5 TN, mean attribution <= -0.1)
-- ============================================================
SELECT
    sub.pathogen,
    COUNT(*) AS xai_total_negative
FROM (
    SELECT
        CASE
            WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
            WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
            WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        cf.fragment_id,
        COUNT(CASE WHEN rc.target = 0 THEN 1 END) AS tn_count,
        AVG(cf.attribution_score) AS mean_attr
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.has_mismatch = 0
      AND rc.reliability_level = 'RELIABLE'
      AND cf.attribution_score <= -0.1
    GROUP BY cf.pathogen_id, cf.fragment_id
    HAVING COUNT(CASE WHEN rc.target = 0 THEN 1 END) >= 5
       AND AVG(cf.attribution_score) <= -0.1
) sub
GROUP BY sub.pathogen
ORDER BY sub.pathogen;


-- ============================================================
-- SECTION 8: Combined summary — all numbers in one view
-- ============================================================
WITH
reliable AS (
    SELECT
        CASE WHEN pathogen_id = 's_aureus' THEN 'SA'
             WHEN pathogen_id = 'e_coli' THEN 'EC'
             WHEN pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        COUNT(*) AS n_compounds,
        COUNT(CASE WHEN target = 1 THEN 1 END) AS n_active,
        COUNT(CASE WHEN target = 0 THEN 1 END) AS n_inactive
    FROM reliable_compounds
    WHERE reliability_level = 'RELIABLE' AND has_mismatch = 0
    GROUP BY pathogen_id
),
total_frags AS (
    SELECT
        CASE WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
             WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
             WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        COUNT(DISTINCT cf.fragment_id) AS n
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
    GROUP BY cf.pathogen_id
),
active_frags AS (
    SELECT
        CASE WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
             WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
             WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        COUNT(DISTINCT cf.fragment_id) AS n
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
      AND rc.target = 1
    GROUP BY cf.pathogen_id
),
inactive_frags AS (
    SELECT
        CASE WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
             WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
             WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
        END AS pathogen,
        COUNT(DISTINCT cf.fragment_id) AS n
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
      AND rc.target = 0
    GROUP BY cf.pathogen_id
),
xai_pos AS (
    SELECT sub.pathogen, COUNT(*) AS n FROM (
        SELECT
            CASE WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
                 WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
                 WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
            END AS pathogen,
            cf.fragment_id
        FROM compound_fragments cf
        JOIN fragments f ON cf.fragment_id = f.fragment_id
        JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
        WHERE f.fragment_type IN ('scaffold', 'substituent')
          AND rc.has_mismatch = 0 AND rc.reliability_level = 'RELIABLE'
          AND cf.attribution_score >= 0.1
        GROUP BY cf.pathogen_id, cf.fragment_id
        HAVING COUNT(CASE WHEN rc.target = 1 THEN 1 END) >= 5
           AND AVG(cf.attribution_score) >= 0.1
    ) sub GROUP BY sub.pathogen
),
xai_neg AS (
    SELECT sub.pathogen, COUNT(*) AS n FROM (
        SELECT
            CASE WHEN cf.pathogen_id = 's_aureus' THEN 'SA'
                 WHEN cf.pathogen_id = 'e_coli' THEN 'EC'
                 WHEN cf.pathogen_id = 'c_albicans' THEN 'CA'
            END AS pathogen,
            cf.fragment_id
        FROM compound_fragments cf
        JOIN fragments f ON cf.fragment_id = f.fragment_id
        JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
        WHERE f.fragment_type IN ('scaffold', 'substituent')
          AND rc.has_mismatch = 0 AND rc.reliability_level = 'RELIABLE'
          AND cf.attribution_score <= -0.1
        GROUP BY cf.pathogen_id, cf.fragment_id
        HAVING COUNT(CASE WHEN rc.target = 0 THEN 1 END) >= 5
           AND AVG(cf.attribution_score) <= -0.1
    ) sub GROUP BY sub.pathogen
)
SELECT
    r.pathogen,
    r.n_compounds AS reliable_compounds,
    r.n_active AS reliable_active,
    r.n_inactive AS reliable_inactive,
    tf.n AS total_fragments,
    af.n AS chemoinf_active,
    inf.n AS chemoinf_inactive,
    xp.n AS xai_total_positive,
    xn.n AS xai_total_negative
FROM reliable r
LEFT JOIN total_frags tf ON r.pathogen = tf.pathogen
LEFT JOIN active_frags af ON r.pathogen = af.pathogen
LEFT JOIN inactive_frags inf ON r.pathogen = inf.pathogen
LEFT JOIN xai_pos xp ON r.pathogen = xp.pathogen
LEFT JOIN xai_neg xn ON r.pathogen = xn.pathogen
ORDER BY r.pathogen;
