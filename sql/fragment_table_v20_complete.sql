-- ====================================================================================
-- COMPLETE FRAGMENT TABLE v20 — Single query, one CSV output
-- ====================================================================================
-- All counts by fragment_id (database primary key) for consistency.
-- Reliable compounds = reliability_level = 'RELIABLE' AND has_mismatch = 0
-- Specificity = fragment_id NOT IN other pathogen's fragments (exact exclusion)
--
-- Output: one row per pathogen with all funnel numbers
-- ====================================================================================

WITH
-- ============================================================
-- Base: all fragments from reliable compounds per pathogen
-- ============================================================
all_frags AS (
    SELECT
        cf.pathogen_id,
        cf.fragment_id,
        rc.target,
        cf.attribution_score
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id
                               AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE'
      AND rc.has_mismatch = 0
),

-- ============================================================
-- Row 1: Reliable compound counts
-- ============================================================
reliable AS (
    SELECT pathogen_id,
           COUNT(*) AS n_compounds,
           COUNT(CASE WHEN target = 1 THEN 1 END) AS n_active,
           COUNT(CASE WHEN target = 0 THEN 1 END) AS n_inactive
    FROM reliable_compounds
    WHERE reliability_level = 'RELIABLE' AND has_mismatch = 0
    GROUP BY pathogen_id
),

-- ============================================================
-- Row 2: Total unique fragments
-- ============================================================
total_frags AS (
    SELECT pathogen_id, COUNT(DISTINCT fragment_id) AS n
    FROM all_frags
    GROUP BY pathogen_id
),

-- ============================================================
-- Row 3: ChemoInf Active (fragments in active compounds)
-- ============================================================
active_frags AS (
    SELECT pathogen_id, COUNT(DISTINCT fragment_id) AS n
    FROM all_frags WHERE target = 1
    GROUP BY pathogen_id
),

-- ============================================================
-- Row 4: ChemoInf Inactive (fragments in inactive compounds)
-- ============================================================
inactive_frags AS (
    SELECT pathogen_id, COUNT(DISTINCT fragment_id) AS n
    FROM all_frags WHERE target = 0
    GROUP BY pathogen_id
),

-- ============================================================
-- Row 5: XAI Total Positive (attr >= 0.1, >= 5 TP, mean >= 0.1)
-- ============================================================
xai_pos AS (
    SELECT pathogen_id, COUNT(*) AS n
    FROM (
        SELECT pathogen_id, fragment_id
        FROM all_frags
        WHERE attribution_score >= 0.1
        GROUP BY pathogen_id, fragment_id
        HAVING COUNT(CASE WHEN target = 1 THEN 1 END) >= 5
           AND AVG(attribution_score) >= 0.1
    ) sub
    GROUP BY pathogen_id
),

-- ============================================================
-- Row 6: XAI Total Negative (attr <= -0.1, >= 5 TN, mean <= -0.1)
-- ============================================================
xai_neg AS (
    SELECT pathogen_id, COUNT(*) AS n
    FROM (
        SELECT pathogen_id, fragment_id
        FROM all_frags
        WHERE attribution_score <= -0.1
        GROUP BY pathogen_id, fragment_id
        HAVING COUNT(CASE WHEN target = 0 THEN 1 END) >= 5
           AND AVG(attribution_score) <= -0.1
    ) sub
    GROUP BY pathogen_id
),

-- ============================================================
-- Row 7+8: XAI Selected Positive (pathogen-specific, exact)
-- A fragment is specific to pathogen X if its fragment_id does NOT
-- appear in any other pathogen's positive fragment set.
-- ============================================================
-- First: all positive fragment_ids per pathogen (same criteria as xai_pos)
pos_per_pathogen AS (
    SELECT pathogen_id, fragment_id
    FROM all_frags
    WHERE attribution_score >= 0.1
    GROUP BY pathogen_id, fragment_id
    HAVING COUNT(CASE WHEN target = 1 THEN 1 END) >= 5
       AND AVG(attribution_score) >= 0.1
),

-- Positive fragments that appear in OTHER pathogens (any, not just positive)
pos_in_other AS (
    SELECT DISTINCT pp.pathogen_id AS origin_pathogen, pp.fragment_id
    FROM pos_per_pathogen pp
    WHERE EXISTS (
        SELECT 1 FROM all_frags af
        WHERE af.fragment_id = pp.fragment_id
          AND af.pathogen_id != pp.pathogen_id
    )
),

-- Specific positive = in pos_per_pathogen but NOT in pos_in_other
xai_sel_pos AS (
    SELECT pp.pathogen_id, COUNT(*) AS n
    FROM pos_per_pathogen pp
    WHERE NOT EXISTS (
        SELECT 1 FROM pos_in_other pio
        WHERE pio.origin_pathogen = pp.pathogen_id
          AND pio.fragment_id = pp.fragment_id
    )
    GROUP BY pp.pathogen_id
),

-- ============================================================
-- Row 9+10: XAI Selected Negative (pathogen-specific, exact)
-- ============================================================
neg_per_pathogen AS (
    SELECT pathogen_id, fragment_id
    FROM all_frags
    WHERE attribution_score <= -0.1
    GROUP BY pathogen_id, fragment_id
    HAVING COUNT(CASE WHEN target = 0 THEN 1 END) >= 5
       AND AVG(attribution_score) <= -0.1
),

neg_in_other AS (
    SELECT DISTINCT np.pathogen_id AS origin_pathogen, np.fragment_id
    FROM neg_per_pathogen np
    WHERE EXISTS (
        SELECT 1 FROM all_frags af
        WHERE af.fragment_id = np.fragment_id
          AND af.pathogen_id != np.pathogen_id
    )
),

xai_sel_neg AS (
    SELECT np.pathogen_id, COUNT(*) AS n
    FROM neg_per_pathogen np
    WHERE NOT EXISTS (
        SELECT 1 FROM neg_in_other nio
        WHERE nio.origin_pathogen = np.pathogen_id
          AND nio.fragment_id = np.fragment_id
    )
    GROUP BY np.pathogen_id
),

-- ============================================================
-- Row 11+12: Dual pathogen counts (SA&EC, SA&CA, CA&EC)
-- Fragments positive in BOTH pathogens
-- ============================================================
dual_pos AS (
    SELECT
        CASE
            WHEN p1 = 'c_albicans' AND p2 = 'e_coli' THEN 'CA_EC'
            WHEN p1 = 'c_albicans' AND p2 = 's_aureus' THEN 'SA_CA'
            WHEN p1 = 'e_coli' AND p2 = 's_aureus' THEN 'SA_EC'
        END AS pair,
        COUNT(*) AS n
    FROM (
        SELECT pp1.fragment_id,
               LEAST(pp1.pathogen_id, pp2.pathogen_id) AS p1,
               GREATEST(pp1.pathogen_id, pp2.pathogen_id) AS p2
        FROM pos_per_pathogen pp1
        JOIN pos_per_pathogen pp2 ON pp1.fragment_id = pp2.fragment_id
                                  AND pp1.pathogen_id < pp2.pathogen_id
    ) pairs
    GROUP BY CASE
        WHEN p1 = 'c_albicans' AND p2 = 'e_coli' THEN 'CA_EC'
        WHEN p1 = 'c_albicans' AND p2 = 's_aureus' THEN 'SA_CA'
        WHEN p1 = 'e_coli' AND p2 = 's_aureus' THEN 'SA_EC'
    END
),

-- Pan: positive in ALL THREE pathogens
pan_pos AS (
    SELECT COUNT(*) AS n
    FROM pos_per_pathogen pp1
    JOIN pos_per_pathogen pp2 ON pp1.fragment_id = pp2.fragment_id AND pp2.pathogen_id = 'e_coli'
    JOIN pos_per_pathogen pp3 ON pp1.fragment_id = pp3.fragment_id AND pp3.pathogen_id = 'c_albicans'
    WHERE pp1.pathogen_id = 's_aureus'
)

-- ============================================================
-- FINAL OUTPUT: One row per pathogen, all numbers
-- ============================================================
SELECT
    CASE
        WHEN r.pathogen_id = 's_aureus' THEN 'SA'
        WHEN r.pathogen_id = 'e_coli' THEN 'EC'
        WHEN r.pathogen_id = 'c_albicans' THEN 'CA'
    END AS pathogen,
    r.n_compounds AS reliable_compounds,
    r.n_active AS reliable_active,
    r.n_inactive AS reliable_inactive,
    tf.n AS total_fragments,
    af.n AS chemoinf_active,
    inf.n AS chemoinf_inactive,
    xp.n AS xai_total_positive,
    xn.n AS xai_total_negative,
    COALESCE(xsp.n, 0) AS xai_specific_positive,
    COALESCE(xsn.n, 0) AS xai_specific_negative
FROM reliable r
LEFT JOIN total_frags tf ON r.pathogen_id = tf.pathogen_id
LEFT JOIN active_frags af ON r.pathogen_id = af.pathogen_id
LEFT JOIN inactive_frags inf ON r.pathogen_id = inf.pathogen_id
LEFT JOIN xai_pos xp ON r.pathogen_id = xp.pathogen_id
LEFT JOIN xai_neg xn ON r.pathogen_id = xn.pathogen_id
LEFT JOIN xai_sel_pos xsp ON r.pathogen_id = xsp.pathogen_id
LEFT JOIN xai_sel_neg xsn ON r.pathogen_id = xsn.pathogen_id
ORDER BY pathogen;

-- ============================================================
-- DUAL/PAN TABLE (separate output)
-- ============================================================
-- Re-run the dual/pan CTEs for output
WITH
all_frags AS (
    SELECT cf.pathogen_id, cf.fragment_id, rc.target, cf.attribution_score
    FROM compound_fragments cf
    JOIN fragments f ON cf.fragment_id = f.fragment_id
    JOIN reliable_compounds rc ON cf.compound_id = rc.compound_id AND cf.pathogen_id = rc.pathogen_id
    WHERE f.fragment_type IN ('scaffold', 'substituent')
      AND rc.reliability_level = 'RELIABLE' AND rc.has_mismatch = 0
),
pos_per_pathogen AS (
    SELECT pathogen_id, fragment_id
    FROM all_frags WHERE attribution_score >= 0.1
    GROUP BY pathogen_id, fragment_id
    HAVING COUNT(CASE WHEN target = 1 THEN 1 END) >= 5
       AND AVG(attribution_score) >= 0.1
)
SELECT 'SA_EC' AS pair, COUNT(*) AS n_positive
FROM pos_per_pathogen pp1
JOIN pos_per_pathogen pp2 ON pp1.fragment_id = pp2.fragment_id
WHERE pp1.pathogen_id = 's_aureus' AND pp2.pathogen_id = 'e_coli'
UNION ALL
SELECT 'SA_CA', COUNT(*)
FROM pos_per_pathogen pp1
JOIN pos_per_pathogen pp2 ON pp1.fragment_id = pp2.fragment_id
WHERE pp1.pathogen_id = 's_aureus' AND pp2.pathogen_id = 'c_albicans'
UNION ALL
SELECT 'CA_EC', COUNT(*)
FROM pos_per_pathogen pp1
JOIN pos_per_pathogen pp2 ON pp1.fragment_id = pp2.fragment_id
WHERE pp1.pathogen_id = 'c_albicans' AND pp2.pathogen_id = 'e_coli'
UNION ALL
SELECT 'SA_EC_CA', COUNT(*)
FROM pos_per_pathogen pp1
JOIN pos_per_pathogen pp2 ON pp1.fragment_id = pp2.fragment_id AND pp2.pathogen_id = 'e_coli'
JOIN pos_per_pathogen pp3 ON pp1.fragment_id = pp3.fragment_id AND pp3.pathogen_id = 'c_albicans'
WHERE pp1.pathogen_id = 's_aureus'
ORDER BY pair;
