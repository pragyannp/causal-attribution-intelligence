-- One row for each ever-married woman of the violence module. Special codes become gaps, never a category or a "no".
-- Dates are counted in months since January 1900 (the "century month code" of the survey).
CREATE OR REPLACE TABLE women AS
WITH coded AS (
    SELECT
        v021 AS cluster, d005 / 1e6 AS weight, v008 AS interviewed, v509 AS married,
        -- the players
        v012 AS age, v511 AS age_married, (v008 - v509) / 12.0 AS years_married, (v503 = 2)::INT AS married_before,
        v024 AS state, (v025 = 2)::INT AS village, v008 AS month,
        CASE WHEN v130 IN (1, 2, 3, 4) THEN v130 ELSE 5 END AS religion,
        CASE WHEN s116 IN (1, 2, 3, 4) THEN s116 ELSE 0 END AS caste,
        CASE WHEN d121 IN (0, 1) THEN d121 ELSE 2 END AS father_beat_mother,
        CASE WHEN v133 < 90 THEN v133 END AS school_years,
        CASE WHEN v715 < 90 THEN v715 END AS his_school_years, v705 AS his_work,
        CASE WHEN d113 <> 1 THEN 0 WHEN d114 = 1 THEN 3 WHEN d114 = 2 THEN 2 ELSE 1 END AS his_drinking,  -- 1 never drunk, 2 sometimes, 3 often (the survey counts it the other way round)
        v191 / 1e5 AS wealth, v113 AS water, v116 AS toilet, v127 AS floor, v161 AS fuel,
        v119 AS electricity, v120 AS radio, v121 AS television, v122 AS fridge, v123 AS bicycle, v124 AS scooter, v125 AS car,
        -- the violence: physical or sexual, by the husband
        (d106 = 1 OR d107 = 1 OR d108 = 1)::INT AS violence, d109 AS first_after,
        -- the outcomes
        (v763a = 1 OR v763b = 1 OR v763c = 1)::INT AS sti,
        COALESCE(s234 IN (1, 3) AND v231 >= v008 - 60, FALSE)::INT AS loss,  -- a gap in s234 means that no pregnancy ended early in these years
        CASE WHEN v457 IN (1, 2) THEN 1 WHEN v457 IN (3, 4) THEN 0 END AS anaemia,
        CASE WHEN v626a IS NOT NULL THEN (v626a IN (1, 2))::INT END AS unmet,
        CASE WHEN m10_1 IS NOT NULL THEN (m10_1 >= 2)::INT END AS unplanned,
        CASE WHEN m14_1 < 98 THEN (m14_1 < 4)::INT END AS care,
        CASE WHEN m15_1 IS NOT NULL THEN (m15_1 < 20)::INT END AS home,
        CASE WHEN m18_1 IN (1, 2, 3) THEN 0 WHEN m18_1 IN (4, 5) THEN 1 END AS small,
        CASE WHEN v438 BETWEEN 1000 AND 2200 THEN v438 / 10.0 END AS height,
        -- complaints she also reports herself, but which violence hardly causes: they show whether women who speak about violence report more of everything
        CASE WHEN s728d IN (0, 1) THEN s728d END AS thyroid, CASE WHEN s728c IN (0, 1) THEN s728c END AS asthma,
        CAST(v024 AS BIGINT) * 100000 + CAST(v028 AS BIGINT) AS interviewer,
        b3_01 AS last_birth,
        -- what my first version had among its "controls", although violence is part of them or changes them
        d102 AS controlling, d104 AS emotional, d129 AS afraid, (d119y IS NOT NULL)::INT AS asked_about_help, COALESCE(1 - d119y, 0) AS sought_help
    FROM raw
    WHERE v044 = 1 AND v501 <> 0
)
SELECT
    *,
    -- the violence began in the twelve months from here on (code 95: already before the marriage, 98: she doesn't remember)
    CASE WHEN violence = 0 THEN NULL WHEN first_after = 95 THEN 0 WHEN first_after < 95 THEN married + 12 * first_after END AS began
FROM coded;
