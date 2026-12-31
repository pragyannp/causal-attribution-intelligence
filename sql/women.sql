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
        -- the further features of the causal graph
        CASE WHEN v157 IS NOT NULL THEN (v157 >= 1)::INT + (v158 >= 1)::INT + (v159 >= 1)::INT + COALESCE(v171a >= 1, FALSE)::INT END AS media,  -- newspaper, radio, television, internet
        CASE WHEN v743a IS NOT NULL THEN (v743a <= 3)::INT + COALESCE(v743b <= 3, FALSE)::INT + COALESCE(v743d <= 3, FALSE)::INT + COALESCE(v743f <= 3, FALSE)::INT END AS say,  -- her health care, large purchases, visits to her family, his earnings
        COALESCE(v744a = 1, FALSE)::INT + COALESCE(v744b = 1, FALSE)::INT + COALESCE(v744c = 1, FALSE)::INT + COALESCE(v744d = 1, FALSE)::INT + COALESCE(v744e = 1, FALSE)::INT AS accepts,
        v201 AS children, COALESCE(v213 = 1, FALSE)::INT AS pregnant,
        GREATEST(v463a = 1, v463b = 1, v463c = 1, v463d = 1, v463f = 1, v463g = 1, v463j = 1, v463k = 1, v463l = 1, v463x = 1)::INT AS tobacco,
        (v467b = 1)::INT + (v467c = 1)::INT + (v467d = 1)::INT + (v467e = 1)::INT + (v467f = 1)::INT + (v467g = 1)::INT AS obstacles,  -- "a big problem": permission, money, distance, transport, going alone, no woman to treat her
        CASE WHEN v456 BETWEEN 20 AND 200 THEN v456 / 10.0 END AS haemoglobin,
        CASE WHEN v445 BETWEEN 1200 AND 6000 THEN v445 / 100.0 END AS bmi,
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
