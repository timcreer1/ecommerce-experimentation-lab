
-- Calculate pre-treatment covariate balance across experimental arms
WITH numeric_features AS (
    SELECT
        e.segment AS treatment,
        v.feature,
        '' AS category_level,
        CAST(v.x AS DOUBLE) AS x
    FROM experiment e
    CROSS JOIN LATERAL (
        VALUES
            ('recency', e.recency),
            ('history', e.history),
            ('mens', e.mens),
            ('womens', e.womens),
            ('newbie', e.newbie)
    ) AS v(feature, x)
),

-- Convert categorical fields into a common long format
categorical_features AS (
    SELECT
        e.segment AS treatment,
        v.feature,
        v.category_level
    FROM experiment e
    CROSS JOIN LATERAL (
        VALUES
            ('zip_code', e.zip_code),
            ('channel', e.channel),
            ('history_segment', e.history_segment)
    ) AS v(feature, category_level)
),

category_levels AS (
    SELECT DISTINCT feature, category_level
    FROM categorical_features
),

-- Create one binary indicator per category
categorical_indicators AS (
    SELECT
        c.treatment,
        c.feature,
        l.category_level,
        CAST(c.category_level = l.category_level AS DOUBLE) AS x
    FROM categorical_features c
    INNER JOIN category_levels l
        ON c.feature = l.feature
),

all_features AS (
    SELECT * FROM numeric_features
    UNION ALL
    SELECT * FROM categorical_indicators
),

-- Calculate each covariate's mean and variance by arm
group_stats AS (
    SELECT
        treatment,
        feature,
        category_level,
        COUNT(*) AS n_records,
        AVG(x) AS mean_value,
        VAR_SAMP(x) AS variance_value
    FROM all_features
    GROUP BY treatment, feature, category_level
),

control_stats AS (
    SELECT *
    FROM group_stats
    WHERE treatment = ?
),

-- Join each treatment against the shared control
comparisons AS (
    SELECT
        t.treatment,
        t.feature,
        t.category_level,
        c.n_records AS n_control,
        t.n_records AS n_treatment,
        c.mean_value AS control_mean,
        t.mean_value AS treatment_mean,
        t.mean_value - c.mean_value AS mean_difference,
        SQRT(
            (t.variance_value + c.variance_value) / 2.0
        ) AS pooled_sd
    FROM group_stats t
    INNER JOIN control_stats c
        ON t.feature = c.feature
        AND t.category_level = c.category_level
    WHERE t.treatment <> c.treatment
),

balance AS (
    SELECT *,
        CASE
            WHEN pooled_sd = 0 AND mean_difference = 0 THEN 0.0
            WHEN pooled_sd > 0 THEN mean_difference / pooled_sd
            ELSE NULL
        END AS smd
    FROM comparisons
)

SELECT *,
    ABS(smd) AS abs_smd,
    CASE
        WHEN smd IS NULL THEN 'Undefined - investigate'
        WHEN ABS(smd) >= 0.10 THEN 'Investigate'
        ELSE 'Balanced'
    END AS balance_status
FROM balance
ORDER BY abs_smd DESC NULLS FIRST, treatment, feature;

