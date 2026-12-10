-- Aggregate customer outcomes by experimental treatment
WITH treatment_metrics AS (
    SELECT
        segment AS treatment,
        COUNT(*) AS n_customers,
        SUM(visit) AS n_visits,
        SUM(conversion) AS n_conversions,
        SUM(spend) AS total_revenue,
        AVG(spend) AS revenue_per_customer,
        STDDEV_SAMP(spend) AS spend_std
    FROM experiment
    GROUP BY segment
)

SELECT
    *,
    n_visits::DOUBLE / NULLIF(n_customers, 0)
        AS visit_rate,
    n_conversions::DOUBLE / NULLIF(n_customers, 0)
        AS conversion_rate,
    total_revenue / NULLIF(n_conversions, 0)
        AS revenue_per_purchaser
FROM treatment_metrics
ORDER BY treatment;
