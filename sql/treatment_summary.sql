-- Treatment allocation and record integrity
WITH treatment_counts AS (
    SELECT
        segment AS treatment,
        COUNT(*) AS n_records,
        COUNT(DISTINCT record_id) AS n_unique_records
    FROM experiment
    GROUP BY segment
)

SELECT
    treatment,
    n_records,
    n_unique_records,
    ROUND(
        100.0 * n_records / SUM(n_records) OVER (), 4
    ) AS allocation_pct,
    n_records - n_unique_records AS duplicate_record_ids
FROM treatment_counts
ORDER BY treatment;