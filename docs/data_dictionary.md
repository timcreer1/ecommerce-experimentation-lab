# Data dictionary

## 1. Source dataset

**Dataset:** Hillstrom MineThatData email marketing experiment

**Grain:** One reported customer record per row.

**Records:** 64,000.

**Outcome window:** 14 days.

**Download mirror:** https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz

The preparation script verifies source checksums before processing the data.

## 2. Customer-level fields

| Column | Type | Timing | Description |
|---|---|---|---|
| record_id | Integer | Technical | Generated unique record identifier |
| recency | Integer | Pre-treatment | Months since most recent purchase |
| history_segment | Categorical | Pre-treatment | Historical spending category |
| history | Numeric | Pre-treatment | Historical customer spending |
| mens | Binary | Pre-treatment | Indicator of previous men's merchandise purchases |
| womens | Binary | Pre-treatment | Indicator of previous women's merchandise purchases |
| zip_code | Categorical | Pre-treatment | Geographic classification |
| newbie | Binary | Pre-treatment | Recently acquired customer indicator |
| channel | Categorical | Pre-treatment | Historical purchasing channel |
| segment | Categorical | Assignment | Randomised email campaign assignment |
| visit | Binary | Outcome | Website visit indicator |
| conversion | Binary | Outcome | Purchase conversion indicator |
| spend | Numeric | Outcome | Customer spending during the outcome window |

The generated record_id is not an original customer identifier.

The source category spelling Surburban is retained for reproducibility.

## 3. Core analytical outputs

| File | Grain | Description |
|---|---|---|
| treatment_summary.csv | Treatment arm | Allocation and record counts |
| covariate_balance.csv | Treatment and covariate level | Standardised mean differences |
| experiment_metrics.csv | Treatment arm | Descriptive conversion, visit and revenue metrics |
| experiment_results.csv | Treatment and outcome | Estimated treatment effects and statistical inference |
| bootstrap_revenue_results.csv | Treatment arm | Bootstrap revenue effect and confidence interval |
| cuped_results.csv | Treatment and outcome | Adjusted estimates and variance reduction |
| segment_treatment_effects.csv | Treatment, feature and category | Exploratory subgroup conversion effects |
| interaction_test_results.csv | Treatment and feature | Formal interaction tests |
| sequential_simulation_results.csv | Monitoring strategy and scenario | Simulation performance |
| direct_campaign_comparison.csv | Outcome | Direct treatment-versus-treatment comparison |
| campaign_scenarios.csv | Treatment and commercial scenario | Contribution sensitivity analysis |
| commercial_base_case.csv | Treatment arm | Base-case commercial estimates |
| commercial_decision_summary.csv | Treatment and decision status | Counts of scenario classifications |

## 4. Metadata

| File | Purpose |
|---|---|
| data_quality.json | Source checksum, validation results and SRM |
| pipeline_run.json | Successful execution timestamp and runtime metadata |

## 5. Units and interpretation

- Conversion and visit rates are stored as proportions unless explicitly labelled as percentages.
- Absolute binary treatment effects are stored as proportions.
- Percentage-point fields multiply absolute proportion differences by 100.
- Relative uplift is distinct from absolute percentage-point uplift.
- Monetary values retain the dataset's dollar units.
- Adjusted p-values are populated where the corresponding multiple comparison procedure applies.
- Commercial costs and margins are scenario inputs rather than observed historical values.

## 6. Missing source information

Original customer identifiers, exposure timestamps, delivery compliance, actual marketing costs, unsubscribe outcomes and long-term customer retention are unavailable.
