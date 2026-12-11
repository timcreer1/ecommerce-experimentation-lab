# Statistical methodology

## 1. Data preparation

The source dataset is downloaded and verified against expected checksums.

The pipeline validates the schema, normalises column names, creates technical record identifiers and exports the processed dataset to Parquet.

Identical rows are retained because original customer identifiers are unavailable. Identical observed characteristics do not establish duplicate customers.

## 2. Experiment health

Sample ratio mismatch is evaluated using a chi-square goodness-of-fit test against the expected equal allocation.

Pre-treatment covariate balance is evaluated using standardised mean differences.

For numeric covariates, the SMD is the difference in treatment and control means divided by their pooled standard deviation.

Categorical covariates are evaluated through category-level indicator variables.

DuckDB and Python calculations are independently reconciled.

## 3. Statistical inference

The analysis estimates intent-to-treat differences between assigned groups.

Binary outcomes use two-sided pooled two-proportion z-tests and individual Newcombe confidence intervals.

Revenue per assigned customer uses Welch's unequal-variance t-test and confidence intervals.

Absolute treatment effect:

    Treatment mean - Control mean

Relative treatment effect:

    Absolute treatment effect / Control mean

Relative effects are undefined when the control mean equals zero.

The two primary conversion p-values receive Holm family-wise error correction. Reported confidence intervals are individual rather than simultaneous intervals.

Secondary visit and revenue comparisons remain exploratory.

The direct men's-versus-women's campaign comparisons use a separate exploratory Holm family covering three outcomes.

## 4. Bootstrap inference

Revenue robustness is evaluated using 10,000 arm-stratified bootstrap iterations.

Customer-level outcomes are independently resampled within treatment arms. Multinomial sampling of unique observed values reproduces empirical resampling while improving computational efficiency.

The same control bootstrap distribution is reused across treatment-control comparisons to preserve shared-control dependence.

Individual 95% percentile intervals are calculated from bootstrap treatment effect distributions.

## 5. CUPED

Historical spending is used as a pre-treatment covariate.

Regression adjustment includes treatment indicators and a centred historical spending covariate with a common slope.

HC2 heteroskedasticity-robust standard errors are used.

Estimated variance reduction:

    1 - Adjusted variance / Unadjusted variance

The adjustment remains supplementary to the primary inference.

Weak correlations between historical spending and experimental outcomes explain the limited observed precision improvement.

## 6. Treatment heterogeneity

Conversion effects are estimated within six pre-treatment characteristics:

- Prior men's merchandise purchases.
- Prior women's merchandise purchases.
- New customer status.
- Historical purchasing channel.
- Historical spending category.
- Geographic classification.

Linear probability models include treatment indicators, category indicators and treatment-by-category interaction terms.

Joint Wald tests evaluate whether treatment effects differ across category levels. HC2 robust standard errors are used.

Holm correction is applied across the twelve planned exploratory interaction tests.

Individual subgroup intervals remain exploratory and are not simultaneous confidence intervals.

## 7. Sequential monitoring simulation

The simulation compares fixed-horizon testing, unadjusted peeking and Bonferroni-adjusted monitoring.

Parameters:

- 20,000 simulated experiments per scenario.
- Ten predetermined monitoring checkpoints.
- 21,306 maximum customers per arm.
- Control conversion probability of 0.9%.
- Null treatment conversion probability of 0.9%.
- Alternative treatment conversion probability of 1.2%.
- Two-sided significance level of 5%.

Cumulative binomial counts preserve dependence between monitoring checkpoints.

False-positive rates, rejection power, stopping sample sizes and Monte Carlo standard errors are estimated.

This is a single-comparison simulation, separate from the historical two-comparison primary hypothesis family.

## 8. Commercial modelling

Expected incremental contribution:

    N * (incremental revenue per customer * margin - contact cost)
    - fixed costs

Break-even variable cost per customer:

    Incremental revenue per customer * margin - fixed costs / N

Campaign ROI:

    Net incremental contribution / Total campaign costs

ROI is undefined when campaign costs equal zero.

Bootstrap revenue interval bounds are transformed using the same commercial assumptions to produce individual contribution intervals.

These intervals represent treatment effect uncertainty conditional on the scenario assumptions. They do not incorporate uncertainty in campaign costs, margins or external validity.

## 9. Reproducibility

The pipeline uses configuration files, reusable analytical modules and deterministic random seeds.

Unit tests validate individual calculations. Isolated integration tests verify source preparation, analytical outputs and historical regression benchmarks.

The cloud entry point initialises the pipeline before launching the dashboard.

GitHub Actions is configured to execute the test suite on Linux and macOS.
