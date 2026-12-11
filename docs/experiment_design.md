# Experiment design

## 1. Objective

Estimate the incremental impact of men's and women's email marketing campaigns relative to a no-email control.

## 2. Experimental structure

| Design element | Specification |
|---|---|
| Randomisation unit | Customer, as described by the source experiment |
| Treatment assignment | segment |
| Control | No E-Mail |
| Treatment A | Mens E-Mail |
| Treatment B | Womens E-Mail |
| Expected allocation | 1:1:1 |
| Outcome window | 14 days |
| Analysis population | Intent-to-treat |

All assigned customer records are retained, irrespective of subsequent engagement or purchasing behaviour.

Original customer identifiers and exposure logs are unavailable, preventing independent verification of customer-level assignment uniqueness or delivery compliance.

## 3. Hypotheses

For each treatment-control comparison:

H0: The difference in purchase conversion probability equals zero.

H1: The difference in purchase conversion probability differs from zero.

The primary hypothesis family contains two treatment-control comparisons.

## 4. Outcome definitions

| Outcome | Definition | Role |
|---|---|---|
| Conversion | Proportion of assigned customers making a purchase | Primary |
| Visit | Proportion of assigned customers visiting the website | Secondary |
| Revenue/customer | Mean spending per assigned customer, including zero spend | Secondary |

Revenue per purchaser is descriptive because conditioning on purchasing selects a post-treatment population.

Secondary outcomes and direct campaign comparisons are exploratory.

## 5. Statistical planning

| Parameter | Value |
|---|---:|
| Hypothetical baseline conversion | 0.9% |
| Absolute minimum detectable effect | 0.3 percentage points |
| Relative minimum detectable effect | 33.3% |
| Target power | 80% |
| Family-wise significance level | 5% |
| Primary correction method | Holm |
| Planning correction | Bonferroni |

The planning calculation requires approximately 21,834 customers per arm.

These assumptions illustrate experimental planning and were reconstructed retrospectively. They are not the original experiment's documented planning parameters or verified commercial thresholds.

## 6. Experiment validity

The analysis evaluates:

- Source checksum and schema integrity.
- Missing values and technical record identifier uniqueness.
- Outcome consistency.
- Sample ratio mismatch at a 0.001 threshold.
- Measured pre-treatment covariate balance using absolute SMDs.
- Independent SQL and Python reconciliation.

An absolute SMD of 0.10 is used as a practical investigation threshold, not a formal significance test.

## 7. Monitoring

Fixed-horizon testing is the default analytical approach.

A separate sequential simulation demonstrates repeated-testing risks under hypothetical customer arrivals. It does not reconstruct the historical experiment timeline.

## 8. Retrospective design disclosure

This analysis plan was developed for an existing public dataset. It was not preregistered before data collection.

Primary and exploratory classifications describe the project's analysis framework and should not be interpreted as evidence of original preregistration.
