
#------------------------------------------------------------------------------
# Experiment treatment effect estimation and statistical tests
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd

from scipy.stats import t, ttest_ind

from statsmodels.stats.proportion import (
    proportions_ztest,
    confint_proportions_2indep
)
from statsmodels.stats.multitest import multipletests


#------------------------------------------------------------------------------
# Validate input samples
#------------------------------------------------------------------------------
def _validate_samples(control, treatment):
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)

    if control.ndim != 1 or treatment.ndim != 1:
        raise ValueError("Samples must be one-dimensional")

    if min(len(control), len(treatment)) < 2:
        raise ValueError("At least two observations per arm required")

    if not np.isfinite(control).all() or not np.isfinite(treatment).all():
        raise ValueError("Samples contain non-finite values")

    return control, treatment


#------------------------------------------------------------------------------
# Compare binary outcomes between treatment and control
#------------------------------------------------------------------------------
def compare_proportions(control, treatment, alpha=0.05):
    control, treatment = _validate_samples(control, treatment)

    if not np.isin(control, [0, 1]).all() or not np.isin(treatment, [0, 1]).all():
        raise ValueError("Outcomes must be binary")

    n_control, n_treatment = len(control), len(treatment)
    x_control, x_treatment = int(control.sum()), int(treatment.sum())

    control_rate = x_control / n_control
    treatment_rate = x_treatment / n_treatment

    absolute_effect = treatment_rate - control_rate
    relative_effect = (
        absolute_effect / control_rate
        if control_rate > 0 else np.nan
    )

    # Two-sided pooled proportion test
    pooled_rate = (x_control + x_treatment) / (n_control + n_treatment)

    if pooled_rate in [0, 1]:
        statistic, pvalue = 0.0, 1.0
    else:
        statistic, pvalue = proportions_ztest(
            count=[x_treatment, x_control],
            nobs=[n_treatment, n_control],
            alternative="two-sided"
        )

    # Newcombe interval for treatment minus control
    ci_lower, ci_upper = confint_proportions_2indep(
        count1=x_treatment,
        nobs1=n_treatment,
        count2=x_control,
        nobs2=n_control,
        method="newcomb",
        compare="diff",
        alpha=alpha
    )

    return {
        "n_control": n_control,
        "n_treatment": n_treatment,
        "control_mean": control_rate,
        "treatment_mean": treatment_rate,
        "absolute_effect": absolute_effect,
        "relative_effect": relative_effect,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "statistic": statistic,
        "p_value": pvalue,
        "test_method": "two_proportion_z_test",
        "ci_method": "newcombe"
    }


#------------------------------------------------------------------------------
# Compare continuous outcomes using Welch's t-test
#------------------------------------------------------------------------------
def compare_means(control, treatment, alpha=0.05):
    control, treatment = _validate_samples(control, treatment)

    n_control, n_treatment = len(control), len(treatment)

    control_mean = control.mean()
    treatment_mean = treatment.mean()

    absolute_effect = treatment_mean - control_mean
    relative_effect = (
        absolute_effect / control_mean
        if control_mean > 0 else np.nan
    )

    # Welch standard error and degrees of freedom
    v_control = control.var(ddof=1) / n_control
    v_treatment = treatment.var(ddof=1) / n_treatment

    standard_error = np.sqrt(v_control + v_treatment)

    if standard_error == 0:
        raise ValueError("Welch inference requires non-zero variance")

    degrees_freedom = (
        (v_control + v_treatment) ** 2 /
        (
            v_control ** 2 / (n_control - 1) +
            v_treatment ** 2 / (n_treatment - 1)
        )
    )

    critical_value = t.ppf(1 - alpha / 2, degrees_freedom)

    ci_lower = absolute_effect - critical_value * standard_error
    ci_upper = absolute_effect + critical_value * standard_error

    statistic, pvalue = ttest_ind(
        treatment, control, equal_var=False
    )

    return {
        "n_control": n_control,
        "n_treatment": n_treatment,
        "control_mean": control_mean,
        "treatment_mean": treatment_mean,
        "absolute_effect": absolute_effect,
        "relative_effect": relative_effect,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "statistic": statistic,
        "p_value": pvalue,
        "test_method": "welch_t_test",
        "ci_method": "welch"
    }


#------------------------------------------------------------------------------
# Build experiment results across treatments and outcomes
#------------------------------------------------------------------------------
def build_experiment_results(df, control_arm, treatment_arms,
                             primary_metric="conversion", alpha=0.05,
                             multiple_testing_method="holm"):

    control = df.loc[df["segment"].eq(control_arm)]
    metric_methods = {
        "conversion": compare_proportions,
        "visit": compare_proportions,
        "spend": compare_means
    }

    if primary_metric not in metric_methods:
        raise ValueError("Unknown primary metric")

    rows = []

    for arm in treatment_arms:
        treatment = df.loc[df["segment"].eq(arm)]

        for metric, compare_func in metric_methods.items():
            result = compare_func(
                control[metric], treatment[metric], alpha=alpha
            )

            rows.append({
                "treatment": arm,
                "control": control_arm,
                "metric": metric,
                "metric_role": (
                    "primary" if metric == primary_metric
                    else "secondary"
                ),
                **result
            })

    results = pd.DataFrame(rows)

    # Adjust only the pre-specified primary comparisons
    primary_mask = results["metric_role"].eq("primary")

    reject, adjusted_p, _, _ = multipletests(
        results.loc[primary_mask, "p_value"],
        alpha=alpha,
        method=multiple_testing_method
    )

    results["adjusted_p_value"] = np.nan

    results["reject_null_adjusted"] = pd.Series(
        pd.NA, index=results.index, dtype="boolean"
    )

    results.loc[primary_mask, "adjusted_p_value"] = adjusted_p
    results.loc[primary_mask, "reject_null_adjusted"] = reject

    results["significant_unadjusted"] = results["p_value"].lt(alpha)

    return results
