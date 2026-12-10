
#------------------------------------------------------------------------------
# Heterogeneous treatment effects and interaction testing
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from src.statistical_tests import compare_proportions


SEGMENT_COLS = [
    "mens", "womens", "newbie",
    "channel", "history_segment", "zip_code"
]


#------------------------------------------------------------------------------
# Estimate treatment effects within customer segments
#------------------------------------------------------------------------------
def segment_effects(df, control_arm, treatment_arms,
                    features=SEGMENT_COLS, outcome="conversion",
                    alpha=0.05):

    rows = []

    for feature in features:
        for level in sorted(df[feature].unique()):

            subset = df.loc[df[feature].eq(level)]
            control = subset.loc[
                subset["segment"].eq(control_arm), outcome
            ]

            for arm in treatment_arms:
                treatment = subset.loc[
                    subset["segment"].eq(arm), outcome
                ]

                if min(len(control), len(treatment)) < 2:
                    raise ValueError(
                        f"Insufficient observations: {feature}, {level}, {arm}"
                    )

                result = compare_proportions(
                    control, treatment, alpha=alpha
                )

                rows.append({
                    "feature": feature,
                    "category_level": str(level),
                    "treatment": arm,
                    "control_conversions": int(control.sum()),
                    "treatment_conversions": int(treatment.sum()),
                    **result
                })

    return pd.DataFrame(rows)


#------------------------------------------------------------------------------
# Test whether treatment effects differ across feature levels
#------------------------------------------------------------------------------
def interaction_test(df, control_arm, treatment_arm,
                     feature, outcome="conversion"):

    subset = df.loc[
        df["segment"].isin([control_arm, treatment_arm])
    ].copy().reset_index(drop=True)

    y = subset[outcome].to_numpy(dtype=float)
    t = subset["segment"].eq(treatment_arm).to_numpy(dtype=float)

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Outcome must be binary")

    if subset[feature].isna().any():
        raise ValueError("Missing segment values")

    categories = pd.get_dummies(
        subset[feature].astype(str),
        drop_first=True, dtype=float
    ).to_numpy()

    k = categories.shape[1]

    if k == 0:
        raise ValueError("Feature must have multiple categories")

    # Main effects and treatment-by-category interactions
    design = np.column_stack([
        np.ones(len(subset)),
        t,
        categories,
        categories * t[:, None]
    ])

    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Interaction design matrix is rank deficient")

    model = sm.OLS(y, design).fit(cov_type="HC2")

    # Joint Wald test of all interaction coefficients
    coefficients = np.asarray(model.params)[-k:]
    covariance = np.asarray(model.cov_params())[-k:, -k:]

    if (
        not np.isfinite(covariance).all()
        or np.linalg.matrix_rank(covariance) < k
    ):
        statistic, pvalue = np.nan, np.nan
    else:
        statistic = float(
            coefficients @ np.linalg.solve(covariance, coefficients)
        )

        pvalue = chi2.sf(statistic, df=k)

    return {
        "feature": feature,
        "treatment": treatment_arm,
        "n_customers": len(subset),
        "n_categories": k + 1,
        "degrees_freedom": k,
        "wald_statistic": statistic,
        "p_value": pvalue
    }


#------------------------------------------------------------------------------
# Evaluate interactions and adjust for multiple comparisons
#------------------------------------------------------------------------------
def build_interaction_results(df, control_arm, treatment_arms,
                              features=SEGMENT_COLS,
                              outcome="conversion", alpha=0.05):

    rows = [
        interaction_test(
            df, control_arm, arm, feature, outcome
        )
        for feature in features
        for arm in treatment_arms
    ]

    results = pd.DataFrame(rows)

    # Retain undefined tests in the planned comparison family
    valid = results["p_value"].notna()

    reject, adjusted_p, _, _ = multipletests(
        results["p_value"].fillna(1.0),
        alpha=alpha, method="holm"
    )

    results["adjusted_p_value"] = np.where(
        valid, adjusted_p, np.nan
    )

    results["reject_null_adjusted"] = pd.Series(
        reject, dtype="boolean"
    )

    results.loc[~valid, "reject_null_adjusted"] = pd.NA

    return results.sort_values(
        "adjusted_p_value"
    ).reset_index(drop=True)
