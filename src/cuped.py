
#------------------------------------------------------------------------------
# CUPED regression adjustment and variance reduction
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd
import statsmodels.api as sm


def analyse_cuped(df, control_arm, treatment_arms,
                  outcome="spend", covariate="history",
                  alpha=0.05):

    arms = [control_arm] + list(treatment_arms)

    if set(df["segment"].unique()) != set(arms):
        raise ValueError("Unexpected treatment groups")

    y = df[outcome].to_numpy(dtype=float)
    x = df[covariate].to_numpy(dtype=float)

    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Outcome and covariate must be finite")

    # Centre historical spend around its overall mean
    design = pd.DataFrame({
        "const": np.ones(len(df)),
        "covariate": x - x.mean()
    })

    for i, arm in enumerate(treatment_arms):
        design[f"treatment_{i}"] = (
            df["segment"].eq(arm).to_numpy(dtype=float)
        )

    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("CUPED design matrix is rank deficient")

    # Estimate common covariate coefficient and treatment effects
    model = sm.OLS(y, design).fit(cov_type="HC2")
    intervals = model.conf_int(alpha=alpha)

    theta = model.params["covariate"]
    adjusted_y = y - theta * (x - x.mean())

    control_mask = df["segment"].eq(control_arm).to_numpy()
    control_y = y[control_mask]

    rows = []

    for i, arm in enumerate(treatment_arms):
        treatment_mask = df["segment"].eq(arm).to_numpy()
        treatment_y = y[treatment_mask]

        parameter = f"treatment_{i}"

        # Unadjusted Welch standard error
        raw_se = np.sqrt(
            control_y.var(ddof=1) / len(control_y) +
            treatment_y.var(ddof=1) / len(treatment_y)
        )

        adjusted_se = model.bse[parameter]

        variance_reduction = (
            1 - adjusted_se ** 2 / raw_se ** 2
            if raw_se > 0 else np.nan
        )

        rows.append({
            "treatment": arm,
            "outcome": outcome,
            "covariate": covariate,
            "theta": theta,
            "raw_effect": treatment_y.mean() - control_y.mean(),
            "adjusted_effect": model.params[parameter],
            "raw_se": raw_se,
            "adjusted_se": adjusted_se,
            "variance_reduction": variance_reduction,
            "ci_lower": intervals.loc[parameter, 0],
            "ci_upper": intervals.loc[parameter, 1],
            "p_value": model.pvalues[parameter],
            "adjusted_control_mean": adjusted_y[control_mask].mean(),
            "adjusted_treatment_mean": adjusted_y[treatment_mask].mean()
        })

    return pd.DataFrame(rows)
