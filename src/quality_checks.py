
#------------------------------------------------------------------------------
# Experiment data validation and covariate balance
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd

NUMERIC_COLS = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_COLS = ["zip_code", "channel", "history_segment"]


def validate_experiment(df, arms, expected_rows=64000):
    required_cols = (
        NUMERIC_COLS + CATEGORICAL_COLS +
        ["record_id", "segment", "visit", "conversion", "spend"]
    )

    missing_cols = sorted(set(required_cols) - set(df.columns))

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    if len(df) != expected_rows:
        raise ValueError(f"Unexpected row count: {len(df)}")

    if df[required_cols].isna().any().any():
        raise ValueError("Missing required values")

    if df["record_id"].duplicated().any():
        raise ValueError("Duplicate record identifiers")

    if set(df["segment"].unique()) != set(arms):
        raise ValueError("Unexpected treatment groups")

    return True


#------------------------------------------------------------------------------
# Calculate standardised mean difference
#------------------------------------------------------------------------------
def calculate_smd(control, treatment):
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)

    if min(len(control), len(treatment)) < 2:
        raise ValueError("At least two observations per arm are required")

    if not np.isfinite(control).all() or not np.isfinite(treatment).all():
        raise ValueError("Covariates must contain finite values")

    mean_diff = treatment.mean() - control.mean()

    pooled_sd = np.sqrt(
        (control.var(ddof=1) + treatment.var(ddof=1)) / 2
    )

    if pooled_sd == 0:
        return 0.0 if mean_diff == 0 else np.nan

    return mean_diff / pooled_sd


#------------------------------------------------------------------------------
# Build independent Python covariate balance results
#------------------------------------------------------------------------------
def build_covariate_balance(df, control_arm, treatment_arms):
    control = df.loc[df["segment"].eq(control_arm)]
    rows = []

    for arm in treatment_arms:
        treatment = df.loc[df["segment"].eq(arm)]

        # Numeric and binary covariates
        for col in NUMERIC_COLS:
            rows.append({
                "treatment": arm,
                "feature": col,
                "category_level": "",
                "smd": calculate_smd(control[col], treatment[col])
            })

        # Compare the proportion belonging to each category
        for col in CATEGORICAL_COLS:
            for level in sorted(df[col].dropna().unique()):
                control_values = control[col].eq(level).astype(int)
                treatment_values = treatment[col].eq(level).astype(int)

                rows.append({
                    "treatment": arm,
                    "feature": col,
                    "category_level": level,
                    "smd": calculate_smd(control_values, treatment_values)
                })

    result = pd.DataFrame(rows)
    result["abs_smd"] = result["smd"].abs()

    return result.sort_values("abs_smd", ascending=False).reset_index(drop=True)
