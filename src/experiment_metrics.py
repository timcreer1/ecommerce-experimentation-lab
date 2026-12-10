#------------------------------------------------------------------------------
# Treatment-level descriptive metrics
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd


def build_treatment_metrics(df):
    result = (
        df.groupby("segment", as_index=False)
        .agg(
            n_customers=("record_id", "size"),
            n_visits=("visit", "sum"),
            n_conversions=("conversion", "sum"),
            total_revenue=("spend", "sum"),
            revenue_per_customer=("spend", "mean"),
            spend_std=("spend", "std")
        )
        .rename(columns={"segment": "treatment"})
    )

    result["visit_rate"] = (
        result["n_visits"] / result["n_customers"]
    )
    result["conversion_rate"] = (
        result["n_conversions"] / result["n_customers"]
    )
    result["revenue_per_purchaser"] = (
        result["total_revenue"] /
        result["n_conversions"].replace(0, np.nan)
    )

    return result.sort_values("treatment").reset_index(drop=True)