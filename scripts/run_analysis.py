
#------------------------------------------------------------------------------
# End-to-end experiment analysis pipeline
#------------------------------------------------------------------------------
import argparse
import logging
import platform
import time

from datetime import datetime, timezone
from itertools import product

import duckdb
import numpy as np
import pandas as pd

from src.pipeline_utils import (
    SQL_DIR, TABLE_DIR, load_config, save_table,
    save_json, configure_logging
)
from statsmodels.stats.multitest import multipletests

from scripts.prepare_data import prepare_data

from src.pipeline_utils import (
    SQL_DIR, load_config, save_table,
    save_json, configure_logging
)

from src.quality_checks import build_covariate_balance
from src.experiment_metrics import build_treatment_metrics

from src.statistical_tests import (
    build_experiment_results, compare_proportions, compare_means
)

from src.bootstrap import bootstrap_means, summarise_bootstrap
from src.cuped import analyse_cuped

from src.segment_analysis import (
    segment_effects, build_interaction_results
)

from src.sequential_simulation import simulate_monitoring
from src.commercial_analysis import campaign_impact


#------------------------------------------------------------------------------
# SQL aggregation and independent reconciliation
#------------------------------------------------------------------------------
def run_sql_analysis(df, control, treatments):

    with duckdb.connect() as con:

        con.register("experiment", df)

        allocation_df = con.execute(
            (SQL_DIR / "treatment_summary.sql").read_text()
        ).df()

        balance_df = con.execute(
            (SQL_DIR / "covariate_balance.sql").read_text(),
            [control]
        ).df()

        metrics_df = con.execute(
            (SQL_DIR / "experiment_metrics.sql").read_text()
        ).df()

    assert allocation_df["n_records"].sum() == len(df)
    assert allocation_df["duplicate_record_ids"].eq(0).all()

    # Reconcile SQL and Python balance calculations
    python_balance = build_covariate_balance(
        df, control, treatments
    )

    keys = ["treatment", "feature", "category_level"]

    check_df = balance_df.merge(
        python_balance[keys + ["smd"]],
        on=keys, how="outer",
        suffixes=("_sql", "_python"),
        validate="one_to_one", indicator=True
    )

    assert check_df["_merge"].eq("both").all()

    np.testing.assert_allclose(
        check_df["smd_sql"], check_df["smd_python"],
        rtol=1e-8, atol=1e-10, equal_nan=True
    )

    # Reconcile descriptive metrics
    python_metrics = build_treatment_metrics(df)

    pd.testing.assert_frame_equal(
        metrics_df.sort_values("treatment").reset_index(drop=True),
        python_metrics[metrics_df.columns]
        .sort_values("treatment").reset_index(drop=True),
        check_dtype=False, rtol=1e-8, atol=1e-10
    )

    save_table(allocation_df, "treatment_summary.csv")
    save_table(balance_df, "covariate_balance.csv")
    save_table(metrics_df, "experiment_metrics.csv")

    logging.info("SQL and Python reconciliation passed")

    return metrics_df


#------------------------------------------------------------------------------
# Bootstrap and CUPED robustness analysis
#------------------------------------------------------------------------------
def run_robustness(df, config):

    control = config["control"]
    treatments = config["treatments"]
    arms = [control] + treatments

    alpha = config["alpha"]
    seed = config["random_state"]

    spend = {
        arm: df.loc[df["segment"].eq(arm), "spend"].to_numpy()
        for arm in arms
    }

    seeds = np.random.SeedSequence(seed).spawn(len(arms))

    samples = {
        arm: bootstrap_means(
            spend[arm],
            config["bootstrap_iterations"],
            random_state=arm_seed
        )
        for arm, arm_seed in zip(arms, seeds)
    }

    bootstrap_df = pd.DataFrame([
        {
            "treatment": arm,
            **summarise_bootstrap(
                spend[control], spend[arm],
                samples[control], samples[arm],
                alpha=alpha
            )
        }
        for arm in treatments
    ])

    cuped_df = pd.concat([
        analyse_cuped(
            df, control, treatments,
            outcome=outcome, covariate="history",
            alpha=alpha
        )
        for outcome in ["spend", "conversion", "visit"]
    ], ignore_index=True)

    cuped_df["variance_reduction_pct"] = (
        cuped_df["variance_reduction"] * 100
    )

    cuped_df["standard_error_reduction_pct"] = (
        1 - cuped_df["adjusted_se"] / cuped_df["raw_se"]
    ) * 100

    cuped_df["effect_difference"] = (
        cuped_df["adjusted_effect"] - cuped_df["raw_effect"]
    )

    save_table(bootstrap_df, "bootstrap_revenue_results.csv")
    save_table(cuped_df, "cuped_results.csv")

    return bootstrap_df


#------------------------------------------------------------------------------
# Customer heterogeneity and sequential simulation
#------------------------------------------------------------------------------
def run_advanced_analysis(df, config):

    control = config["control"]
    treatments = config["treatments"]
    alpha = config["alpha"]

    segment_df = segment_effects(
        df, control, treatments, alpha=alpha
    )

    interaction_df = build_interaction_results(
        df, control, treatments, alpha=alpha
    )

    for source, target in [
        ("absolute_effect", "absolute_uplift_pp"),
        ("relative_effect", "relative_uplift_pct"),
        ("ci_lower", "ci_lower_pp"),
        ("ci_upper", "ci_upper_pp")
    ]:
        segment_df[target] = segment_df[source] * 100

    save_table(segment_df, "segment_treatment_effects.csv")
    save_table(interaction_df, "interaction_test_results.csv")

    baseline = config["planning_baseline_conversion"]
    mde = config["planning_absolute_mde"]

    scenarios = {
        "Null effect": baseline,
        "Positive effect": baseline + mde
    }

    simulation_results = []

    # Preserve the original notebook simulation design
    for i, (scenario, treatment_rate) in enumerate(scenarios.items()):

        result = simulate_monitoring(
            n_per_arm=int(df["segment"].eq(control).sum()),
            n_looks=10,
            n_simulations=20000,
            baseline_rate=baseline,
            treatment_rate=treatment_rate,
            alpha=alpha,
            random_state=config["random_state"] + i
        )

        result["scenario"] = scenario
        simulation_results.append(result)

    simulation_df = pd.concat(
        simulation_results, ignore_index=True
    )

    simulation_df["rejection_rate_pct"] = (
        simulation_df["rejection_rate"] * 100
    )

    simulation_df["early_stop_rate_pct"] = (
        simulation_df["early_stop_rate"] * 100
    )

    save_table(
        simulation_df, "sequential_simulation_results.csv"
    )


#------------------------------------------------------------------------------
# Direct campaign comparison
#------------------------------------------------------------------------------
def run_direct_comparison(df, alpha):

    reference = "Womens E-Mail"
    comparison = "Mens E-Mail"

    methods = {
        "conversion": compare_proportions,
        "visit": compare_proportions,
        "spend": compare_means
    }

    rows = []

    for metric, method in methods.items():

        result = method(
            df.loc[df["segment"].eq(reference), metric],
            df.loc[df["segment"].eq(comparison), metric],
            alpha=alpha
        )

        rows.append({
            "reference": reference,
            "comparison": comparison,
            "metric": metric,
            **result
        })

    result_df = pd.DataFrame(rows)

    reject, adjusted_p, _, _ = multipletests(
        result_df["p_value"], alpha=alpha, method="holm"
    )

    result_df["adjusted_p_value"] = adjusted_p
    result_df["reject_null_adjusted"] = reject

    save_table(result_df, "direct_campaign_comparison.csv")


#------------------------------------------------------------------------------
# Commercial contribution and scenario analysis
#------------------------------------------------------------------------------
def run_commercial_analysis(bootstrap_df, results_df):

    config = load_config("commercial_scenarios.json")

    grid = product(
        config["contribution_margins"],
        config["campaign_costs_per_customer"]
    )

    grid = list(grid)

    rows = [
        {
            "treatment": row["treatment"],
            **campaign_impact(
                row["absolute_effect"],
                row["ci_lower"],
                row["ci_upper"],
                config["audience_size"],
                margin, cost,
                config["fixed_campaign_cost"]
            )
        }
        for _, row in bootstrap_df.iterrows()
        for margin, cost in grid
    ]

    commercial_df = pd.DataFrame(rows)

    commercial_df["decision_status"] = np.select(
        [
            commercial_df["contribution_ci_lower"].gt(0),
            commercial_df["contribution_ci_upper"].lt(0)
        ],
        [
            "Positive contribution supported",
            "Negative contribution supported"
        ],
        default="Uncertain contribution"
    )

    base = config["base_case"]

    base_case_df = commercial_df.loc[
        np.isclose(
            commercial_df["contribution_margin"],
            base["contribution_margin"]
        ) &
        np.isclose(
            commercial_df["cost_per_customer"],
            base["cost_per_customer"]
        )
    ].copy()

    conversion_df = results_df.loc[
        results_df["metric"].eq("conversion"),
        ["treatment", "absolute_effect"]
    ]

    base_case_df = base_case_df.merge(
        conversion_df, on="treatment", validate="one_to_one"
    )

    base_case_df["incremental_purchasers"] = (
        base_case_df["absolute_effect"] * config["audience_size"]
    )

    base_case_df["campaign_roi_pct"] = (
        base_case_df["campaign_roi"] * 100
    )

    decision_df = (
        commercial_df.groupby(["treatment", "decision_status"])
        .size().reset_index(name="n_scenarios")
    )

    save_table(commercial_df, "campaign_scenarios.csv")
    save_table(base_case_df, "commercial_base_case.csv")
    save_table(decision_df, "commercial_decision_summary.csv")


#------------------------------------------------------------------------------
# Execute the complete analytical pipeline
#------------------------------------------------------------------------------
def run_pipeline(download=False):

    start = time.perf_counter()

    # Remove stale success metadata from previous runs
    (TABLE_DIR / "pipeline_run.json").unlink(missing_ok=True)

    config = load_config("experiment.json")

    control = config["control"]
    treatments = config["treatments"]

    logging.info("Starting experiment analysis")

    df = prepare_data(download=download)

    run_sql_analysis(df, control, treatments)

    results_df = build_experiment_results(
        df, control, treatments,
        primary_metric=config["primary_metric"],
        alpha=config["alpha"],
        multiple_testing_method=config["multiple_testing_method"]
    )

    save_table(results_df, "experiment_results.csv")

    bootstrap_df = run_robustness(df, config)

    run_advanced_analysis(df, config)

    run_direct_comparison(df, config["alpha"])

    run_commercial_analysis(bootstrap_df, results_df)

    duration = time.perf_counter() - start

    save_json({
        "status": "success",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "customer_records": len(df),
        "random_state": config["random_state"],
        "duration_seconds": round(duration, 3)
    }, "pipeline_run.json")

    logging.info("Pipeline completed in %.2f seconds", duration)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--download", action="store_true",
        help="Download dataset if missing"
    )

    args = parser.parse_args()

    configure_logging()
    run_pipeline(download=args.download)
