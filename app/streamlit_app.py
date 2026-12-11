
#------------------------------------------------------------------------------
# Ecommerce Experimentation Lab - Decision Support Application
#------------------------------------------------------------------------------
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.commercial_analysis import campaign_impact

TABLE_DIR = PROJECT_DIR / "outputs/tables"
CONFIG_DIR = PROJECT_DIR / "config"

ARM_LABELS = {
    "No E-Mail": "Control",
    "Mens E-Mail": "Men's email",
    "Womens E-Mail": "Women's email"
}

COLOURS = {
    "Control": "#94A3B8",
    "Men's email": "#2563EB",
    "Women's email": "#0D9488"
}

PAGES = [
    "Executive overview",
    "Experiment health",
    "Statistical inference",
    "Advanced experimentation",
    "Commercial simulator"
]

st.set_page_config(
    page_title="Ecommerce Experimentation Lab",
    page_icon="📊",
    layout="wide"
)


#------------------------------------------------------------------------------
# Load pipeline outputs
#------------------------------------------------------------------------------
def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_table(filename):
    return pd.read_csv(TABLE_DIR / filename)


def label_treatments(df):
    result = df.copy()
    result["treatment"] = result["treatment"].replace(ARM_LABELS)
    return result


def show_table(df):
    st.dataframe(df, hide_index=True, width="stretch")


def show_chart(fig):
    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=20),
        legend_title_text=""
    )
    st.plotly_chart(fig, width="stretch")


#------------------------------------------------------------------------------
# Validate available analytical outputs
#------------------------------------------------------------------------------
try:
    metadata = load_json(TABLE_DIR / "pipeline_run.json")

    if metadata.get("status") != "success":
        raise ValueError("Pipeline execution was not successful")

    config = load_json(CONFIG_DIR / "experiment.json")
    commercial_config = load_json(CONFIG_DIR / "commercial_scenarios.json")
    quality = load_json(TABLE_DIR / "data_quality.json")

    metrics = load_table("experiment_metrics.csv")
    results = load_table("experiment_results.csv")
    allocation = load_table("treatment_summary.csv")
    balance = load_table("covariate_balance.csv")
    bootstrap = load_table("bootstrap_revenue_results.csv")
    cuped = load_table("cuped_results.csv")
    segments = load_table("segment_treatment_effects.csv")
    interactions = load_table("interaction_test_results.csv")
    sequential = load_table("sequential_simulation_results.csv")
    direct = load_table("direct_campaign_comparison.csv")
    scenarios = load_table("campaign_scenarios.csv")
    base_case = load_table("commercial_base_case.csv")
    decisions = load_table("commercial_decision_summary.csv")

except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
    st.error(f"Analytical outputs unavailable: {exc}")
    st.code("python -m scripts.run_analysis --download")
    st.stop()

CONTROL = config["control"]
TREATMENTS = config["treatments"]
ALPHA = config["alpha"]

PRIMARY_METRIC = config["primary_metric"]

primary = results.loc[
    results["metric"].eq(PRIMARY_METRIC)
].copy()


#------------------------------------------------------------------------------
# Shared treatment effect visualisation
#------------------------------------------------------------------------------
def effect_chart(df, scale, axis_label, title):

    plot_df = label_treatments(df)

    plot_df["effect"] = plot_df["absolute_effect"] * scale

    plot_df["lower_error"] = (
        plot_df["absolute_effect"] - plot_df["ci_lower"]
    ) * scale

    plot_df["upper_error"] = (
        plot_df["ci_upper"] - plot_df["absolute_effect"]
    ) * scale

    fig = px.scatter(
        plot_df,
        x="effect",
        y="treatment",
        color="treatment",
        error_x="upper_error",
        error_x_minus="lower_error",
        color_discrete_map=COLOURS,
        title=title,
        labels={"effect": axis_label, "treatment": "Campaign"}
    )

    fig.add_vline(x=0, line_dash="dash", line_color="grey")

    fig.update_traces(marker_size=11)

    fig.update_layout(
        height=320,
        showlegend=False
    )

    show_chart(fig)


#------------------------------------------------------------------------------
# Application navigation
#------------------------------------------------------------------------------
st.sidebar.title("Experimentation Lab")

page = st.sidebar.radio(
    "Analysis sections", PAGES, key="navigation"
)

st.sidebar.divider()

st.sidebar.caption("Dataset: Hillstrom email experiment")
st.sidebar.caption(f"Records: {metadata['customer_records']:,}")
st.sidebar.caption("Outcome window: 14 days")
st.sidebar.caption("Historical randomised experiment")

with st.sidebar.expander("Pipeline metadata"):
    st.json(metadata)

st.title(page)

st.caption(
    "Ecommerce experimentation, statistical inference "
    "and commercial decision support."
)


#------------------------------------------------------------------------------
# Page 1 - Executive overview
#------------------------------------------------------------------------------
if page == "Executive overview":

    best = primary.sort_values(
        "absolute_effect", ascending=False
    ).iloc[0]

    best_arm = best["treatment"]
    best_label = ARM_LABELS[best_arm]

    revenue = results.loc[
        results["metric"].eq("spend") &
        results["treatment"].eq(best_arm)
    ].iloc[0]

    commercial = base_case.loc[
        base_case["treatment"].eq(best_arm)
    ].iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customers analysed",
        f"{metadata['customer_records']:,}"
    )

    col2.metric(
        "Leading conversion uplift",
        f"{best['relative_effect']:.1%}",
        f"{best['absolute_effect'] * 100:+.3f} pp"
    )

    col3.metric(
        "Incremental revenue/customer",
        f"${revenue['absolute_effect']:.3f}"
    )

    col4.metric(
        "Base-case contribution",
        f"${commercial['net_contribution']:,.0f}"
    )

    st.subheader("Campaign performance")

    plot_df = label_treatments(metrics)
    plot_df["conversion_pct"] = plot_df["conversion_rate"] * 100
    plot_df["visit_pct"] = plot_df["visit_rate"] * 100

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            plot_df,
            x="treatment",
            y="conversion_pct",
            color="treatment",
            color_discrete_map=COLOURS,
            title="Purchase conversion rate",
            labels={"conversion_pct": "Conversion (%)"}
        )

        fig.update_layout(showlegend=False)
        show_chart(fig)

    with right:
        fig = px.bar(
            plot_df,
            x="treatment",
            y="revenue_per_customer",
            color="treatment",
            color_discrete_map=COLOURS,
            title="Revenue per assigned customer",
            labels={"revenue_per_customer": "Revenue ($)"}
        )

        fig.update_layout(showlegend=False)
        show_chart(fig)

    show_table(plot_df[[
        "treatment", "n_customers", "n_conversions",
        "conversion_pct", "visit_pct", "revenue_per_customer"
    ]].round(4))

    st.subheader("Commercial recommendation")

    if (
        bool(best["reject_null_adjusted"]) and
        commercial["contribution_ci_lower"] > 0
    ):
        st.success(
            f"Prioritise {best_label.lower()} for a further "
            "controlled evaluation, subject to verification "
            "of actual campaign economics."
        )
    else:
        st.warning(
            "Additional evidence is required before "
            "prioritising a campaign."
        )

    st.caption(
        "The commercial estimates are hypothetical scenarios, "
        "not observed historical profitability."
    )


#------------------------------------------------------------------------------
# Page 2 - Experiment health
#------------------------------------------------------------------------------
elif page == "Experiment health":

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Customer records", f"{quality['rows']:,}")

    col2.metric(
        "Missing values",
        quality["missing_values"]
    )

    col3.metric(
        "SRM p-value",
        f"{quality['srm_pvalue']:.4f}"
    )

    col4.metric(
        "Maximum absolute SMD",
        f"{balance['abs_smd'].max():.4f}"
    )

    if quality["srm_flag"]:
        st.error("Sample ratio mismatch detected.")
    else:
        st.success(
            "No sample ratio mismatch detected "
            "at the configured threshold."
        )

    st.subheader("Treatment allocation")

    plot_df = label_treatments(allocation)

    fig = px.bar(
        plot_df,
        x="treatment",
        y="n_records",
        color="treatment",
        color_discrete_map=COLOURS,
        labels={"n_records": "Customer records"}
    )

    fig.update_layout(showlegend=False)
    show_chart(fig)

    show_table(plot_df)

    st.subheader("Pre-treatment covariate balance")

    balance_plot = label_treatments(balance)

    levels = balance_plot["category_level"].fillna("")

    balance_plot["covariate"] = (
        balance_plot["feature"] +
        np.where(levels.eq(""), "", ": " + levels)
    )

    order = (
        balance_plot.groupby("covariate")["abs_smd"]
        .max().sort_values().index.tolist()
    )

    fig = px.scatter(
        balance_plot,
        x="abs_smd",
        y="covariate",
        color="treatment",
        color_discrete_map=COLOURS,
        category_orders={"covariate": order},
        labels={"abs_smd": "Absolute standardised mean difference"}
    )

    fig.add_vline(
        x=0.10, line_dash="dash", line_color="red"
    )

    fig.update_layout(height=620)
    show_chart(fig)

    flagged = balance.loc[
        balance["abs_smd"].ge(0.10) |
        balance["smd"].isna()
    ]

    if flagged.empty:
        st.success(
            "No measured covariates exceed the "
            "0.10 investigation threshold."
        )
    else:
        show_table(flagged)

    st.subheader("Data-quality limitations")

    duplicates = quality["outcome_checks"]["exact_duplicate_rows"]

    st.info(
        f"{duplicates:,} identical rows were retained. "
        "Original customer identifiers are unavailable, "
        "so these cannot be classified as duplicate customers."
    )

    st.caption(
        "SRM and covariate balance checks support, "
        "but do not independently prove, correct randomisation."
    )

    with st.expander("Full data-quality audit"):
        st.json(quality)


#------------------------------------------------------------------------------
# Page 3 - Statistical inference
#------------------------------------------------------------------------------
elif page == "Statistical inference":

    metric = st.selectbox(
        "Outcome",
        ["conversion", "visit", "spend"],
        format_func=lambda x: {
            "conversion": "Purchase conversion",
            "visit": "Website visits",
            "spend": "Revenue per customer"
        }[x]
    )

    selected = results.loc[
        results["metric"].eq(metric)
    ].copy()

    scale = 1 if metric == "spend" else 100

    axis_label = (
        "Incremental revenue ($)"
        if metric == "spend"
        else "Absolute treatment effect (pp)"
    )

    effect_chart(
        selected, scale, axis_label,
        "Treatment effects and individual 95% confidence intervals"
    )

    display_df = label_treatments(selected)

    display_df["effect"] = display_df["absolute_effect"] * scale
    display_df["lower_ci"] = display_df["ci_lower"] * scale
    display_df["upper_ci"] = display_df["ci_upper"] * scale

    display_df["relative_uplift_pct"] = (
        display_df["relative_effect"] * 100
    )

    show_table(display_df[[
        "treatment", "effect", "relative_uplift_pct",
        "lower_ci", "upper_ci", "p_value",
        "adjusted_p_value", "reject_null_adjusted"
    ]])

    if metric == PRIMARY_METRIC:
        st.info(
            "Primary significance decisions use Holm-adjusted "
            "p-values across both treatment-control comparisons."
        )
    else:
        st.info(
            "Secondary outcomes are exploratory. "
            "Their p-values are not adjusted."
        )

    st.caption(
        "Confidence intervals are individual intervals, "
        "not simultaneous family-wise intervals."
    )

    st.subheader("Direct campaign comparison")

    direct_selected = direct.loc[
        direct["metric"].eq(metric)
    ].copy()

    show_table(direct_selected[[
        "reference", "comparison", "absolute_effect",
        "ci_lower", "ci_upper", "p_value",
        "adjusted_p_value"
    ]])

    st.caption(
        "Direct campaign comparisons form a separate "
        "exploratory hypothesis family. Binary outcome effects "
        "in this table are expressed as proportions."
    )


#------------------------------------------------------------------------------
# Page 4 - Advanced experimentation
#------------------------------------------------------------------------------
elif page == "Advanced experimentation":

    tab1, tab2, tab3, tab4 = st.tabs([
        "Bootstrap",
        "CUPED",
        "Treatment heterogeneity",
        "Sequential testing"
    ])

    with tab1:

        st.subheader("Revenue robustness")

        welch_df = results.loc[
            results["metric"].eq("spend"),
            ["treatment", "absolute_effect", "ci_lower", "ci_upper"]
        ].copy()

        welch_df["method"] = "Welch"

        boot_df = bootstrap[[
            "treatment", "absolute_effect", "ci_lower", "ci_upper"
        ]].copy()

        boot_df["method"] = "Bootstrap"

        comparison_df = label_treatments(
            pd.concat([welch_df, boot_df], ignore_index=True)
        )

        comparison_df["lower_error"] = (
            comparison_df["absolute_effect"] -
            comparison_df["ci_lower"]
        )

        comparison_df["upper_error"] = (
            comparison_df["ci_upper"] -
            comparison_df["absolute_effect"]
        )

        comparison_df["comparison"] = (
            comparison_df["treatment"] + " - " +
            comparison_df["method"]
        )

        fig = px.scatter(
            comparison_df,
            x="absolute_effect",
            y="comparison",
            color="method",
            error_x="upper_error",
            error_x_minus="lower_error",
            labels={"absolute_effect": "Incremental revenue ($)"}
        )

        fig.add_vline(x=0, line_dash="dash")
        fig.update_traces(marker_size=9)

        show_chart(fig)
        show_table(comparison_df[[
            "treatment", "method", "absolute_effect",
            "ci_lower", "ci_upper"
        ]])

        st.caption(
            f"{config['bootstrap_iterations']:,} "
            "arm-stratified bootstrap iterations."
        )

    with tab2:

        st.subheader("CUPED variance reduction")

        plot_df = label_treatments(cuped)

        fig = px.bar(
            plot_df,
            x="outcome",
            y="variance_reduction_pct",
            color="treatment",
            barmode="group",
            color_discrete_map=COLOURS,
            labels={
                "variance_reduction_pct": "Variance reduction (%)"
            }
        )

        show_chart(fig)

        show_table(plot_df[[
            "treatment", "outcome",
            "raw_effect", "adjusted_effect",
            "raw_se", "adjusted_se",
            "variance_reduction_pct"
        ]])

        st.metric(
            "Maximum variance reduction",
            f"{cuped['variance_reduction_pct'].max():.3f}%"
        )

    with tab3:

        st.subheader("Customer-level treatment heterogeneity")

        feature = st.selectbox(
            "Customer characteristic",
            sorted(segments["feature"].unique())
        )

        selected = segments.loc[
            segments["feature"].eq(feature)
        ].copy()

        selected = label_treatments(selected)

        selected["lower_error"] = (
            selected["absolute_uplift_pp"] -
            selected["ci_lower_pp"]
        )

        selected["upper_error"] = (
            selected["ci_upper_pp"] -
            selected["absolute_uplift_pp"]
        )

        selected["category_level"] = (
            selected["category_level"].astype(str)
        )

        fig = px.scatter(
            selected,
            x="absolute_uplift_pp",
            y="category_level",
            color="treatment",
            error_x="upper_error",
            error_x_minus="lower_error",
            color_discrete_map=COLOURS,
            labels={"absolute_uplift_pp": "Conversion uplift (pp)"}
        )

        fig.add_vline(x=0, line_dash="dash")
        fig.update_traces(marker_size=9)
        show_chart(fig)

        show_table(selected[[
            "category_level", "treatment",
            "n_control", "n_treatment",
            "control_conversions", "treatment_conversions",
            "absolute_uplift_pp", "ci_lower_pp", "ci_upper_pp"
        ]])

        st.subheader("Formal interaction tests")

        interaction_plot = label_treatments(interactions)

        show_table(interaction_plot[[
            "feature", "treatment", "wald_statistic",
            "p_value", "adjusted_p_value",
            "reject_null_adjusted"
        ]])

        n_significant = int(
            interactions["reject_null_adjusted"].eq(True).sum()
        )

        st.metric(
            "Significant interactions after Holm correction",
            n_significant
        )

        st.caption(
            "Subgroup results are exploratory and do not "
            "establish a validated targeting policy."
        )

    with tab4:

        st.subheader("Sequential monitoring simulation")

        fig = px.bar(
            sequential,
            x="method",
            y="rejection_rate_pct",
            color="scenario",
            barmode="group",
            labels={"rejection_rate_pct": "Rejection rate (%)"}
        )

        show_chart(fig)

        show_table(sequential[[
            "scenario", "method",
            "rejection_rate_pct", "early_stop_rate_pct",
            "mean_n_per_arm", "n_simulations"
        ]])

        st.caption(
            "Under the null scenario, rejection rate represents "
            "false-positive risk. Under the positive scenario, "
            "it represents two-sided statistical power."
        )

        st.info(
            "These are simulated experiments, not a reconstruction "
            "of the historical Hillstrom experiment timeline."
        )


#------------------------------------------------------------------------------
# Page 5 - Commercial decision simulator
#------------------------------------------------------------------------------
elif page == "Commercial simulator":

    st.subheader("Campaign contribution calculator")

    controls, outputs = st.columns([1, 2])

    with controls:

        arm = st.selectbox(
            "Campaign", TREATMENTS,
            format_func=lambda x: ARM_LABELS[x],
            key="campaign"
        )

        audience = st.number_input(
            "Eligible customers",
            min_value=1000, max_value=10000000,
            value=int(commercial_config["audience_size"]),
            step=1000, key="audience"
        )

        margin_pct = st.slider(
            "Contribution margin (%)",
            min_value=0, max_value=100,
            value=int(
                commercial_config["base_case"]["contribution_margin"] * 100
            ),
            key="margin"
        )

        cost = st.number_input(
            "Campaign cost per customer ($)",
            min_value=0.0, max_value=10.0,
            value=float(
                commercial_config["base_case"]["cost_per_customer"]
            ),
            step=0.01, key="cost"
        )

        fixed_cost = st.number_input(
            "Fixed campaign costs ($)",
            min_value=0.0, max_value=1000000.0,
            value=float(commercial_config["fixed_campaign_cost"]),
            step=100.0, key="fixed_cost"
        )

    revenue = bootstrap.loc[
        bootstrap["treatment"].eq(arm)
    ].iloc[0]

    conversion = primary.loc[
        primary["treatment"].eq(arm)
    ].iloc[0]

    impact = campaign_impact(
        revenue_effect=revenue["absolute_effect"],
        ci_lower=revenue["ci_lower"],
        ci_upper=revenue["ci_upper"],
        n_customers=audience,
        contribution_margin=margin_pct / 100,
        cost_per_customer=cost,
        fixed_cost=fixed_cost
    )

    with outputs:

        col1, col2 = st.columns(2)

        col1.metric(
            "Incremental revenue",
            f"${impact['incremental_revenue']:,.0f}"
        )

        col2.metric(
            "Net contribution",
            f"${impact['net_contribution']:,.0f}"
        )

        col3, col4 = st.columns(2)

        col3.metric(
            "Incremental purchasers",
            f"{conversion['absolute_effect'] * audience:,.0f}"
        )

        roi = impact["campaign_roi"]

        col4.metric(
            "Campaign ROI",
            f"{roi:.1%}" if np.isfinite(roi) else "Undefined"
        )

        st.metric(
            "Break-even cost/customer",
            f"${impact['break_even_cost_per_customer']:.3f}"
        )

        st.write(
            "Contribution interval: "
            f"${impact['contribution_ci_lower']:,.0f} to "
            f"${impact['contribution_ci_upper']:,.0f}"
        )

        if impact["contribution_ci_lower"] > 0:
            st.success("Positive contribution supported.")
        elif impact["contribution_ci_upper"] < 0:
            st.error("Negative contribution supported.")
        else:
            st.warning("Commercial contribution remains uncertain.")

    st.caption(
        "Scenario estimates assume historical treatment effects "
        "generalise to the selected audience. Confidence intervals "
        "do not include uncertainty in costs or margins."
    )

    st.subheader("Predefined commercial sensitivity scenarios")

    heatmap_df = scenarios.loc[
        scenarios["treatment"].eq(arm)
    ].pivot(
        index="contribution_margin",
        columns="cost_per_customer",
        values="net_contribution"
    )

    heatmap_df.index = [
        f"{x:.0%}" for x in heatmap_df.index
    ]

    heatmap_df.columns = [
        f"${x:.2f}" for x in heatmap_df.columns
    ]

    fig = px.imshow(
        heatmap_df / 1000,
        text_auto=".1f",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        labels={
            "x": "Campaign cost/customer",
            "y": "Contribution margin",
            "color": "Contribution ($000)"
        }
    )

    show_chart(fig)

    st.caption(
        "The heatmap uses the original configured audience size "
        "and fixed costs, independently of the interactive controls."
    )

    show_table(label_treatments(decisions))


#------------------------------------------------------------------------------
# Application footer
#------------------------------------------------------------------------------
st.divider()

st.caption(
    "Ecommerce Experimentation Lab | Hillstrom MineThatData dataset | "
    "Retrospective randomised experiment analysis"
)
