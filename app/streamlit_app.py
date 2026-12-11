#------------------------------------------------------------------------------
# Ecommerce Experimentation Lab | Decision intelligence
#------------------------------------------------------------------------------
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
ARM_ORDER = list(ARM_LABELS.values())
COLOURS = {"Control": "#94A3B8", "Men's email": "#2459CF", "Women's email": "#087F8C"}
INK, MUTED, GRID = "#182B49", "#52647A", "#E5EBF3"
POSITIVE, NEGATIVE = "#087F68", "#B64944"

PAGES = [
    "Executive overview", "Experiment health", "Statistical inference",
    "Advanced experimentation", "Commercial simulator"
]
PAGE_DESCRIPTIONS = {
    PAGES[0]: "Which campaign should the business prioritise, and why?",
    PAGES[1]: "Assess allocation, data integrity and pre-treatment comparability.",
    PAGES[2]: "Estimate incremental impact and distinguish signal from uncertainty.",
    PAGES[3]: "Stress-test the evidence and identify the limits of personalisation.",
    PAGES[4]: "Explore how campaign economics change the decision."
}
METRIC_LABELS = {"conversion": "Purchase conversion", "visit": "Website visits", "spend": "Revenue/customer"}
FEATURE_LABELS = {
    "recency": "Purchase recency", "history": "Historical spend",
    "mens": "Prior men's purchases", "womens": "Prior women's purchases",
    "newbie": "New customer", "channel": "Purchase channel",
    "history_segment": "Historical spend band", "zip_code": "Geographic classification"
}
METHOD_ORDER = ["Fixed horizon", "Unadjusted peeking", "Bonferroni monitoring"]
METHOD_COLOURS = dict(zip(METHOD_ORDER, ["#2459CF", "#B64944", "#087F8C"]))

st.set_page_config(page_title="Ecommerce Experimentation Lab", layout="wide",
                   initial_sidebar_state="expanded")

# Small visual overrides; native Streamlit controls and keyboard navigation retained.
st.markdown("""
<style>
.block-container {
    max-width: 1480px;
    padding-top: 4.5rem;
    padding-bottom: 2rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

[data-testid="stMetric"] {
    min-height: 105px;
}

[data-testid="stMetricValue"] {
    font-size: 2rem;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    font-size: 0.95rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] h1 {
    font-size: 1.5rem;
}
[data-testid="stCaptionContainer"] {line-height: 1.5;}
.lab-kicker {font-size: .72rem; font-weight: 750; letter-spacing: .14em; color: #2459CF;}
@media(max-width: 700px) {.block-container {padding-top: 1rem;} h1 {font-size: 1.9rem !important;}}
</style>
""", unsafe_allow_html=True)


#------------------------------------------------------------------------------
# Shared data loading, formatting and chart design
#------------------------------------------------------------------------------
def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_table(filename):
    return pd.read_csv(TABLE_DIR / filename)


def label_treatments(df):
    result = df.copy()
    for col in ["treatment", "reference", "comparison", "control"]:
        if col in result:
            result[col] = result[col].replace(ARM_LABELS)
    return result


def ordered_arms(df):
    result = label_treatments(df)
    return result.sort_values("treatment", key=lambda x: x.map(
        {arm: i for i, arm in enumerate(ARM_ORDER)}
    )).reset_index(drop=True)


def money(value, digits=0):
    return f"{'-' if value < 0 else ''}${abs(value):,.{digits}f}"


def significant(value):
    return pd.notna(value) and (value is True or str(value).lower() == "true")


def feature_name(value):
    return FEATURE_LABELS.get(value, str(value))


def category_name(feature, value):
    if pd.isna(value) or str(value).strip() == "":
        return ""
    value = str(value).replace("Surburban", "Suburban")
    if feature in ["mens", "womens", "newbie"]:
        return {"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes"}.get(value, value)
    if feature == "history_segment" and ") " in value:
        return value.split(") ", 1)[1]
    return value


def metric_card(container, label, value, delta=None, help_text=None, neutral=False):
    container.metric(label, value, delta=delta, help=help_text, border=True,
                     delta_color="off" if neutral else "normal")


TABLE_LABELS = {
    "treatment": "Campaign", "reference": "Reference campaign", "comparison": "Compared campaign",
    "n_customers": "Customers", "n_records": "Records", "n_unique_records": "Unique record IDs",
    "duplicate_record_ids": "Repeated record IDs", "n_conversions": "Purchasers",
    "n_control": "Control customers", "n_treatment": "Treatment customers",
    "control_conversions": "Control purchasers", "treatment_conversions": "Treatment purchasers",
    "conversion_pct": "Conversion (%)", "visit_pct": "Visit rate (%)",
    "allocation_pct": "Allocation (%)", "revenue_per_customer": "Revenue/customer ($)",
    "relative_uplift_pct": "Relative uplift (%)", "p_value": "p-value",
    "adjusted_p_value": "Holm-adjusted p-value", "reject_null_adjusted": "Significant after Holm",
    "category_level": "Customer segment", "feature": "Characteristic",
    "absolute_uplift_pp": "Conversion uplift (pp)", "ci_lower_pp": "95% lower (pp)",
    "ci_upper_pp": "95% upper (pp)", "variance_reduction_pct": "Variance reduction (%)",
    "decision_status": "Commercial assessment", "n_scenarios": "Scenarios",
    "rejection_rate_pct": "Rejection rate (%)", "early_stop_rate_pct": "Early stop (%)",
    "mean_n_per_arm": "Mean customers/arm", "n_simulations": "Simulations",
    "wald_statistic": "Wald statistic"
}


def show_table(df, formats=None):
    # Formatting is presentation-only; original numeric data remains unchanged.
    result = label_treatments(df)
    labels = {col: TABLE_LABELS.get(col, col.replace("_", " ").capitalize())
              for col in result.columns}
    config = {}
    for col in result.columns:
        name = labels[col]
        if col in ["p_value", "adjusted_p_value"]:
            config[name] = st.column_config.NumberColumn(format="%.3e")
        elif col == "conversion_pct":
            config[name] = st.column_config.NumberColumn(format="%.3f%%")
        elif col in ["visit_pct", "allocation_pct", "relative_uplift_pct",
                     "variance_reduction_pct", "rejection_rate_pct", "early_stop_rate_pct"]:
            config[name] = st.column_config.NumberColumn(format="%.2f%%")
        elif col == "revenue_per_customer":
            config[name] = st.column_config.NumberColumn(format="$%.3f")
        elif col.startswith("n_") or col in ["control_conversions", "treatment_conversions",
                                            "mean_n_per_arm", "duplicate_record_ids"]:
            config[name] = st.column_config.NumberColumn(format="%d")
        elif col in ["absolute_uplift_pp", "ci_lower_pp", "ci_upper_pp"]:
            config[name] = st.column_config.NumberColumn(format="%.3f")
    for col, fmt in (formats or {}).items():
        name = labels.get(col, col)
        config[name] = st.column_config.NumberColumn(format=fmt)

    st.dataframe(result.rename(columns=labels), hide_index=True, width="stretch",
                 column_config=config)


def show_chart(fig, key, height=340):
    fig.update_layout(
        template="plotly_white", height=height, autosize=True,
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Arial, sans-serif", size=12, color=INK),
        title=dict(font=dict(size=16, color=INK), x=0.02),
        margin=dict(l=16, r=20, t=54 if fig.layout.title.text else 24, b=22),
        legend=dict(title_text="", orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0), hoverlabel=dict(bgcolor="white", font_color=INK)
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, title_font_color=MUTED)
    st.plotly_chart(fig, key=key, width="stretch", theme=None,
                    config={"displaylogo": False, "scrollZoom": False,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def campaign_bar(df, column, label, key, fmt, height=290):
    data = ordered_arms(df)
    fig = px.bar(data, x="treatment", y=column, color="treatment",
                 color_discrete_map=COLOURS, category_orders={"treatment": ARM_ORDER},
                 labels={column: label, "treatment": ""}, text=column)
    fig.update_traces(texttemplate="%{text:" + fmt + "}", textposition="outside",
                      cliponaxis=False, marker_line_width=0,
                      hovertemplate="%{x}<br>%{y:" + fmt + "}<extra></extra>")
    fig.update_layout(showlegend=False, bargap=0.45)
    fig.update_yaxes(rangemode="tozero", range=[0, max(data[column].max() * 1.22, 0.01)])
    show_chart(fig, key, height)


def forest_chart(df, value, lower, upper, axis_label, key, y="treatment",
                 color="treatment", height=300, order=None, palette=None, unit=""):
    data = label_treatments(df)
    data["lower_error"] = (data[value] - data[lower]).clip(lower=0)
    data["upper_error"] = (data[upper] - data[value]).clip(lower=0)
    fig = px.scatter(data, x=value, y=y, color=color, error_x="upper_error",
                     error_x_minus="lower_error", color_discrete_map=palette or COLOURS,
                     labels={value: axis_label, y: "", color: ""}, custom_data=[lower, upper])
    fig.update_traces(marker_size=10, error_x=dict(thickness=1.7, width=5))
    for trace in fig.data:
        trace.hovertemplate = ("%{y}<br>Estimate: %{x:.3f}" + unit +
                               "<br>95% interval: %{customdata[0]:.3f} to %{customdata[1]:.3f}"
                               "<extra>%{fullData.name}</extra>")
    fig.add_vline(x=0, line_dash="dash", line_color=MUTED, line_width=1.2)
    if order:
        fig.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed")
    fig.update_layout(showlegend=(y != color))
    show_chart(fig, key, height)


def section(title, description):
    st.subheader(title)
    st.caption(description)


#------------------------------------------------------------------------------
# Load validated analytical outputs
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

CONTROL, TREATMENTS = config["control"], config["treatments"]
ALPHA, PRIMARY_METRIC = config["alpha"], config["primary_metric"]
primary = results.loc[results["metric"].eq(PRIMARY_METRIC)].copy()


#------------------------------------------------------------------------------
# Navigation
#------------------------------------------------------------------------------
st.sidebar.markdown("**EXPERIMENT / LAB**")
st.sidebar.caption("Ecommerce decision intelligence")
page = st.sidebar.radio("Analysis sections", PAGES, key="navigation")
st.sidebar.divider()
st.sidebar.markdown("**STUDY AT A GLANCE**")
st.sidebar.write(f"**{metadata['customer_records']:,}** assigned records")
st.sidebar.caption(f"{len(TREATMENTS) + 1} arms · {config['outcome_window_days']}-day outcomes · historical RCT")
st.sidebar.caption("Hillstrom / MineThatData")
with st.sidebar.expander("Pipeline metadata"):
    st.json(metadata)
st.sidebar.markdown("[Project repository](https://github.com/timcreer1/ecommerce-experimentation-lab)")

st.markdown(f'<div class="lab-kicker">ECOMMERCE EXPERIMENTATION LAB / {PAGES.index(page)+1:02d}</div>',
            unsafe_allow_html=True)
st.title(page)
st.caption(PAGE_DESCRIPTIONS[page])


#------------------------------------------------------------------------------
# 01 | Executive overview
#------------------------------------------------------------------------------
if page == "Executive overview":
    best = primary.sort_values("absolute_effect", ascending=False).iloc[0]
    best_arm, best_label = best["treatment"], ARM_LABELS[best["treatment"]]
    revenue = results.loc[results["metric"].eq("spend") & results["treatment"].eq(best_arm)].iloc[0]
    commercial = base_case.loc[base_case["treatment"].eq(best_arm)].iloc[0]
    comparison = direct.loc[direct["metric"].eq("conversion")].iloc[0]
    direction = 1 if comparison["comparison"] == best_arm else -1
    superiority = (direction * comparison["absolute_effect"] > 0 and
                   significant(comparison["reject_null_adjusted"]))
    supported = significant(best["reject_null_adjusted"]) and commercial["contribution_ci_lower"] > 0

    with st.container(border=True):
        left, right = st.columns([2.1, 1])
        with left:
            st.markdown("#### Decision brief")
            st.markdown(f"### Prioritise {best_label.lower()}" if supported else "### Further evaluation required")
            st.write("Advance the leading campaign to a controlled follow-up using current customers "
                     "and verified campaign economics." if supported else
                     "Do not recommend rollout based on the available evidence alone.")
            if superiority:
                st.caption("The direct conversion comparison also favours this campaign after exploratory Holm correction.")
        with right:
            st.markdown("**Evidence at a glance**")
            st.write(f"Primary conversion: {'significant' if significant(best['reject_null_adjusted']) else 'not significant'}")
            st.write(f"Base-case contribution: {'positive lower bound' if commercial['contribution_ci_lower'] > 0 else 'uncertain downside'}")
            st.caption("Historical evidence · not a live rollout decision")

    cols = st.columns(4)
    metric_card(cols[0], "Customers analysed", f"{metadata['customer_records']:,}",
                help_text="Assigned customer records; intent-to-treat population.")
    metric_card(cols[1], "Leading conversion uplift", f"{best['relative_effect']:+.1%}",
                f"{best['absolute_effect']*100:+.3f} pp vs control")
    metric_card(cols[2], "Incremental revenue/customer", money(revenue["absolute_effect"], 3),
                help_text="Mean revenue difference versus no-email control.")
    metric_card(cols[3], "Base-case contribution", money(commercial["net_contribution"]),
                help_text="Hypothetical net incremental contribution, not observed profit.")
    st.caption(f"Scenario: {commercial['n_customers']:,.0f} customers · "
               f"{commercial['contribution_margin']:.0%} margin · "
               f"{money(commercial['cost_per_customer'], 2)}/customer · "
               f"{money(commercial['fixed_cost'])} fixed costs.")

    section("Campaign performance", "Absolute outcomes per assigned customer; control shown first.")
    plot_df = ordered_arms(metrics)
    plot_df["conversion_pct"] = plot_df["conversion_rate"] * 100
    plot_df["visit_pct"] = plot_df["visit_rate"] * 100
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Purchase conversion**")
            campaign_bar(plot_df, "conversion_pct", "Conversion (%)", "overview_conversion", ".3f")
    with right:
        with st.container(border=True):
            st.markdown("**Revenue per assigned customer**")
            campaign_bar(plot_df, "revenue_per_customer", "Revenue ($)", "overview_revenue", "$.3f")

    section("Commercial upside and downside", "Individual bootstrap-derived 95% intervals under the same hypothetical costs and margin.")
    commercial_plot = ordered_arms(base_case)
    for source, target in [("net_contribution", "estimate"), ("contribution_ci_lower", "lower"),
                           ("contribution_ci_upper", "upper")]:
        commercial_plot[target] = commercial_plot[source] / 1000
    forest_chart(commercial_plot, "estimate", "lower", "upper", "Net contribution ($000)",
                 "overview_contribution", order=ARM_ORDER[1:], height=245)
    with st.expander("Campaign scorecard — underlying metrics"):
        show_table(plot_df[["treatment", "n_customers", "n_conversions", "conversion_pct",
                            "visit_pct", "revenue_per_customer"]])
    st.caption("Interpretation: assignment effects over 14 days; commercial estimates assume effects generalise and costs are known.")


#------------------------------------------------------------------------------
# 02 | Experiment health
#------------------------------------------------------------------------------
elif page == "Experiment health":
    max_smd = balance["abs_smd"].max()
    flagged = balance.loc[balance["abs_smd"].ge(0.10) | balance["smd"].isna()]
    cols = st.columns(4)
    metric_card(cols[0], "Customer records", f"{quality['rows']:,}")
    metric_card(cols[1], "Missing values", f"{quality['missing_values']:,}")
    metric_card(cols[2], "SRM p-value", f"{quality['srm_pvalue']:.4f}",
                help_text=f"Investigation threshold: {quality['srm_threshold']}.")
    metric_card(cols[3], "Maximum absolute SMD", f"{max_smd:.4f}",
                help_text="Investigation threshold: 0.10.")

    if quality["srm_flag"] or not flagged.empty:
        st.warning("One or more experiment-health checks require investigation.")
    else:
        st.success("No sample ratio mismatch detected; all measured covariates are below the 0.10 investigation threshold.")

    section("Randomisation and allocation", "Actual allocation against the configured randomisation ratio.")
    alloc = ordered_arms(allocation)
    expected = np.array(config["allocation_ratio"], dtype=float)
    expected = expected / expected.sum() * 100
    expected_map = dict(zip([ARM_LABELS[a] for a in [CONTROL] + TREATMENTS], expected))
    alloc["expected_pct"] = alloc["treatment"].map(expected_map)
    alloc["difference_pp"] = alloc["allocation_pct"] - alloc["expected_pct"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=alloc["treatment"], y=alloc["allocation_pct"], name="Observed",
                         marker_color=[COLOURS[a] for a in alloc["treatment"]],
                         text=alloc["allocation_pct"], texttemplate="%{text:.2f}%",
                         textposition="outside", cliponaxis=False))
    fig.add_trace(go.Scatter(x=alloc["treatment"], y=alloc["expected_pct"], mode="markers",
                             name="Expected", marker=dict(color=INK, symbol="line-ew", size=22,
                                                          line=dict(width=2, color=INK))))
    fig.update_yaxes(title="Share of assigned records (%)", range=[0, 42])
    fig.update_xaxes(categoryorder="array", categoryarray=ARM_ORDER)
    fig.update_layout(bargap=0.55)
    show_chart(fig, "allocation", 310)
    with st.expander("Allocation details"):
        show_table(alloc[["treatment", "n_records", "allocation_pct", "expected_pct",
                          "difference_pp", "duplicate_record_ids"]],
                   {"expected_pct": "%.2f%%", "difference_pp": "%+.3f"})

    section("Pre-treatment covariate balance", "Values near zero indicate more similar groups; 0.10 is an investigation threshold, not proof of randomisation.")
    data = label_treatments(balance)
    data["covariate"] = [
        feature_name(f) + (f" · {category_name(f, v)}" if category_name(f, v) else "")
        for f, v in zip(data["feature"], data["category_level"])
    ]
    order = data.groupby("covariate")["abs_smd"].max().sort_values(ascending=False).index.tolist()
    fig = px.scatter(data, x="abs_smd", y="covariate", color="treatment",
                     color_discrete_map=COLOURS, labels={"abs_smd": "Absolute SMD", "covariate": ""})
    fig.update_traces(marker_size=8, hovertemplate="%{y}<br>Absolute SMD: %{x:.4f}<extra>%{fullData.name}</extra>")
    fig.add_vline(x=0.10, line_dash="dash", line_color=NEGATIVE,
                  annotation_text="0.10 threshold", annotation_position="top left")
    fig.update_xaxes(range=[0, max(0.115, max_smd * 1.1)])
    fig.update_yaxes(categoryorder="array", categoryarray=order, autorange="reversed")
    show_chart(fig, "covariate_balance", max(440, len(order) * 26 + 80))
    if not flagged.empty:
        show_table(flagged)

    with st.container(border=True):
        st.markdown("**Data integrity and limitations**")
        duplicates = quality["outcome_checks"]["exact_duplicate_rows"]
        st.write(f"{duplicates:,} identical rows beyond the first occurrence were retained. "
                 "Original customer identifiers are unavailable, so identical records cannot "
                 "be classified as duplicate customers.")
        st.caption("Allocation and balance checks support, but do not establish, correct randomisation.")
        with st.expander("Full data-quality audit"):
            st.json(quality)


#------------------------------------------------------------------------------
# 03 | Statistical inference
#------------------------------------------------------------------------------
elif page == "Statistical inference":
    metric = st.selectbox("Outcome", list(METRIC_LABELS), format_func=lambda x: METRIC_LABELS[x])
    selected = ordered_arms(results.loc[results["metric"].eq(metric)])
    scale = 1 if metric == "spend" else 100
    unit = "$/customer" if metric == "spend" else "pp"
    primary_outcome = metric == PRIMARY_METRIC
    for source, target in [("absolute_effect", "Effect"), ("ci_lower", "95% lower"),
                           ("ci_upper", "95% upper")]:
        selected[target] = selected[source] * scale
    selected["relative_uplift_pct"] = selected["relative_effect"] * 100

    cols = st.columns(len(selected))
    for col, (_, row) in zip(cols, selected.iterrows()):
        estimate = money(row["Effect"], 3) if metric == "spend" else f"{row['Effect']:+.3f} pp"
        metric_card(col, f"{row['treatment']} vs control", estimate,
                    f"{row['relative_effect']:+.1%} relative uplift")
    if primary_outcome:
        n_sig = sum(significant(x) for x in selected["reject_null_adjusted"])
        st.info(f"{n_sig}/{len(selected)} primary treatment effects are significant after Holm correction (α = {ALPHA:.2f}).")
    else:
        st.info("Secondary outcome: exploratory inference without multiple-comparison adjustment.")

    section("Estimated incremental impact", f"Absolute effects in {unit}. Dots are point estimates; horizontal bars are individual 95% confidence intervals.")
    forest_chart(selected, "Effect", "95% lower", "95% upper", f"Treatment effect ({unit})",
                 "primary_forest", order=ARM_ORDER[1:], height=260)
    fields = ["treatment", "Effect", "relative_uplift_pct", "95% lower", "95% upper", "p_value"]
    if primary_outcome:
        fields += ["adjusted_p_value", "reject_null_adjusted"]
    show_table(selected[fields], {x: "%.4f" for x in ["Effect", "95% lower", "95% upper"]})
    st.caption("Confidence intervals are individual intervals, not simultaneous family-wise intervals.")

    section("Direct campaign comparison", "A separate exploratory hypothesis family: men's versus women's email, without using the no-email control.")
    direct_selected = label_treatments(direct.loc[direct["metric"].eq(metric)])
    for source, target in [("absolute_effect", "Effect"), ("ci_lower", "95% lower"),
                           ("ci_upper", "95% upper")]:
        direct_selected[target] = direct_selected[source] * scale
    row = direct_selected.iloc[0]
    with st.container(border=True):
        st.markdown(f"**{row['comparison']} minus {row['reference']}**")
        st.metric(f"Difference ({unit})", f"{row['Effect']:+.3f}",
                  help="Positive values favour the compared campaign.")
        st.caption(f"Individual 95% CI: {row['95% lower']:+.3f} to {row['95% upper']:+.3f} {unit} · "
                   f"Holm-adjusted p = {row['adjusted_p_value']:.3g}")
        show_table(direct_selected[["reference", "comparison", "Effect", "95% lower", "95% upper",
                                    "p_value", "adjusted_p_value", "reject_null_adjusted"]])


#------------------------------------------------------------------------------
# 04 | Advanced experimentation
#------------------------------------------------------------------------------
elif page == "Advanced experimentation":
    tabs = st.tabs(["Bootstrap", "CUPED", "Treatment heterogeneity", "Sequential testing"])
    with tabs[0]:
        section("Revenue robustness", "Compare parametric Welch inference with arm-stratified resampling.")
        welch = results.loc[results["metric"].eq("spend"), ["treatment", "absolute_effect", "ci_lower", "ci_upper"]].assign(method="Welch")
        boot = bootstrap[["treatment", "absolute_effect", "ci_lower", "ci_upper"]].assign(method="Bootstrap")
        data = label_treatments(pd.concat([welch, boot], ignore_index=True))
        data["comparison"] = data["treatment"] + " · " + data["method"]
        order = [f"{a} · {m}" for a in ARM_ORDER[1:] for m in ["Welch", "Bootstrap"]]
        all_positive = data["ci_lower"].gt(0).all()
        cols = st.columns(2)
        metric_card(cols[0], "Bootstrap draws", f"{config['bootstrap_iterations']:,}")
        metric_card(cols[1], "Positive lower bounds", f"{data['ci_lower'].gt(0).sum()}/{len(data)}",
                    help_text="Individual intervals across methods and treatments.")
        forest_chart(data, "absolute_effect", "ci_lower", "ci_upper", "Incremental revenue ($/customer)",
                     "bootstrap_forest", y="comparison", color="method", order=order, height=330,
                     palette={"Welch": "#2459CF", "Bootstrap": "#087F8C"})
        st.markdown("**Interpretation:** " + ("Welch and bootstrap estimates can be compared directly above; both methods support positive incremental revenue for both campaigns."
                                            if all_positive else "Not all intervals exclude zero; interpret the revenue evidence accordingly."))
        with st.expander("Revenue interval comparison"):
            show_table(data[["treatment", "method", "absolute_effect", "ci_lower", "ci_upper"]],
                       {x: "$%.4f" for x in ["absolute_effect", "ci_lower", "ci_upper"]})
        st.caption("Revenue is an exploratory secondary outcome. Resampling preserves the assigned groups.")

    with tabs[1]:
        section("CUPED variance reduction", "Assess whether historical spending improves the precision of treatment effect estimates.")
        data = label_treatments(cuped)
        data["outcome"] = data["outcome"].map(METRIC_LABELS)
        cols = st.columns(2)
        metric_card(cols[0], "Largest variance reduction", f"{cuped['variance_reduction_pct'].max():.3f}%")
        metric_card(cols[1], "Largest standard-error reduction", f"{cuped['standard_error_reduction_pct'].max():.3f}%")
        fig = px.bar(data, x="outcome", y="variance_reduction_pct", color="treatment",
                     barmode="group", color_discrete_map=COLOURS,
                     text="variance_reduction_pct", labels={"outcome": "", "variance_reduction_pct": "Variance reduction (%)"})
        fig.update_traces(texttemplate="%{text:.3f}%", textposition="outside", cliponaxis=False)
        fig.update_yaxes(rangemode="tozero")
        show_chart(fig, "cuped_variance", 320)
        st.markdown("**Interpretation:** " + ("Historical spend provides negligible precision gains in this dataset; retain the unadjusted primary estimates."
                                            if cuped["variance_reduction_pct"].max() < 1 else
                                            "Compare adjusted and unadjusted estimates before selecting an estimation method."))
        with st.expander("Adjusted versus unadjusted estimates"):
            show_table(data[["treatment", "outcome", "raw_effect", "adjusted_effect", "raw_se",
                             "adjusted_se", "variance_reduction_pct"]],
                       {x: "%.6f" for x in ["raw_effect", "adjusted_effect", "raw_se", "adjusted_se"]})
            st.caption("Binary-outcome effects and standard errors are proportions; revenue is in dollars per customer.")

    with tabs[2]:
        section("Treatment heterogeneity", "Investigate whether pre-treatment customer characteristics modify conversion effects.")
        n_sig = sum(significant(v) for v in interactions["reject_null_adjusted"])
        valid = interactions["p_value"].notna().sum()
        cols = st.columns(3)
        metric_card(cols[0], "Subgroup estimates", f"{len(segments)}")
        metric_card(cols[1], "Valid interaction tests", f"{valid}/{len(interactions)}")
        metric_card(cols[2], "Significant after Holm", f"{n_sig}/{len(interactions)}")
        if n_sig == 0:
            st.info("No adjusted interaction tests establish heterogeneity. Treat targeting patterns as hypotheses for a future experiment.")
        else:
            st.info("Some interactions warrant follow-up; they do not establish a deployable targeting policy.")
        feature = st.selectbox("Customer characteristic", sorted(segments["feature"].unique()),
                               format_func=feature_name, key="heterogeneity_feature")
        data = label_treatments(segments.loc[segments["feature"].eq(feature)])
        data["category_level"] = [category_name(feature, v) for v in data["category_level"]]
        forest_chart(data, "absolute_uplift_pp", "ci_lower_pp", "ci_upper_pp", "Conversion uplift (pp)",
                     "heterogeneity_forest", y="category_level", height=max(280, data["category_level"].nunique()*48+100),
                     order=list(dict.fromkeys(data["category_level"])))
        evidence = label_treatments(interactions.loc[interactions["feature"].eq(feature)])
        st.markdown("**Formal interaction evidence for this characteristic**")
        show_table(evidence[["treatment", "p_value", "adjusted_p_value", "reject_null_adjusted"]])
        with st.expander("Subgroup sample sizes and conversion counts"):
            show_table(data[["category_level", "treatment", "n_control", "n_treatment",
                             "control_conversions", "treatment_conversions", "absolute_uplift_pp",
                             "ci_lower_pp", "ci_upper_pp"]])
        with st.expander("All interaction tests"):
            all_tests = label_treatments(interactions.sort_values("adjusted_p_value"))
            all_tests["feature"] = all_tests["feature"].map(feature_name)
            show_table(all_tests[["feature", "treatment", "wald_statistic", "p_value",
                                  "adjusted_p_value", "reject_null_adjusted"]])
        st.caption("Subgroup intervals are individual and exploratory. Feature-level interaction evidence is not category-level significance.")

    with tabs[3]:
        section("Sequential monitoring", "Compare false-positive risk and statistical power separately; both come from simulated experiments.")
        null = sequential.loc[sequential["scenario"].eq("Null effect")]
        positive = sequential.loc[sequential["scenario"].eq("Positive effect")]
        null_rates = null.set_index("method")["rejection_rate_pct"]
        cols = st.columns(3)
        metric_card(cols[0], "Fixed-horizon false positives", f"{null_rates['Fixed horizon']:.2f}%")
        metric_card(cols[1], "Unadjusted peeking", f"{null_rates['Unadjusted peeking']:.2f}%")
        metric_card(cols[2], "Inflation vs nominal α", f"{null_rates['Unadjusted peeking']/(100*ALPHA):.2f}×")
        left, right = st.columns(2)
        for container, data, label, key, target in [
            (left, null, "False-positive rate (%)", "sequential_null", ALPHA*100),
            (right, positive, "Two-sided power (%)", "sequential_power", config["target_power"]*100)
        ]:
            with container:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    chart_data = data.assign(mc_interval=1.96*data["mc_se"]*100)
                    fig = px.bar(chart_data, x="method", y="rejection_rate_pct", color="method",
                                 color_discrete_map=METHOD_COLOURS, category_orders={"method": METHOD_ORDER},
                                 error_y="mc_interval", text="rejection_rate_pct",
                                 labels={"method": "", "rejection_rate_pct": label})
                    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
                    fig.add_hline(y=target, line_dash="dash", line_color=MUTED,
                                  annotation_text=f"Target {target:.0f}%", annotation_position="top left")
                    fig.update_layout(showlegend=False, bargap=0.40)
                    fig.update_yaxes(range=[0, 100 if key == "sequential_power" else max(25, data["rejection_rate_pct"].max()*1.25)])
                    show_chart(fig, key, 330)
        st.markdown("**Interpretation:** Repeated unadjusted tests inflate false positives. "
                    "Bonferroni reduces this risk at the cost of power; use a planned monitoring strategy.")
        with st.expander("Simulation and stopping details"):
            show_table(sequential[["scenario", "method", "rejection_rate_pct", "early_stop_rate_pct",
                                   "mean_n_per_arm", "n_simulations"]])
        st.caption("Error bars show approximate 95% Monte Carlo uncertainty. This is a single treatment-control simulation, not the original experiment timeline.")


#------------------------------------------------------------------------------
# 05 | Commercial simulator
#------------------------------------------------------------------------------
elif page == "Commercial simulator":
    st.caption("Scenario modelling, not realised historical profit. All amounts use the dataset's dollar units.")
    controls, outputs = st.columns([1, 2.15], gap="large")
    with controls:
        with st.container(border=True):
            st.markdown("#### Scenario assumptions")
            arm = st.selectbox("Campaign", TREATMENTS, format_func=lambda x: ARM_LABELS[x], key="campaign")
            audience = st.number_input("Eligible customers", min_value=1000, max_value=10000000,
                                       value=int(commercial_config["audience_size"]), step=1000, key="audience")
            margin_pct = st.slider("Contribution margin (%)", min_value=0, max_value=100,
                                   value=round(commercial_config["base_case"]["contribution_margin"]*100), key="margin")
            cost = st.number_input("Campaign cost per customer ($)", min_value=0.0, max_value=10.0,
                                   value=float(commercial_config["base_case"]["cost_per_customer"]),
                                   step=0.01, format="%.2f", key="cost")
            fixed_cost = st.number_input("Fixed campaign costs ($)", min_value=0.0, max_value=1000000.0,
                                         value=float(commercial_config["fixed_campaign_cost"]),
                                         step=100.0, key="fixed_cost")
            st.caption("Cost assumptions are incremental relative to no email.")
    revenue = bootstrap.loc[bootstrap["treatment"].eq(arm)].iloc[0]
    conversion = primary.loc[primary["treatment"].eq(arm)].iloc[0]
    impact = campaign_impact(revenue["absolute_effect"], revenue["ci_lower"], revenue["ci_upper"],
                             audience, margin_pct/100, cost, fixed_cost)

    with outputs:
        st.markdown("#### Expected commercial outcome")
        cols = st.columns(2)
        metric_card(cols[0], "Net contribution", money(impact["net_contribution"]),
                    help_text="Incremental gross contribution minus total campaign costs.")
        metric_card(cols[1], "Incremental revenue", money(impact["incremental_revenue"]))
        cols = st.columns(2)
        metric_card(cols[0], "Incremental purchasers", f"{conversion['absolute_effect']*audience:,.0f}")
        roi = impact["campaign_roi"]
        metric_card(cols[1], "Campaign ROI", f"{roi:.1%}" if np.isfinite(roi) else "Undefined")
        cols = st.columns(2)
        metric_card(cols[0], "Break-even cost/customer", money(impact["break_even_cost_per_customer"], 3))
        metric_card(cols[1], "Lower-bound break-even", money(impact["conservative_break_even_cost"], 3),
                    help_text="Break-even cost based on the lower individual bootstrap confidence bound.")
        st.markdown(f"**Individual 95% contribution interval:** {money(impact['contribution_ci_lower'])} to {money(impact['contribution_ci_upper'])}")
        if impact["contribution_ci_lower"] > 0:
            st.success("Positive contribution supported under these assumptions.")
        elif impact["contribution_ci_upper"] < 0:
            st.warning("Negative contribution supported under these assumptions.")
        else:
            st.warning("Contribution remains uncertain under these assumptions.")

    section("Contribution bridge", "How incremental revenue translates into contribution after margin and campaign costs.")
    fig = go.Figure(go.Waterfall(
        measure=["absolute", "relative", "relative", "relative", "total"],
        x=["Incremental revenue", "Variable product costs", "Contact costs", "Fixed costs", "Net contribution"],
        y=[impact["incremental_revenue"], impact["gross_contribution"]-impact["incremental_revenue"],
           -audience*cost, -fixed_cost, 0],
        text=[money(impact["incremental_revenue"]),
              money(impact["gross_contribution"]-impact["incremental_revenue"]),
              money(-audience*cost), money(-fixed_cost), money(impact["net_contribution"])],
        textposition="outside", cliponaxis=False,
        increasing=dict(marker=dict(color=POSITIVE)), decreasing=dict(marker=dict(color=NEGATIVE)),
        totals=dict(marker=dict(color=COLOURS[ARM_LABELS[arm]])),
        connector=dict(line=dict(color="#AAB8C9", width=1.2))
    ))
    fig.update_yaxes(title="Contribution ($)", tickprefix="$", rangemode="tozero")
    show_chart(fig, "commercial_waterfall", 330)

    section("Campaign sensitivity", "Explore the configured cost and margin grid at the current audience size and fixed cost. "
            "Cells show expected net contribution; the colour scale is shared across both campaigns.")
    # Reuse the validated contribution function for both campaigns on the same grid.
    grid = scenarios[["contribution_margin", "cost_per_customer"]].drop_duplicates()
    rows = []
    for _, r in bootstrap.iterrows():
        for _, cell in grid.iterrows():
            outcome = campaign_impact(r["absolute_effect"], r["ci_lower"], r["ci_upper"],
                                      audience, cell["contribution_margin"],
                                      cell["cost_per_customer"], fixed_cost)
            rows.append({"treatment": r["treatment"], **outcome})
    sensitivity = pd.DataFrame(rows)
    limit = max(float(sensitivity["net_contribution"].abs().max()/1000), 0.001)
    cols = st.columns(2)
    for col, campaign in zip(cols, TREATMENTS):
        with col:
            st.markdown(f"**{ARM_LABELS[campaign]}**")
            matrix = sensitivity.loc[sensitivity["treatment"].eq(campaign)].pivot(
                index="contribution_margin", columns="cost_per_customer", values="net_contribution"
            ).sort_index().sort_index(axis=1)
            x = [f"${v:.2f}" for v in matrix.columns]
            y = [f"{v:.0%}" for v in matrix.index]
            z = matrix.to_numpy()/1000
            fig = go.Figure(go.Heatmap(
                z=z, x=x, y=y, zmin=-limit, zmax=limit,
                colorscale=[[0, "#B64944"], [0.5, "#F5F5F5"], [1, "#087F68"]],
                xgap=4, ygap=4, colorbar=dict(title="$000", thickness=12),
                hovertemplate="Cost %{x}<br>Margin %{y}<br>Net contribution $%{z:,.1f}k<extra></extra>"
            ))
            for i, margin_label in enumerate(y):
                for j, cost_label in enumerate(x):
                    value = z[i, j]
                    fig.add_annotation(x=cost_label, y=margin_label, text=f"{value:+.1f}",
                                       showarrow=False, font=dict(size=13, color="#FFFFFF" if abs(value)/limit > .65 else INK))
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=x, title="Cost/customer", side="bottom")
            fig.update_yaxes(type="category", categoryorder="array", categoryarray=y,
                             autorange="reversed", title="Margin", scaleanchor=None)
            show_chart(fig, "sensitivity_" + campaign, 270)
    st.caption("Values in thousands of dollars. Grid costs and margins come from configuration; the slider and contact-cost input affect the calculator above, not the grid axes.")
    with st.expander("Original configured scenario classifications"):
        show_table(label_treatments(decisions))
        st.caption("These counts refer to the original base audience and fixed cost, not the interactive sensitivity grid.")
    st.caption("Intervals reflect treatment-effect uncertainty only, not uncertainty in costs, contribution margin or generalisability.")


#------------------------------------------------------------------------------
# Footer
#------------------------------------------------------------------------------
st.divider()
st.caption("Ecommerce Experimentation Lab · Hillstrom / MineThatData · Retrospective randomised experiment · "
           "Python / DuckDB / Streamlit")
