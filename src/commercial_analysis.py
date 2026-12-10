
#------------------------------------------------------------------------------
# Campaign contribution and break-even analysis
#------------------------------------------------------------------------------
import numpy as np


def campaign_impact(revenue_effect, ci_lower, ci_upper,
                    n_customers, contribution_margin,
                    cost_per_customer, fixed_cost=0):

    values = [
        revenue_effect, ci_lower, ci_upper,
        n_customers, contribution_margin,
        cost_per_customer, fixed_cost
    ]

    if not np.isfinite(values).all():
        raise ValueError("Inputs must be finite")

    if n_customers <= 0 or int(n_customers) != n_customers:
        raise ValueError("Audience size must be a positive integer")

    if not 0 <= contribution_margin <= 1:
        raise ValueError("Contribution margin must be between 0 and 1")

    if min(cost_per_customer, fixed_cost) < 0:
        raise ValueError("Campaign costs cannot be negative")

    if ci_lower > ci_upper:
        raise ValueError("Invalid confidence interval")

    # Calculate incremental revenue and campaign costs
    incremental_revenue = revenue_effect * n_customers

    total_cost = (
        n_customers * cost_per_customer + fixed_cost
    )

    gross_contribution = (
        incremental_revenue * contribution_margin
    )

    net_contribution = gross_contribution - total_cost

    # Translate revenue uncertainty into contribution uncertainty
    contribution_lower = (
        ci_lower * n_customers * contribution_margin - total_cost
    )

    contribution_upper = (
        ci_upper * n_customers * contribution_margin - total_cost
    )

    # Calculate the maximum economically viable variable cost
    break_even_cost = (
        revenue_effect * contribution_margin -
        fixed_cost / n_customers
    )

    conservative_break_even = (
        ci_lower * contribution_margin -
        fixed_cost / n_customers
    )

    campaign_roi = (
        net_contribution / total_cost
        if total_cost > 0 else np.nan
    )

    return {
        "n_customers": n_customers,
        "contribution_margin": contribution_margin,
        "cost_per_customer": cost_per_customer,
        "fixed_cost": fixed_cost,
        "incremental_revenue": incremental_revenue,
        "total_campaign_cost": total_cost,
        "gross_contribution": gross_contribution,
        "net_contribution": net_contribution,
        "contribution_ci_lower": contribution_lower,
        "contribution_ci_upper": contribution_upper,
        "break_even_cost_per_customer": break_even_cost,
        "conservative_break_even_cost": conservative_break_even,
        "campaign_roi": campaign_roi,
        "positive_contribution": net_contribution > 0,
        "ci_above_zero": contribution_lower > 0
    }
