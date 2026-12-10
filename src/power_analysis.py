#------------------------------------------------------------------------------
# Sample size and minimum detectable effect calculations
#------------------------------------------------------------------------------
import math

from scipy.optimize import brentq
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize


def required_sample_size(baseline_rate, absolute_mde,
                         alpha=0.05, power=0.80,
                         n_comparisons=2):

    treatment_rate = baseline_rate + absolute_mde

    if not 0 < baseline_rate < treatment_rate < 1:
        raise ValueError("Invalid baseline or treatment rate")

    # Adjust alpha for multiple planned comparisons
    adjusted_alpha = alpha / n_comparisons

    effect_size = abs(
        proportion_effectsize(treatment_rate, baseline_rate)
    )

    n_required = NormalIndPower().solve_power(
        effect_size=effect_size,
        alpha=adjusted_alpha,
        power=power,
        ratio=1,
        alternative="two-sided"
    )

    return math.ceil(n_required)


#------------------------------------------------------------------------------
# Estimate minimum detectable uplift for available sample
#------------------------------------------------------------------------------
def minimum_detectable_effect(baseline_rate, n_control,
                              n_treatment, alpha=0.05,
                              power=0.80, n_comparisons=2):

    if not 0 < baseline_rate < 1:
        raise ValueError("Invalid baseline rate")

    if min(n_control, n_treatment) <= 0:
        raise ValueError("Sample sizes must be positive")

    adjusted_alpha = alpha / n_comparisons

    def power_difference(mde):
        effect_size = abs(proportion_effectsize(
            baseline_rate + mde, baseline_rate
        ))

        estimated_power = NormalIndPower().power(
            effect_size=effect_size,
            nobs1=n_control,
            alpha=adjusted_alpha,
            ratio=n_treatment / n_control,
            alternative="two-sided"
        )

        return estimated_power - power

    return brentq(
        power_difference,
        1e-10,
        1 - baseline_rate - 1e-10
    )