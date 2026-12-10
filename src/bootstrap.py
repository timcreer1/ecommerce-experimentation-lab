
#------------------------------------------------------------------------------
# Non-parametric bootstrap inference
#------------------------------------------------------------------------------
import numpy as np


def bootstrap_means(values, n_bootstrap=10000, random_state=42):
    values = np.asarray(values, dtype=float)

    if values.ndim != 1 or len(values) < 2:
        raise ValueError("At least two observations required")

    if not np.isfinite(values).all():
        raise ValueError("Values must be finite")

    if n_bootstrap < 2:
        raise ValueError("At least two bootstrap iterations required")

    rng = np.random.default_rng(random_state)

    # Efficient empirical resampling using unique outcome frequencies
    unique_values, counts = np.unique(values, return_counts=True)
    probabilities = counts / len(values)

    sampled_counts = rng.multinomial(
        len(values), probabilities, size=n_bootstrap
    )

    return sampled_counts @ unique_values / len(values)


#------------------------------------------------------------------------------
# Summarise bootstrap treatment effect distribution
#------------------------------------------------------------------------------
def summarise_bootstrap(control, treatment, control_bootstrap,
                        treatment_bootstrap, alpha=0.05):

    control_bootstrap = np.asarray(control_bootstrap)
    treatment_bootstrap = np.asarray(treatment_bootstrap)

    if control_bootstrap.shape != treatment_bootstrap.shape:
        raise ValueError("Bootstrap distributions must have equal shapes")

    effects = treatment_bootstrap - control_bootstrap

    ci_lower, ci_upper = np.quantile(
        effects, [alpha / 2, 1 - alpha / 2]
    )

    return {
        "absolute_effect": np.mean(treatment) - np.mean(control),
        "bootstrap_mean": effects.mean(),
        "bootstrap_se": effects.std(ddof=1),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_bootstrap": len(effects)
    }
