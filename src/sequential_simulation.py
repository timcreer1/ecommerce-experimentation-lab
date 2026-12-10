
#------------------------------------------------------------------------------
# Sequential experiment monitoring simulation
#------------------------------------------------------------------------------
import numpy as np
import pandas as pd

from scipy.stats import norm


def simulate_monitoring(n_per_arm=21306, n_looks=10,
                        n_simulations=20000, baseline_rate=0.009,
                        treatment_rate=0.009, alpha=0.05,
                        random_state=42):

    if not 1 <= n_looks <= n_per_arm:
        raise ValueError("Invalid number of monitoring checkpoints")

    if n_simulations < 2:
        raise ValueError("At least two simulations required")

    if not 0 < baseline_rate < 1 or not 0 < treatment_rate < 1:
        raise ValueError("Invalid conversion probabilities")

    if not 0 < alpha < 1:
        raise ValueError("Invalid significance level")

    rng = np.random.default_rng(random_state)

    # Define cumulative sample sizes and incremental arrivals
    looks = np.linspace(
        0, n_per_arm, n_looks + 1, dtype=int
    )[1:]

    increments = np.diff(np.r_[0, looks])

    # Generate cumulative conversion counts
    control = rng.binomial(
        increments, baseline_rate,
        size=(n_simulations, n_looks)
    ).cumsum(axis=1)

    treatment = rng.binomial(
        increments, treatment_rate,
        size=(n_simulations, n_looks)
    ).cumsum(axis=1)

    # Vectorised two-proportion z-tests
    pooled = (control + treatment) / (2 * looks)

    standard_error = np.sqrt(
        2 * pooled * (1 - pooled) / looks
    )

    z_scores = np.divide(
        (treatment - control) / looks,
        standard_error,
        out=np.zeros_like(standard_error),
        where=standard_error > 0
    )

    p_values = 2 * norm.sf(np.abs(z_scores))

    # Define monitoring and rejection rules
    final_look = np.arange(n_looks) == n_looks - 1

    methods = {
        "Fixed horizon": (
            (p_values <= alpha) & final_look
        ),
        "Unadjusted peeking": (
            p_values <= alpha
        ),
        "Bonferroni monitoring": (
            p_values <= alpha / n_looks
        )
    }

    rows = []

    for method, crossings in methods.items():

        rejected = crossings.any(axis=1)

        # Identify first significant checkpoint or final sample
        stop_index = np.where(
            rejected,
            crossings.argmax(axis=1),
            n_looks - 1
        )

        rejection_rate = rejected.mean()

        mc_se = np.sqrt(
            rejection_rate * (1 - rejection_rate) /
            n_simulations
        )

        rows.append({
            "method": method,
            "baseline_rate": baseline_rate,
            "treatment_rate": treatment_rate,
            "n_simulations": n_simulations,
            "n_looks": n_looks,
            "n_per_arm": n_per_arm,
            "alpha": alpha,
            "rejection_rate": rejection_rate,
            "mc_se": mc_se,
            "mean_n_per_arm": looks[stop_index].mean(),
            "early_stop_rate": (
                stop_index < n_looks - 1
            ).mean()
        })

    return pd.DataFrame(rows)
