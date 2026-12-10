
import numpy as np
import pandas as pd
import pytest

from src.bootstrap import bootstrap_means, summarise_bootstrap
from src.cuped import analyse_cuped


#------------------------------------------------------------------------------
# Bootstrap inference tests
#------------------------------------------------------------------------------
def test_bootstrap_reproducibility():
    values = [0, 0, 10, 20, 30]

    first = bootstrap_means(values, 1000, 42)
    second = bootstrap_means(values, 1000, 42)

    np.testing.assert_array_equal(first, second)


def test_bootstrap_constant_values():
    result = bootstrap_means([5, 5, 5], 1000)

    np.testing.assert_allclose(result, 5)


def test_bootstrap_invalid_values():
    with pytest.raises(ValueError):
        bootstrap_means([0, np.nan, 10])


def test_bootstrap_known_effect():
    result = summarise_bootstrap(
        [1, 1, 1], [3, 3, 3],
        np.ones(100), np.full(100, 3)
    )

    assert result["absolute_effect"] == pytest.approx(2)
    assert result["ci_lower"] == pytest.approx(2)
    assert result["ci_upper"] == pytest.approx(2)


#------------------------------------------------------------------------------
# CUPED regression adjustment tests
#------------------------------------------------------------------------------
@pytest.fixture
def synthetic_experiment():
    rng = np.random.default_rng(42)

    n = 2000
    history = rng.normal(100, 20, n)

    treatment = np.repeat([0, 1], n // 2)

    spend = (
        10 + 0.5 * history +
        5 * treatment +
        rng.normal(0, 2, n)
    )

    return pd.DataFrame({
        "segment": np.where(treatment == 1, "Treatment", "Control"),
        "history": history,
        "spend": spend
    })


def test_cuped_recovers_effect(synthetic_experiment):
    result = analyse_cuped(
        synthetic_experiment, "Control", ["Treatment"]
    ).iloc[0]

    assert result["adjusted_effect"] == pytest.approx(5, abs=0.3)


def test_cuped_reduces_variance(synthetic_experiment):
    result = analyse_cuped(
        synthetic_experiment, "Control", ["Treatment"]
    ).iloc[0]

    assert result["adjusted_se"] < result["raw_se"]
    assert result["variance_reduction"] > 0


def test_cuped_constant_covariate(synthetic_experiment):
    synthetic_experiment["history"] = 100

    with pytest.raises(ValueError, match="rank deficient"):
        analyse_cuped(
            synthetic_experiment, "Control", ["Treatment"]
        )
