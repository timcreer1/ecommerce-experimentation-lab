
import numpy as np
import pandas as pd
import pytest

from src.statistical_tests import (
    compare_proportions,
    compare_means,
    build_experiment_results
)


#------------------------------------------------------------------------------
# Binary outcome tests
#------------------------------------------------------------------------------
def test_identical_conversion_rates():
    control = [0, 0, 1, 1]
    treatment = [0, 0, 1, 1]

    result = compare_proportions(control, treatment)

    assert result["absolute_effect"] == pytest.approx(0)
    assert result["p_value"] == pytest.approx(1)


def test_absolute_and_relative_uplift():
    control = [1] * 10 + [0] * 90
    treatment = [1] * 20 + [0] * 80

    result = compare_proportions(control, treatment)

    assert result["control_mean"] == pytest.approx(0.10)
    assert result["treatment_mean"] == pytest.approx(0.20)
    assert result["absolute_effect"] == pytest.approx(0.10)
    assert result["relative_effect"] == pytest.approx(1.00)


def test_negative_treatment_effect():
    control = [1] * 20 + [0] * 80
    treatment = [1] * 10 + [0] * 90

    result = compare_proportions(control, treatment)

    assert result["absolute_effect"] == pytest.approx(-0.10)
    assert result["relative_effect"] == pytest.approx(-0.50)


def test_zero_control_conversion():
    control = [0] * 100
    treatment = [1] * 10 + [0] * 90

    result = compare_proportions(control, treatment)

    assert np.isnan(result["relative_effect"])
    assert result["absolute_effect"] == pytest.approx(0.10)


def test_invalid_binary_outcomes():
    with pytest.raises(ValueError, match="binary"):
        compare_proportions([0, 1, 2], [0, 1, 1])


def test_conversion_interval_contains_effect():
    result = compare_proportions(
        [1] * 10 + [0] * 90,
        [1] * 20 + [0] * 80
    )

    assert result["ci_lower"] <= result["absolute_effect"]
    assert result["ci_upper"] >= result["absolute_effect"]


#------------------------------------------------------------------------------
# Continuous outcome tests
#------------------------------------------------------------------------------
def test_mean_difference():
    result = compare_means(
        [0, 10, 20, 30],
        [10, 20, 30, 40]
    )

    assert result["absolute_effect"] == pytest.approx(10)
    assert result["relative_effect"] == pytest.approx(10 / 15)


def test_equal_revenue_means():
    values = [0, 0, 10, 20]

    result = compare_means(values, values)

    assert result["absolute_effect"] == pytest.approx(0)
    assert result["p_value"] == pytest.approx(1)


def test_revenue_interval_contains_effect():
    result = compare_means(
        [0, 10, 20, 30],
        [10, 20, 30, 40]
    )

    assert result["ci_lower"] <= result["absolute_effect"]
    assert result["ci_upper"] >= result["absolute_effect"]


def test_missing_outcomes():
    with pytest.raises(ValueError, match="non-finite"):
        compare_means([1, np.nan, 3], [1, 2, 3])


def test_zero_variance_revenue():
    with pytest.raises(ValueError, match="variance"):
        compare_means([0, 0, 0], [0, 0, 0])


#------------------------------------------------------------------------------
# Multiple comparison correction
#------------------------------------------------------------------------------
def test_primary_multiple_comparison_correction():
    df = pd.DataFrame({
        "segment": ["Control"] * 100 +
                   ["Treatment A"] * 100 +
                   ["Treatment B"] * 100,
        "conversion": (
            [1] * 10 + [0] * 90 +
            [1] * 20 + [0] * 80 +
            [1] * 15 + [0] * 85
        )
    })

    df["visit"] = df["conversion"]
    df["spend"] = df["conversion"] * 50.0

    results = build_experiment_results(
        df, "Control", ["Treatment A", "Treatment B"]
    )

    primary = results.loc[results["metric_role"].eq("primary")]
    secondary = results.loc[results["metric_role"].eq("secondary")]

    assert len(results) == 6
    assert len(primary) == 2

    assert primary["adjusted_p_value"].notna().all()

    assert (
        primary["adjusted_p_value"] >= primary["p_value"]
    ).all()

    assert secondary["adjusted_p_value"].isna().all()
    assert secondary["reject_null_adjusted"].isna().all()
