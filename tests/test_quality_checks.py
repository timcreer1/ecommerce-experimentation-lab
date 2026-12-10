
import numpy as np
import pandas as pd
import pytest

from src.quality_checks import (
    calculate_smd,
    validate_experiment
)


#------------------------------------------------------------------------------
# Standardised mean difference tests
#------------------------------------------------------------------------------
def test_identical_distributions():
    values = [1, 2, 3, 4, 5]

    assert calculate_smd(values, values) == pytest.approx(0.0)


def test_positive_mean_difference():
    control = [1, 2, 3]
    treatment = [2, 3, 4]

    assert calculate_smd(control, treatment) == pytest.approx(1.0)


def test_smd_direction():
    control = [1, 2, 3]
    treatment = [2, 3, 4]

    assert calculate_smd(control, treatment) == pytest.approx(
        -calculate_smd(treatment, control)
    )


def test_identical_constant_values():
    assert calculate_smd([1, 1, 1], [1, 1, 1]) == 0.0


def test_different_constant_values():
    assert np.isnan(
        calculate_smd([0, 0, 0], [1, 1, 1])
    )


def test_insufficient_observations():
    with pytest.raises(ValueError):
        calculate_smd([1], [2])


def test_missing_covariate_values():
    with pytest.raises(ValueError):
        calculate_smd([1, np.nan, 3], [2, 3, 4])


#------------------------------------------------------------------------------
# Experiment data validation tests
#------------------------------------------------------------------------------
@pytest.fixture
def sample_experiment():
    return pd.DataFrame({
        "record_id": [1, 2, 3],
        "segment": ["Control", "Treatment", "Treatment"],
        "recency": [1, 2, 3],
        "history": [100.0, 200.0, 300.0],
        "history_segment": ["Low", "Medium", "High"],
        "mens": [1, 0, 1],
        "womens": [0, 1, 1],
        "newbie": [0, 1, 0],
        "zip_code": ["Urban", "Rural", "Urban"],
        "channel": ["Web", "Phone", "Web"],
        "visit": [0, 1, 1],
        "conversion": [0, 0, 1],
        "spend": [0.0, 0.0, 50.0]
    })


def test_valid_experiment(sample_experiment):
    assert validate_experiment(
        sample_experiment,
        ["Control", "Treatment"],
        expected_rows=3
    )


def test_duplicate_record_ids(sample_experiment):
    sample_experiment.loc[1, "record_id"] = 1

    with pytest.raises(ValueError, match="Duplicate"):
        validate_experiment(
            sample_experiment,
            ["Control", "Treatment"],
            expected_rows=3
        )


def test_invalid_treatment_assignment(sample_experiment):
    sample_experiment.loc[1, "segment"] = "Unknown"

    with pytest.raises(ValueError, match="treatment groups"):
        validate_experiment(
            sample_experiment,
            ["Control", "Treatment"],
            expected_rows=3
        )
