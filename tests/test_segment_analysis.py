
import numpy as np
import pandas as pd
import pytest

from src.segment_analysis import (
    segment_effects,
    interaction_test,
    build_interaction_results
)


@pytest.fixture
def synthetic_segments():
    rows = []

    # Treatment effect differs between customer segments
    rates = {
        ("Control", 0): 0.10,
        ("Control", 1): 0.10,
        ("Treatment", 0): 0.10,
        ("Treatment", 1): 0.40
    }

    n = 200

    for (arm, level), rate in rates.items():
        outcomes = [1] * int(n * rate) + [0] * (n - int(n * rate))

        rows.extend([
            {
                "segment": arm,
                "feature": level,
                "conversion": outcome
            }
            for outcome in outcomes
        ])

    return pd.DataFrame(rows)


def test_segment_effects(synthetic_segments):
    results = segment_effects(
        synthetic_segments, "Control", ["Treatment"],
        features=["feature"]
    )

    effects = results.set_index("category_level")["absolute_effect"]

    assert len(results) == 2
    assert effects["0"] == pytest.approx(0.0)
    assert effects["1"] == pytest.approx(0.30)


def test_detect_treatment_interaction(synthetic_segments):
    result = interaction_test(
        synthetic_segments, "Control", "Treatment", "feature"
    )

    assert result["p_value"] < 0.05
    assert result["degrees_freedom"] == 1


def test_no_treatment_interaction(synthetic_segments):
    df = synthetic_segments.copy()

    mask = (
        df["segment"].eq("Treatment") &
        df["feature"].eq(1)
    )

    df.loc[mask, "conversion"] = [1] * 20 + [0] * 180

    result = interaction_test(
        df, "Control", "Treatment", "feature"
    )

    assert result["p_value"] == pytest.approx(1.0)


def test_interaction_multiple_comparison(synthetic_segments):
    df = synthetic_segments.copy()
    df["feature_copy"] = df["feature"]

    results = build_interaction_results(
        df, "Control", ["Treatment"],
        features=["feature", "feature_copy"]
    )

    assert len(results) == 2

    np.testing.assert_array_less(
        results["p_value"],
        results["adjusted_p_value"]
    )

    assert results["reject_null_adjusted"].all()


def test_constant_feature(synthetic_segments):
    synthetic_segments["constant"] = 1

    with pytest.raises(ValueError, match="multiple categories"):
        interaction_test(
            synthetic_segments, "Control", "Treatment", "constant"
        )
