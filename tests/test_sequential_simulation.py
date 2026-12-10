
import pandas as pd
import pytest

from src.sequential_simulation import simulate_monitoring


def test_simulation_reproducibility():
    first = simulate_monitoring(n_simulations=500)
    second = simulate_monitoring(n_simulations=500)

    pd.testing.assert_frame_equal(first, second)


def test_single_look_equivalence():
    results = simulate_monitoring(
        n_looks=1, n_simulations=1000
    )

    assert results["rejection_rate"].nunique() == 1
    assert results["early_stop_rate"].eq(0).all()


def test_monitoring_rejection_order():
    results = simulate_monitoring(
        n_simulations=2000
    ).set_index("method")

    naive_rate = results.loc[
        "Unadjusted peeking", "rejection_rate"
    ]

    fixed_rate = results.loc[
        "Fixed horizon", "rejection_rate"
    ]

    corrected_rate = results.loc[
        "Bonferroni monitoring", "rejection_rate"
    ]

    assert naive_rate >= fixed_rate
    assert naive_rate >= corrected_rate


def test_stopping_sample_bounds():
    results = simulate_monitoring(
        n_per_arm=1000,
        n_looks=10,
        n_simulations=500
    )

    assert results["mean_n_per_arm"].between(
        100, 1000
    ).all()

    fixed = results.loc[
        results["method"].eq("Fixed horizon")
    ].iloc[0]

    assert fixed["mean_n_per_arm"] == 1000
    assert fixed["early_stop_rate"] == 0


def test_invalid_conversion_probability():
    with pytest.raises(ValueError):
        simulate_monitoring(treatment_rate=1.2)


def test_invalid_monitoring_checkpoints():
    with pytest.raises(ValueError):
        simulate_monitoring(n_per_arm=100, n_looks=101)
