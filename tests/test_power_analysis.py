import pytest

from src.power_analysis import (
    required_sample_size,
    minimum_detectable_effect
)


def test_larger_effect_requires_smaller_sample():
    small_effect = required_sample_size(0.009, 0.002)
    large_effect = required_sample_size(0.009, 0.004)

    assert large_effect < small_effect


def test_higher_power_requires_larger_sample():
    n_80 = required_sample_size(0.009, 0.003, power=0.80)
    n_90 = required_sample_size(0.009, 0.003, power=0.90)

    assert n_90 > n_80


def test_multiple_comparison_adjustment():
    single = required_sample_size(
        0.009, 0.003, n_comparisons=1
    )

    multiple = required_sample_size(
        0.009, 0.003, n_comparisons=2
    )

    assert multiple > single


def test_sample_size_mde_consistency():
    n = required_sample_size(0.009, 0.003)

    mde = minimum_detectable_effect(0.009, n, n)

    assert mde == pytest.approx(0.003, abs=0.00001)


def test_invalid_conversion_rate():
    with pytest.raises(ValueError):
        required_sample_size(0.95, 0.10)