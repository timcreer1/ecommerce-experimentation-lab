
import numpy as np
import pytest

from src.commercial_analysis import campaign_impact


def test_known_campaign_contribution():
    result = campaign_impact(
        0.8, 0.5, 1.1, 100000, 0.5, 0.1
    )

    assert result["incremental_revenue"] == pytest.approx(80000)
    assert result["total_campaign_cost"] == pytest.approx(10000)
    assert result["net_contribution"] == pytest.approx(30000)
    assert result["campaign_roi"] == pytest.approx(3.0)


def test_break_even_cost():
    result = campaign_impact(
        0.8, 0.5, 1.1, 100000, 0.5, 0.4
    )

    assert result["break_even_cost_per_customer"] == pytest.approx(0.4)
    assert result["net_contribution"] == pytest.approx(0)


def test_contribution_confidence_interval():
    result = campaign_impact(
        0.8, 0.5, 1.1, 100000, 0.5, 0.1
    )

    assert result["contribution_ci_lower"] == pytest.approx(15000)
    assert result["contribution_ci_upper"] == pytest.approx(45000)


def test_fixed_campaign_cost():
    result = campaign_impact(
        0.8, 0.5, 1.1, 100000, 0.5, 0.1,
        fixed_cost=5000
    )

    assert result["net_contribution"] == pytest.approx(25000)
    assert result["break_even_cost_per_customer"] == pytest.approx(0.35)


def test_zero_campaign_cost():
    result = campaign_impact(
        0.8, 0.5, 1.1, 100000, 0.5, 0
    )

    assert np.isnan(result["campaign_roi"])


def test_negative_contribution():
    result = campaign_impact(
        0.8, 0.5, 1.1, 100000, 0.5, 0.6
    )

    assert result["net_contribution"] < 0
    assert not result["positive_contribution"]


def test_invalid_contribution_margin():
    with pytest.raises(ValueError, match="margin"):
        campaign_impact(
            0.8, 0.5, 1.1, 100000, 1.2, 0.1
        )


def test_invalid_campaign_cost():
    with pytest.raises(ValueError, match="cost"):
        campaign_impact(
            0.8, 0.5, 1.1, 100000, 0.5, -0.1
        )
