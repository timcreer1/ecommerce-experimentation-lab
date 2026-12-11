
#------------------------------------------------------------------------------
# Streamlit application integration tests
#------------------------------------------------------------------------------
from pathlib import Path
import os
import shutil

import pandas as pd
import pytest

from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_PIPELINE_INTEGRATION") != "1",
    reason="Enable with RUN_PIPELINE_INTEGRATION=1"
)

PAGES = [
    "Executive overview",
    "Experiment health",
    "Statistical inference",
    "Advanced experimentation",
    "Commercial simulator"
]


#------------------------------------------------------------------------------
# Verify each application page renders successfully
#------------------------------------------------------------------------------
@pytest.mark.parametrize("page", PAGES)
def test_application_page(pipeline_dir, page):

    app_path = pipeline_dir / "app/streamlit_app.py"

    at = AppTest.from_file(
        str(app_path), default_timeout=30
    ).run()

    assert not at.exception

    at.sidebar.radio[0].set_value(page).run()

    assert not at.exception
    assert not at.error
    assert at.title[0].value == page


#------------------------------------------------------------------------------
# Verify commercial simulator responds to user input
#------------------------------------------------------------------------------
def test_commercial_simulator(pipeline_dir):

    app_path = pipeline_dir / "app/streamlit_app.py"

    at = AppTest.from_file(
        str(app_path), default_timeout=30
    ).run()

    at.sidebar.radio[0].set_value(
        "Commercial simulator"
    ).run()

    at.selectbox(key="campaign").set_value(
        "Mens E-Mail"
    ).run()

    at.number_input(key="audience").set_value(
        200000
    ).run()

    at.slider(key="margin").set_value(50).run()

    at.number_input(key="cost").set_value(0.10).run()
    at.number_input(key="fixed_cost").set_value(0.0).run()

    assert not at.exception

    revenue = pd.read_csv(
        pipeline_dir / "outputs/tables/bootstrap_revenue_results.csv"
    ).set_index("treatment")

    effect = revenue.loc["Mens E-Mail", "absolute_effect"]

    expected = 200000 * (effect * 0.50 - 0.10)

    metrics = {
        metric.label: metric.value
        for metric in at.metric
    }

    assert metrics["Net contribution"] == f"${expected:,.0f}"


#------------------------------------------------------------------------------
# Verify missing pipeline outputs are handled gracefully
#------------------------------------------------------------------------------
def test_missing_pipeline_outputs(tmp_path):

    for folder in ["app", "src"]:
        shutil.copytree(
            PROJECT_DIR / folder,
            tmp_path / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )

    at = AppTest.from_file(
        str(tmp_path / "app/streamlit_app.py"),
        default_timeout=30
    ).run()

    assert not at.exception
    assert len(at.error) == 1

    assert "Analytical outputs unavailable" in at.error[0].value
