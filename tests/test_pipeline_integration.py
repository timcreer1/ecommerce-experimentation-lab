
#------------------------------------------------------------------------------
# End-to-end pipeline integration and regression tests
#------------------------------------------------------------------------------
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_PIPELINE_INTEGRATION") != "1",
    reason="Enable with RUN_PIPELINE_INTEGRATION=1"
)


#------------------------------------------------------------------------------
# Execute pipeline in an isolated project directory
#------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pipeline_dir(tmp_path_factory):

    run_dir = tmp_path_factory.mktemp("pipeline")

    for folder in ["src", "scripts", "config", "sql"]:
        shutil.copytree(
            PROJECT_DIR / folder,
            run_dir / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )

    # Reuse the verified local dataset when available
    raw_path = PROJECT_DIR / "data/raw/hillstrom.csv"

    if raw_path.exists():
        target = run_dir / "data/raw/hillstrom.csv"
        target.parent.mkdir(parents=True)
        shutil.copy2(raw_path, target)

    # Otherwise download and verify the public dataset
    result = subprocess.run(
        [
            sys.executable, "-m",
            "scripts.run_analysis", "--download"
        ],
        cwd=run_dir,
        capture_output=True,
        text=True,
        timeout=180
    )

    assert result.returncode == 0, (
        result.stdout + "\n" + result.stderr
    )

    return run_dir


#------------------------------------------------------------------------------
# Validate generated pipeline outputs
#------------------------------------------------------------------------------
def test_pipeline_outputs(pipeline_dir):

    table_dir = pipeline_dir / "outputs/tables"

    expected_tables = {
        "treatment_summary.csv": 3,
        "covariate_balance.csv": 36,
        "experiment_metrics.csv": 3,
        "experiment_results.csv": 6,
        "bootstrap_revenue_results.csv": 2,
        "cuped_results.csv": 6,
        "segment_treatment_effects.csv": 38,
        "interaction_test_results.csv": 12,
        "sequential_simulation_results.csv": 6,
        "direct_campaign_comparison.csv": 3,
        "campaign_scenarios.csv": 24,
        "commercial_base_case.csv": 2,
        "commercial_decision_summary.csv": 6
    }

    for filename, expected_rows in expected_tables.items():
        path = table_dir / filename

        assert path.exists(), f"Missing output: {filename}"
        assert len(pd.read_csv(path)) == expected_rows

    with open(table_dir / "pipeline_run.json") as f:
        metadata = json.load(f)

    assert metadata["status"] == "success"
    assert metadata["customer_records"] == 64000
    assert metadata["random_state"] == 42


#------------------------------------------------------------------------------
# Validate processed data integrity
#------------------------------------------------------------------------------
def test_pipeline_data_integrity(pipeline_dir):

    df = pd.read_parquet(
        pipeline_dir / "data/processed/experiment.parquet"
    )

    assert df.shape == (64000, 13)
    assert df["record_id"].is_unique
    assert df.isna().sum().sum() == 0

    expected_counts = {
        "No E-Mail": 21306,
        "Mens E-Mail": 21307,
        "Womens E-Mail": 21387
    }

    assert df["segment"].value_counts().to_dict() == expected_counts

    with open(pipeline_dir / "outputs/tables/data_quality.json") as f:
        quality = json.load(f)

    assert quality["srm_flag"] is False
    assert quality["srm_pvalue"] == pytest.approx(
        0.9036929575604196
    )

    assert quality["outcome_checks"]["exact_duplicate_rows"] == 6562


#------------------------------------------------------------------------------
# Verify historical statistical and commercial results
#------------------------------------------------------------------------------
def test_pipeline_regression(pipeline_dir):

    table_dir = pipeline_dir / "outputs/tables"
    arms = ["Mens E-Mail", "Womens E-Mail"]

    results = pd.read_csv(
        table_dir / "experiment_results.csv"
    )

    conversion = results.loc[
        results["metric"].eq("conversion")
    ].set_index("treatment")

    np.testing.assert_allclose(
        conversion.loc[arms, "absolute_effect"],
        [0.00680500652, 0.00311105751],
        rtol=0, atol=1e-9
    )

    assert conversion["reject_null_adjusted"].all()

    commercial = pd.read_csv(
        table_dir / "commercial_base_case.csv"
    ).set_index("treatment")

    np.testing.assert_allclose(
        commercial.loc[arms, "net_contribution"],
        [28491.357795, 11220.610797],
        rtol=0, atol=0.01
    )

    interactions = pd.read_csv(
        table_dir / "interaction_test_results.csv"
    )

    assert interactions["p_value"].notna().all()
    assert not interactions["reject_null_adjusted"].any()
