#------------------------------------------------------------------------------
# Shared end-to-end pipeline fixture
#------------------------------------------------------------------------------
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def pipeline_dir(tmp_path_factory):

    run_dir = tmp_path_factory.mktemp("pipeline")

    for folder in ["src", "scripts", "config", "sql", "app"]:
        shutil.copytree(
            PROJECT_DIR / folder,
            run_dir / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )

    raw_path = PROJECT_DIR / "data/raw/hillstrom.csv"

    if raw_path.exists():
        target = run_dir / "data/raw/hillstrom.csv"
        target.parent.mkdir(parents=True)
        shutil.copy2(raw_path, target)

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