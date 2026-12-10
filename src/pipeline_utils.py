#------------------------------------------------------------------------------
# Shared pipeline configuration, logging and output utilities
#------------------------------------------------------------------------------
from pathlib import Path
import hashlib
import json
import logging

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
CONFIG_DIR = PROJECT_DIR / "config"
SQL_DIR = PROJECT_DIR / "sql"
TABLE_DIR = PROJECT_DIR / "outputs/tables"
FIGURE_DIR = PROJECT_DIR / "outputs/figures"


def load_config(filename):
    with open(CONFIG_DIR / filename) as f:
        return json.load(f)


def calculate_sha256(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def save_table(df, filename):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    path = TABLE_DIR / filename
    df.to_csv(path, index=False)

    logging.info("Saved %s (%s rows)", filename, len(df))


def save_json(data, filename):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    with open(TABLE_DIR / filename, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )