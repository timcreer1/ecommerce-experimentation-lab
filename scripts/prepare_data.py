
#------------------------------------------------------------------------------
# Automated Hillstrom data preparation and validation
#------------------------------------------------------------------------------
import argparse
import csv
import gzip
import hashlib
import logging
import shutil
import urllib.request

import numpy as np
import pandas as pd

from scipy.stats import chisquare

from src.quality_checks import validate_experiment
from src.pipeline_utils import (
    DATA_DIR, load_config, calculate_sha256,
    save_table, save_json, configure_logging
)

RAW_PATH = DATA_DIR / "raw/hillstrom.csv"
PROCESSED_PATH = DATA_DIR / "processed/experiment.parquet"

SOURCE_URL = (
    "https://hillstorm1.s3.us-east-2.amazonaws.com/"
    "hillstorm_no_indices.csv.gz"
)

EXPECTED_MD5 = "a68a81291f53a14f4e29002629803ba3"

EXPECTED_SHA256 = (
    "00a6a868e05a9ffe7382da51629f6d6dce"
    "88c5acfc945e79d314ebc78fd3a2c0"
)

EXPECTED_ROWS = 64000

BINARY_COLS = [
    "mens", "womens", "newbie", "visit", "conversion"
]


#------------------------------------------------------------------------------
# Download and verify the original source
#------------------------------------------------------------------------------
def download_data():
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    compressed_path = RAW_PATH.with_suffix(".csv.gz")

    logging.info("Downloading Hillstrom dataset")

    with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
        with open(compressed_path, "wb") as f:
            shutil.copyfileobj(response, f)

    checksum = hashlib.md5(
        compressed_path.read_bytes()
    ).hexdigest()

    if checksum != EXPECTED_MD5:
        raise ValueError("Compressed dataset checksum mismatch")

    with gzip.open(compressed_path, "rb") as source:
        with open(RAW_PATH, "wb") as target:
            shutil.copyfileobj(source, target)

    logging.info("Download completed")


#------------------------------------------------------------------------------
# Validate and prepare the experiment dataset
#------------------------------------------------------------------------------
def prepare_data(download=False):

    if not RAW_PATH.exists():
        if download:
            download_data()
        else:
            raise FileNotFoundError(
                "Dataset missing. Run with --download."
            )

    source_hash = calculate_sha256(RAW_PATH)

    if source_hash != EXPECTED_SHA256:
        raise ValueError("Raw dataset SHA-256 mismatch")

    config = load_config("experiment.json")

    arms = [config["control"]] + config["treatments"]

    # Validate the original CSV header
    with open(RAW_PATH, newline="") as f:
        header = next(csv.reader(f))

    if len(header) != 12 or len(set(header)) != len(header):
        raise ValueError("Unexpected source schema")

    df = pd.read_csv(RAW_PATH)
    df.columns = df.columns.str.strip().str.lower()

    duplicate_rows = int(df.duplicated().sum())

    # Generate technical record identifiers
    df.insert(0, "record_id", np.arange(1, len(df) + 1))

    validate_experiment(
        df, arms, expected_rows=EXPECTED_ROWS
    )

    if not df[BINARY_COLS].isin([0, 1]).all().all():
        raise ValueError("Invalid binary values")

    numeric_cols = ["recency", "history", "spend"]

    if not np.isfinite(df[numeric_cols].to_numpy()).all():
        raise ValueError("Non-finite numeric values")

    if not df["recency"].between(1, 12).all():
        raise ValueError("Invalid recency")

    if df[["history", "spend"]].lt(0).any().any():
        raise ValueError("Negative spending values")

    outcome_checks = {
        "exact_duplicate_rows": duplicate_rows,
        "missing_outcome_rows": int(
            df[["visit", "conversion", "spend"]]
            .isna().any(axis=1).sum()
        ),
        "purchase_with_zero_spend": int(
            ((df["conversion"] == 1) & (df["spend"] == 0)).sum()
        ),
        "spend_without_purchase": int(
            ((df["conversion"] == 0) & (df["spend"] > 0)).sum()
        ),
        "purchase_without_visit": int(
            ((df["conversion"] == 1) & (df["visit"] == 0)).sum()
        )
    }

    if any(
        value > 0 for key, value in outcome_checks.items()
        if key != "exact_duplicate_rows"
    ):
        raise ValueError("Inconsistent experiment outcomes")

    # Sample ratio mismatch test
    counts = df["segment"].value_counts().reindex(arms)

    ratios = np.asarray(config["allocation_ratio"], dtype=float)
    expected = len(df) * ratios / ratios.sum()

    statistic, pvalue = chisquare(
        counts.to_numpy(), f_exp=expected
    )

    if pvalue < config["srm_alpha"]:
        raise ValueError(f"Sample ratio mismatch: p={pvalue}")

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(PROCESSED_PATH, index=False)

    # Save reproducible validation metadata
    save_json({
        "dataset": "Hillstrom MineThatData email experiment",
        "source_file": RAW_PATH.name,
        "source_sha256": source_hash,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "outcome_checks": outcome_checks,
        "srm_statistic": float(statistic),
        "srm_pvalue": float(pvalue),
        "srm_threshold": config["srm_alpha"],
        "srm_flag": False,
        "original_customer_id_available": False
    }, "data_quality.json")

    logging.info("Validated %s customer records", len(df))
    logging.info("SRM p-value: %.6f", pvalue)
    logging.info("Retained %s identical rows", duplicate_rows)
    logging.info("Saved processed experiment dataset")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--download", action="store_true",
        help="Download dataset if the raw CSV is missing"
    )

    args = parser.parse_args()

    configure_logging()
    prepare_data(download=args.download)
