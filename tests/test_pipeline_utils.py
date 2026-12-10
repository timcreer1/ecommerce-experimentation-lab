import hashlib
import json

import pandas as pd

from src import pipeline_utils as utils


def test_sha256(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_bytes(b"experiment")

    expected = hashlib.sha256(b"experiment").hexdigest()

    assert utils.calculate_sha256(path) == expected


def test_save_table(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "TABLE_DIR", tmp_path)

    df = pd.DataFrame({"customer": [1, 2], "conversion": [0, 1]})

    utils.save_table(df, "test.csv")

    result = pd.read_csv(tmp_path / "test.csv")

    pd.testing.assert_frame_equal(df, result)


def test_save_json(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "TABLE_DIR", tmp_path)

    data = {"status": "success", "rows": 64000}

    utils.save_json(data, "test.json")

    with open(tmp_path / "test.json") as f:
        assert json.load(f) == data


def test_load_config(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "CONFIG_DIR", tmp_path)

    path = tmp_path / "experiment.json"
    path.write_text('{"alpha": 0.05}')

    assert utils.load_config("experiment.json")["alpha"] == 0.05