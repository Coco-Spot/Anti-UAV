from pathlib import Path

import pytest

from anti_uav.config import load_config, validate_experiment


def test_load_and_validate_experiment(tmp_path: Path):
    path = tmp_path / "experiment.yaml"
    path.write_text("imgsz: 640\nepochs: 40\nbatch: 8\npatience: 8\nseed: 42\n", encoding="utf-8")
    assert validate_experiment(load_config(path))["imgsz"] == 640


def test_missing_experiment_field_fails():
    with pytest.raises(ValueError, match="Missing experiment field"):
        validate_experiment({"imgsz": 640})

