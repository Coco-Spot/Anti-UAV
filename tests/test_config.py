from pathlib import Path

import pytest

from anti_uav.config import load_config, validate_detection_config, validate_tracking_config


DETECTION_CONFIG = """\
models: [yolo11n]
imgsz: 640
epochs: 10
batch: 8
patience: 8
device: 0
seed: 42
additional_seeds: []
optimizer: auto
amp: true
deterministic: true
standard_online_augmentation: true
close_mosaic: 3
limits:
  parameters: 10100000
  artifact_bytes: 26214400
  detection_fps_batch1: 30
  pipeline_fps: 25
  peak_vram_bytes: 4294967296
evaluation:
  samples: 500
  warmup: 50
  size_samples: 1000
"""


TRACKING_CONFIG = """\
detectors: top_2_validation_pareto
trackers: [kcf]
validation_sequences: [video04]
test_sequences: [video01]
showcase_sequences: [video01]
runtime: {imgsz: 640, device: 0, max_frames: 0}
mot_grid:
  track_high_thresh: [0.25]
  new_track_thresh: [0.25]
  track_buffer: [30]
kcf_grid:
  reacquire_interval: [30]
  lost_min_conf: [0.35]
  max_center_shift_ratio: [0.28]
frozen_parameters: {}
selection_rule:
  priority: [success_auc, fps, bad_rate_iou20]
  directions: [max, max, min]
"""


def test_load_and_validate_detection_config(tmp_path: Path):
    path = tmp_path / "detection.yaml"
    path.write_text(DETECTION_CONFIG, encoding="utf-8")
    assert validate_detection_config(load_config(path))["imgsz"] == 640


def test_detection_config_requires_evaluation_budget(tmp_path: Path):
    path = tmp_path / "detection.yaml"
    path.write_text(DETECTION_CONFIG.replace("evaluation:", "missing_evaluation:"), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation must be a mapping"):
        validate_detection_config(load_config(path))


def test_load_and_validate_tracking_config(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG, encoding="utf-8")
    assert validate_tracking_config(load_config(path))["test_sequences"] == ["video01"]


def test_tracking_config_rejects_validation_test_overlap(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG.replace("test_sequences: [video01]", "test_sequences: [video04]"), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        validate_tracking_config(load_config(path))


def test_tracking_config_rejects_incomplete_frozen_parameters(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace("frozen_parameters: {}", "frozen_parameters: {kcf: {reacquire_interval: 30}}"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fields must be"):
        validate_tracking_config(load_config(path))
