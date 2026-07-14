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
protocol:
  version: benchmark
  evaluation_scope: full_tracking_dataset
  result_status: descriptive_full_dataset
  parameter_provenance: legacy_validation_search
  parameter_provenance_sequences: [video04]
evaluation_sequences: [video01, video04]
showcase_sequences: [video01]
runtime: {imgsz: 640, device: 0, max_frames: 0}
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
    assert validate_tracking_config(load_config(path))["evaluation_sequences"] == ["video01", "video04"]


def test_tracking_config_rejects_legacy_split_fields_in_full_dataset_protocol(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG + "test_sequences: [video02]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not define"):
        validate_tracking_config(load_config(path))


def test_tracking_config_requires_showcase_to_be_evaluated(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG.replace("showcase_sequences: [video01]", "showcase_sequences: [video20]"), encoding="utf-8")
    with pytest.raises(ValueError, match="subset of evaluation_sequences"):
        validate_tracking_config(load_config(path))


def test_tracking_config_requires_settings_for_single_target_mode(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace(
            "runtime: {imgsz: 640, device: 0, max_frames: 0}",
            "runtime: {imgsz: 640, device: 0, max_frames: 0, mot_output_mode: single_target}",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="single_target config is required"):
        validate_tracking_config(load_config(path))


def test_tracking_config_rejects_incomplete_frozen_parameters(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace("frozen_parameters: {}", "frozen_parameters: {kcf: {reacquire_interval: 30}}"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="fields must be"):
        validate_tracking_config(load_config(path))


def test_tracking_config_validates_single_target_shift_expansion(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    single_target = """\
single_target:
  min_confidence: 0.05
  reacquire_confidence: 0.30
  max_center_shift_ratio: 0.15
  max_shift_expansion: 0.5
  min_area_ratio: 0.15
  max_area_ratio: 6.0
  max_aspect_ratio_change: 4.0
  reacquire_confirm_frames: 2
  max_lost_frames: 60
  smoothing_alpha: 0.85
"""
    path.write_text(TRACKING_CONFIG.replace("selection_rule:", f"{single_target}selection_rule:"), encoding="utf-8")

    with pytest.raises(ValueError, match="max_shift_expansion"):
        validate_tracking_config(load_config(path))
