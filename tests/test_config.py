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
detector: {name: yolo26s-seed42, weights: outputs/models/candidates/yolo26s-seed42.pt, weights_sha256: f6e4aa7c341312f08121fec77809e697c6a77b1f6bb81f18735289bfa990d1f9, selection: best_detection_accuracy}
baselines:
  yolo_per_frame: {temporal_association: false, selection: highest_confidence, parameter_provenance: fixed_common_detection_protocol}
trackers: [kcf, bytetrack, botsort, ocsort, tracktrack]
protocol:
  version: official-defaults-v1
  evaluation_scope: full_tracking_dataset
  result_status: official_defaults_full_test
  parameter_provenance: official_implementation_defaults
  tuning_on_evaluation_sequences: false
evaluation_sequences: [video01, video02, video03, video04, video05, video06, video07, video08, video09, video10, video11, video12, video13, video14, video15, video16, video17, video18, video19, video20]
runtime: {imgsz: 640, device: 0, max_frames: 0, detection_confidence: 0.10, mot_output_mode: highest_confidence_official_track}
implementation_defaults:
  kcf:
    library: opencv
    version: 4.13.0
    initialization: first_yolo_detection
    reacquisition: false
    parameters: {detect_thresh: 0.5}
  bytetrack: {library: ultralytics, version: 8.4.86, config: bytetrack.yaml, parameters: {tracker_type: bytetrack}}
  botsort: {library: ultralytics, version: 8.4.86, config: botsort.yaml, parameters: {tracker_type: botsort}}
  ocsort: {library: ultralytics, version: 8.4.86, config: ocsort.yaml, parameters: {tracker_type: ocsort}}
  tracktrack: {library: ultralytics, version: 8.4.86, config: tracktrack.yaml, parameters: {tracker_type: tracktrack}}
selection_rule:
  priority: [success_auc, fps, bad_rate_iou20]
  directions: [max, max, min]
showcase_selection:
  source: best_tracker_full_test
  metric: success_auc
  tie_breakers: [mean_iou, bad_rate_iou20, sequence]
  ranks: [1, 7, 14, 20]
  labels: [best, middle_high, middle_low, worst]
yolo_version_showcase_selection:
  source: yolo_per_frame_baseline_full_test
  metric: success_auc
  tie_breakers: [mean_iou, bad_rate_iou20, sequence]
  ranks: [1, 7, 14, 20]
  labels: [best, middle_high, middle_low, worst]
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
    assert len(validate_tracking_config(load_config(path))["evaluation_sequences"]) == 20


def test_tracking_config_validates_per_frame_yolo_baseline(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace("selection: highest_confidence", "selection: temporal_nearest"),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="selection must be 'highest_confidence'"):
        validate_tracking_config(load_config(path))


def test_tracking_config_rejects_all_legacy_split_and_search_fields(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG + "test_sequences: [video02]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not define"):
        validate_tracking_config(load_config(path))


def test_tracking_config_rejects_preselected_showcase_sequences(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG + "showcase_sequences: [video01]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must not define"):
        validate_tracking_config(load_config(path))


def test_tracking_config_requires_official_default_output_mode(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace(
            "mot_output_mode: highest_confidence_official_track",
            "mot_output_mode: single_target",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="highest_confidence_official_track"):
        validate_tracking_config(load_config(path))


def test_tracking_config_rejects_kcf_reacquisition(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace("reacquisition: false", "reacquisition: true"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disable reacquisition"):
        validate_tracking_config(load_config(path))


def test_tracking_config_requires_fixed_showcase_ranks(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(TRACKING_CONFIG.replace("ranks: [1, 7, 14, 20]", "ranks: [1, 10, 11, 20]"), encoding="utf-8")

    with pytest.raises(ValueError, match=r"ranks \[1, 7, 14, 20\]"):
        validate_tracking_config(load_config(path))


def test_tracking_config_requires_yolo_versions_to_follow_baseline_ranking(tmp_path: Path):
    path = tmp_path / "tracking.yaml"
    path.write_text(
        TRACKING_CONFIG.replace(
            "source: yolo_per_frame_baseline_full_test",
            "source: optimized_version_full_test",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="yolo_per_frame baseline"):
        validate_tracking_config(load_config(path))


def test_tracking_config_allows_future_guarded_version_numbers():
    config = load_config(Path(__file__).parents[1] / "config/experiments/tracking.yaml")
    config["deployment"]["yolo_guarded"]["version"] = "v2"

    assert validate_tracking_config(config)["deployment"]["yolo_guarded"]["version"] == "v2"
