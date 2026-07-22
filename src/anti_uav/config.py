"""Configuration loading and validation."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml


DETECTION_MODELS = {"yolo11n", "yolo26n", "yolo26s"}
TRACKERS = {"kcf", "bytetrack", "botsort", "ocsort", "tracktrack"}
TRACKING_BASELINES = {"yolo_per_frame"}


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return value


def require_range(config: dict[str, Any], key: str, minimum: float, maximum: float) -> None:
    if key not in config:
        raise ValueError(f"Missing config field: {key}")
    raw = config[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{key} must be numeric")
    value = float(raw)
    if not minimum <= value <= maximum:
        raise ValueError(f"{key}={value} outside [{minimum}, {maximum}]")


def _require_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _require_string_list(config: dict[str, Any], key: str, *, allow_empty: bool = False) -> list[str]:
    value = config.get(key)
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{key} must be a list of non-empty strings")
    if not allow_empty and not value:
        raise ValueError(f"{key} must not be empty")
    if len(value) != len(set(value)):
        raise ValueError(f"{key} contains duplicate values")
    return value


def _require_positive_int(config: dict[str, Any], key: str, *, allow_zero: bool = False) -> int:
    if key not in config or isinstance(config[key], bool) or not isinstance(config[key], int):
        raise ValueError(f"{key} must be an integer")
    value = config[key]
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return value


def validate_detection_config(config: dict[str, Any]) -> dict[str, Any]:
    models = _require_string_list(config, "models")
    unsupported = sorted(set(models) - DETECTION_MODELS)
    if unsupported:
        raise ValueError(f"models contains unsupported candidates: {unsupported}")
    for key in ("imgsz", "epochs", "batch"):
        _require_positive_int(config, key)
    _require_positive_int(config, "patience", allow_zero=True)
    _require_positive_int(config, "seed", allow_zero=True)
    if int(config["imgsz"]) < 128:
        raise ValueError("imgsz must be >= 128")
    additional_seeds = config.get("additional_seeds", [])
    if not isinstance(additional_seeds, list) or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in additional_seeds
    ):
        raise ValueError("additional_seeds must be a list of non-negative integers")
    if len(additional_seeds) != len(set(additional_seeds)) or config["seed"] in additional_seeds:
        raise ValueError("additional_seeds must be unique and must not repeat seed")
    if not isinstance(config.get("device"), (str, int)) or isinstance(config.get("device"), bool):
        raise ValueError("device must be a string or integer")
    if not isinstance(config.get("optimizer"), str) or not config["optimizer"]:
        raise ValueError("optimizer must be a non-empty string")
    for key in ("amp", "deterministic", "standard_online_augmentation"):
        if not isinstance(config.get(key), bool):
            raise ValueError(f"{key} must be boolean")
    _require_positive_int(config, "close_mosaic", allow_zero=True)
    if config["close_mosaic"] > config["epochs"]:
        raise ValueError("close_mosaic must not exceed epochs")
    limits = _require_mapping(config, "limits")
    for key in ("parameters", "artifact_bytes", "detection_fps_batch1", "pipeline_fps", "peak_vram_bytes"):
        require_range(limits, key, 0, float("inf"))
    evaluation = _require_mapping(config, "evaluation")
    for key in ("samples", "warmup", "size_samples"):
        _require_positive_int(evaluation, key, allow_zero=key == "warmup")
    return config


def validate_tracking_config(config: dict[str, Any]) -> dict[str, Any]:
    detector = _require_mapping(config, "detector")
    expected_detector = {
        "name": "yolo26s-seed42",
        "weights": "outputs/models/candidates/yolo26s-seed42.pt",
        "weights_sha256": "f6e4aa7c341312f08121fec77809e697c6a77b1f6bb81f18735289bfa990d1f9",
        "selection": "best_detection_accuracy",
    }
    if detector != expected_detector:
        raise ValueError(f"detector must exactly match {expected_detector}")
    trackers = _require_string_list(config, "trackers")
    unsupported = sorted(set(trackers) - TRACKERS)
    if unsupported:
        raise ValueError(f"trackers contains unsupported algorithms: {unsupported}")
    if len(trackers) != len(TRACKERS) or set(trackers) != TRACKERS:
        raise ValueError(f"trackers must contain every official comparison tracker: {sorted(TRACKERS)}")
    baselines = config.get("baselines", {})
    if not isinstance(baselines, dict):
        raise ValueError("baselines must be a mapping")
    unsupported_baselines = sorted(set(baselines) - TRACKING_BASELINES)
    if unsupported_baselines:
        raise ValueError(f"baselines contains unsupported methods: {unsupported_baselines}")
    if set(baselines) != TRACKING_BASELINES:
        raise ValueError("baselines must contain yolo_per_frame")
    for name, baseline in baselines.items():
        if not isinstance(baseline, dict):
            raise ValueError(f"baselines.{name} must be a mapping")
        expected = {"temporal_association", "selection", "parameter_provenance"}
        if set(baseline) != expected:
            raise ValueError(f"baselines.{name} fields must be {sorted(expected)}")
        if baseline["temporal_association"] is not False:
            raise ValueError(f"baselines.{name}.temporal_association must be false")
        if baseline["selection"] != "highest_confidence":
            raise ValueError(f"baselines.{name}.selection must be 'highest_confidence'")
        if baseline["parameter_provenance"] != "fixed_common_detection_protocol":
            raise ValueError(
                f"baselines.{name}.parameter_provenance must be 'fixed_common_detection_protocol'"
            )
    legacy_fields = {
        "validation_sequences",
        "test_sequences",
        "showcase_sequences",
        "mot_grid",
        "kcf_grid",
        "frozen_parameters",
    }
    if legacy_fields.intersection(config):
        raise ValueError(
            "official-default protocol must not define validation/test/showcase sequences, search grids, or frozen_parameters"
        )
    evaluation = _require_string_list(config, "evaluation_sequences")
    expected_evaluation = [f"video{index:02d}" for index in range(1, 21)]
    if evaluation != expected_evaluation:
        raise ValueError("evaluation_sequences must be exactly video01 through video20")
    protocol = _require_mapping(config, "protocol")
    expected_protocol = {
        "version": "official-defaults-v1",
        "evaluation_scope": "full_tracking_dataset",
        "result_status": "official_defaults_full_test",
        "parameter_provenance": "official_implementation_defaults",
        "tuning_on_evaluation_sequences": False,
    }
    if protocol != expected_protocol:
        raise ValueError(f"protocol must exactly match {expected_protocol}")
    runtime = _require_mapping(config, "runtime")
    if _require_positive_int(runtime, "imgsz") != 640:
        raise ValueError("runtime.imgsz must be 640 for the fixed common inference protocol")
    if _require_positive_int(runtime, "max_frames", allow_zero=True) != 0:
        raise ValueError("runtime.max_frames must be 0 for the full 20-sequence official evaluation")
    require_range(runtime, "detection_confidence", 0, 1)
    if not math.isclose(float(runtime["detection_confidence"]), 0.10):
        raise ValueError("runtime.detection_confidence must be the official model.track default 0.10")
    if not isinstance(runtime.get("device"), (str, int)):
        raise ValueError("runtime.device must be a string or integer")
    if runtime.get("mot_output_mode") != "highest_confidence_official_track":
        raise ValueError("runtime.mot_output_mode must be 'highest_confidence_official_track'")

    defaults = _require_mapping(config, "implementation_defaults")
    if set(defaults) != set(trackers):
        raise ValueError("implementation_defaults must contain exactly the enabled trackers")
    for algorithm in trackers:
        entry = _require_mapping(defaults, algorithm)
        parameters = _require_mapping(entry, "parameters")
        if not parameters:
            raise ValueError(f"implementation_defaults.{algorithm}.parameters must not be empty")
        if algorithm == "kcf":
            required = {"library", "version", "initialization", "reacquisition", "parameters"}
            if set(entry) != required:
                raise ValueError(f"implementation_defaults.kcf fields must be {sorted(required)}")
            if entry["library"] != "opencv" or entry["initialization"] != "first_yolo_detection":
                raise ValueError("KCF must use OpenCV defaults with first_yolo_detection initialization")
            if entry["reacquisition"] is not False:
                raise ValueError("official KCF protocol must disable reacquisition")
        else:
            required = {"library", "version", "config", "parameters"}
            if set(entry) != required:
                raise ValueError(f"implementation_defaults.{algorithm} fields must be {sorted(required)}")
            if entry["library"] != "ultralytics" or entry["config"] != f"{algorithm}.yaml":
                raise ValueError(f"{algorithm} must use its Ultralytics official YAML")
            if parameters.get("tracker_type") != algorithm:
                raise ValueError(f"implementation_defaults.{algorithm}.parameters.tracker_type must be {algorithm!r}")

    showcase = _require_mapping(config, "showcase_selection")
    expected_showcase_fields = {"source", "metric", "tie_breakers", "ranks", "labels"}
    if set(showcase) != expected_showcase_fields:
        raise ValueError(f"showcase_selection fields must be {sorted(expected_showcase_fields)}")
    if showcase["source"] != "best_tracker_full_test" or showcase["metric"] != "success_auc":
        raise ValueError("showcase_selection must use the best tracker full-test Success AUC ranking")
    if showcase["tie_breakers"] != ["mean_iou", "bad_rate_iou20", "sequence"]:
        raise ValueError("showcase_selection.tie_breakers must be [mean_iou, bad_rate_iou20, sequence]")
    if showcase["ranks"] != [1, 7, 14, 20] or showcase["labels"] != ["best", "middle_high", "middle_low", "worst"]:
        raise ValueError("showcase_selection must select ranks [1, 7, 14, 20] with the fixed labels")
    if len(evaluation) < max(showcase["ranks"]):
        raise ValueError("evaluation_sequences does not contain enough sequences for showcase ranks")
    yolo_showcase = _require_mapping(config, "yolo_version_showcase_selection")
    if set(yolo_showcase) != expected_showcase_fields:
        raise ValueError(
            f"yolo_version_showcase_selection fields must be {sorted(expected_showcase_fields)}"
        )
    if (
        yolo_showcase["source"] != "yolo_per_frame_baseline_full_test"
        or yolo_showcase["metric"] != "success_auc"
    ):
        raise ValueError(
            "yolo_version_showcase_selection must use the yolo_per_frame baseline "
            "full-test Success AUC ranking"
        )
    if yolo_showcase["tie_breakers"] != ["mean_iou", "bad_rate_iou20", "sequence"]:
        raise ValueError(
            "yolo_version_showcase_selection.tie_breakers must be "
            "[mean_iou, bad_rate_iou20, sequence]"
        )
    if yolo_showcase["ranks"] != [1, 7, 14, 20] or yolo_showcase["labels"] != [
        "best",
        "middle_high",
        "middle_low",
        "worst",
    ]:
        raise ValueError(
            "yolo_version_showcase_selection must select ranks [1, 7, 14, 20] "
            "with the fixed labels"
        )
    deployment = config.get("deployment")
    if deployment is not None:
        if not isinstance(deployment, dict) or set(deployment) != {"yolo_guarded"}:
            raise ValueError("deployment must contain only yolo_guarded")
        guarded = _require_mapping(deployment, "yolo_guarded")
        if set(guarded) != {"version", "base", "parameters"}:
            raise ValueError("deployment.yolo_guarded fields must be version, base, and parameters")
        version = guarded["version"]
        if (
            not isinstance(version, str)
            or not version.startswith("v")
            or not version[1:].isdigit()
            or int(version[1:]) < 1
            or guarded["base"] != "yolo_per_frame"
        ):
            raise ValueError(
                "deployment.yolo_guarded must use a positive vN version based on yolo_per_frame"
            )
        guarded_parameters = _require_mapping(guarded, "parameters")
        expected_guarded_parameters = {
            "acquisition_confidence",
            "tracking_confidence",
            "reacquisition_confidence",
            "confirmation_frames",
            "edge_margin_ratio",
            "edge_acquisition_confidence",
            "edge_confirmation_frames",
            "max_center_shift_ratio",
            "min_area_ratio",
            "max_area_ratio",
            "max_aspect_ratio_change",
            "max_lost_frames",
        }
        if set(guarded_parameters) != expected_guarded_parameters:
            raise ValueError(
                "deployment.yolo_guarded.parameters must contain the complete guarded parameter set"
            )
        for key in (
            "acquisition_confidence",
            "tracking_confidence",
            "reacquisition_confidence",
            "edge_margin_ratio",
            "edge_acquisition_confidence",
            "max_center_shift_ratio",
            "min_area_ratio",
        ):
            require_range(guarded_parameters, key, 0, 1)
        for key in ("max_area_ratio", "max_aspect_ratio_change"):
            require_range(guarded_parameters, key, 1, float("inf"))
        for key in ("confirmation_frames", "edge_confirmation_frames", "max_lost_frames"):
            _require_positive_int(guarded_parameters, key)
        if guarded_parameters["tracking_confidence"] > guarded_parameters["acquisition_confidence"]:
            raise ValueError("tracking_confidence must not exceed acquisition_confidence")
        if guarded_parameters["acquisition_confidence"] > guarded_parameters["reacquisition_confidence"]:
            raise ValueError("reacquisition_confidence must be at least acquisition_confidence")
    rule = _require_mapping(config, "selection_rule")
    expected = ["success_auc", "fps", "bad_rate_iou20"]
    if rule.get("priority") != expected:
        raise ValueError(f"selection_rule.priority must be {expected}")
    if rule.get("directions") != ["max", "max", "min"]:
        raise ValueError("selection_rule.directions must be ['max', 'max', 'min']")
    return config


def validate_experiment(config: dict[str, Any]) -> dict[str, Any]:
    """Backward-compatible alias for detection configuration validation."""
    return validate_detection_config(config)
