"""Configuration loading and validation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DETECTION_MODELS = {"yolo11n", "yolo26n", "yolo26s"}
TRACKERS = {"kcf", "bytetrack", "botsort", "ocsort", "tracktrack"}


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


def _validate_grid(
    config: dict[str, Any],
    key: str,
    fields: dict[str, tuple[float, float]],
    *,
    integer_fields: set[str] | None = None,
) -> None:
    grid = _require_mapping(config, key)
    for field, bounds in fields.items():
        values = grid.get(field)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{key}.{field} must be a non-empty list")
        for value in values:
            if integer_fields and field in integer_fields:
                _require_positive_int({field: value}, field)
            else:
                require_range({field: value}, field, *bounds)


def validate_tracking_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("detectors") != "top_2_validation_pareto":
        raise ValueError("detectors must be 'top_2_validation_pareto'")
    trackers = _require_string_list(config, "trackers")
    unsupported = sorted(set(trackers) - TRACKERS)
    if unsupported:
        raise ValueError(f"trackers contains unsupported algorithms: {unsupported}")
    showcase = _require_string_list(config, "showcase_sequences")
    if "evaluation_sequences" in config:
        evaluation = _require_string_list(config, "evaluation_sequences")
        if "validation_sequences" in config or "test_sequences" in config:
            raise ValueError("full-dataset protocol must not define validation_sequences or test_sequences")
        if not set(showcase) <= set(evaluation):
            raise ValueError("showcase_sequences must be a subset of evaluation_sequences")
        protocol = _require_mapping(config, "protocol")
        if not isinstance(protocol.get("version"), str) or not protocol["version"]:
            raise ValueError("protocol.version must be a non-empty string")
        if protocol.get("evaluation_scope") != "full_tracking_dataset":
            raise ValueError("protocol.evaluation_scope must be 'full_tracking_dataset'")
        if protocol.get("result_status") != "descriptive_full_dataset":
            raise ValueError("protocol.result_status must be 'descriptive_full_dataset'")
        if protocol.get("parameter_provenance") != "legacy_validation_search":
            raise ValueError("protocol.parameter_provenance must be 'legacy_validation_search'")
        provenance_sequences = _require_string_list(protocol, "parameter_provenance_sequences")
        if not set(provenance_sequences) <= set(evaluation):
            raise ValueError("protocol.parameter_provenance_sequences must be a subset of evaluation_sequences")
    else:
        # Backward-compatible validation for historical 4-validation/16-test configs.
        validation = _require_string_list(config, "validation_sequences")
        test = _require_string_list(config, "test_sequences")
        overlap = sorted(set(validation) & set(test))
        if overlap:
            raise ValueError(f"validation_sequences and test_sequences overlap: {overlap}")
        if not set(showcase) <= set(test):
            raise ValueError("showcase_sequences must be a subset of test_sequences")
    runtime = _require_mapping(config, "runtime")
    if _require_positive_int(runtime, "imgsz") < 128:
        raise ValueError("runtime.imgsz must be >= 128")
    _require_positive_int(runtime, "max_frames", allow_zero=True)
    if not isinstance(runtime.get("device"), (str, int)):
        raise ValueError("runtime.device must be a string or integer")
    if runtime.get("mot_output_mode", "baseline") not in {"baseline", "single_target"}:
        raise ValueError("runtime.mot_output_mode must be 'baseline' or 'single_target'")
    if runtime.get("mot_output_mode", "baseline") == "single_target" and "single_target" not in config:
        raise ValueError("single_target config is required when runtime.mot_output_mode is 'single_target'")
    if "evaluation_sequences" not in config:
        _validate_grid(
            config,
            "mot_grid",
            {"track_high_thresh": (0, 1), "new_track_thresh": (0, 1), "track_buffer": (1, float("inf"))},
            integer_fields={"track_buffer"},
        )
        _validate_grid(
            config,
            "kcf_grid",
            {"reacquire_interval": (1, float("inf")), "lost_min_conf": (0, 1), "max_center_shift_ratio": (0, 1)},
            integer_fields={"reacquire_interval"},
        )
    frozen = _require_mapping(config, "frozen_parameters")
    unknown_frozen = sorted(set(frozen) - set(trackers))
    if unknown_frozen:
        raise ValueError(f"frozen_parameters contains algorithms not listed in trackers: {unknown_frozen}")
    for algorithm, parameters in frozen.items():
        if not isinstance(parameters, dict):
            raise ValueError(f"frozen_parameters.{algorithm} must be a mapping")
        if algorithm == "kcf":
            required = {"reacquire_interval", "lost_min_conf", "max_center_shift_ratio"}
            bounds = {"lost_min_conf": (0, 1), "max_center_shift_ratio": (0, 1)}
            _require_positive_int(parameters, "reacquire_interval")
        else:
            required = {"high_thresh", "new_thresh", "buffer"}
            bounds = {"high_thresh": (0, 1), "new_thresh": (0, 1)}
            _require_positive_int(parameters, "buffer")
        if set(parameters) != required:
            raise ValueError(f"frozen_parameters.{algorithm} fields must be {sorted(required)}")
        for field, limits in bounds.items():
            require_range(parameters, field, *limits)
    if "single_target" in config:
        single_target = _require_mapping(config, "single_target")
        expected_single_target = {
            "min_confidence",
            "reacquire_confidence",
            "max_center_shift_ratio",
            "max_shift_expansion",
            "min_area_ratio",
            "max_area_ratio",
            "max_aspect_ratio_change",
            "reacquire_confirm_frames",
            "max_lost_frames",
            "smoothing_alpha",
        }
        if set(single_target) != expected_single_target:
            raise ValueError(f"single_target fields must be {sorted(expected_single_target)}")
        for key in ("min_confidence", "reacquire_confidence", "max_center_shift_ratio", "smoothing_alpha"):
            require_range(single_target, key, 0, 1)
        require_range(single_target, "min_area_ratio", 0, 1)
        require_range(single_target, "max_area_ratio", 1, float("inf"))
        require_range(single_target, "max_aspect_ratio_change", 1, float("inf"))
        require_range(single_target, "max_shift_expansion", 1, float("inf"))
        _require_positive_int(single_target, "reacquire_confirm_frames")
        _require_positive_int(single_target, "max_lost_frames")
        if single_target["reacquire_confidence"] < single_target["min_confidence"]:
            raise ValueError("single_target.reacquire_confidence must be >= min_confidence")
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
