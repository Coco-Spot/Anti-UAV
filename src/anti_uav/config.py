"""Configuration loading and validation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return value


def require_range(config: dict[str, Any], key: str, minimum: float, maximum: float) -> None:
    value = float(config[key])
    if not minimum <= value <= maximum:
        raise ValueError(f"{key}={value} outside [{minimum}, {maximum}]")


def validate_experiment(config: dict[str, Any]) -> dict[str, Any]:
    for key in ("imgsz", "epochs", "batch", "patience", "seed"):
        if key not in config:
            raise ValueError(f"Missing experiment field: {key}")
        if int(config[key]) < 0:
            raise ValueError(f"{key} must be non-negative")
    if int(config["imgsz"]) < 128:
        raise ValueError("imgsz must be >= 128")
    return config

