"""Shared helpers for project command-line tools."""
from __future__ import annotations

from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


def parse_scalar(value: str):
    value = value.strip()
    if value in {"", "null", "None"}:
        return None
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("\"'")


def load_simple_yaml(path: Path) -> dict:
    data = {}
    list_key = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("- "):
            if list_key is None:
                raise ValueError(f"List item without a key in {path}: {raw_line}")
            data[list_key].append(parse_scalar(stripped[2:]))
            continue
        if ":" not in stripped:
            raise ValueError(f"Unsupported config line in {path}: {raw_line}")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value:
            data[key] = parse_scalar(value)
            list_key = None
        else:
            data[key] = []
            list_key = key
    return data


def load_yaml_config(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    if yaml is not None:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    else:
        data = load_simple_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def config_default(config: dict, key: str, fallback, path_keys: set[str] | None = None):
    value = config.get(key, fallback)
    if path_keys and key in path_keys and value is not None:
        return Path(value)
    return value
