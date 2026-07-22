"""Run provenance helpers."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar


ResultT = TypeVar("ResultT")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def git_source_state(root: Path) -> dict[str, Any]:
    """Return a compact fingerprint of committed and uncommitted source state."""
    status = subprocess.run(
        ["git", "status", "--short"], cwd=root, capture_output=True, text=True, check=False
    )
    diff = subprocess.run(
        ["git", "diff", "--no-ext-diff", "--binary", "HEAD", "--"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    status_text = status.stdout if status.returncode == 0 else ""
    digest = hashlib.sha256()
    digest.update(status_text.encode("utf-8"))
    if diff.returncode == 0:
        digest.update(diff.stdout)
    return {
        "git_commit": git_commit(root),
        "dirty": bool(status_text.strip()),
        "status": status_text.splitlines(),
        "state_sha256": digest.hexdigest(),
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import cv2
        import torch
        import ultralytics

        info.update(
            {
                "ultralytics": ultralytics.__version__,
                "opencv": cv2.__version__,
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            }
        )
    except ModuleNotFoundError:
        pass
    return info


def hardware_info() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {"device": props.name, "vram_bytes": props.total_memory, "cuda": torch.version.cuda}
    except ModuleNotFoundError:
        pass
    return {"device": platform.processor() or "cpu"}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_json_atomic(path: Path, value: Any) -> None:
    """Write JSON without exposing a partially written manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _portable_path(path: Path, root: Path) -> str:
    if not path.is_absolute():
        return path.as_posix()
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _path_reference(path: Path, root: Path) -> dict[str, Any]:
    reference: dict[str, Any] = {"path": _portable_path(path, root), "exists": path.exists()}
    if path.is_file():
        reference.update({"kind": "file", "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    elif path.is_dir():
        reference["kind"] = "directory"
    else:
        reference["kind"] = "missing"
    return reference


def _safe_stage_name(stage: str) -> str:
    value = "".join(character if character.isalnum() or character in "-_" else "-" for character in stage)
    value = value.strip("-")
    if not value:
        raise ValueError("stage must contain at least one alphanumeric character")
    return value


class ExperimentRunner:
    """Small lifecycle wrapper that records metadata and references existing artifacts."""

    schema_version = 1

    def __init__(
        self,
        root: Path,
        *,
        stage: str,
        resolved_config: dict[str, Any],
        config_path: Path,
        overrides: dict[str, Any] | None = None,
        inputs: dict[str, Path] | None = None,
        artifacts: dict[str, Path] | None = None,
        command: list[str] | None = None,
    ) -> None:
        self.root = root
        self.stage = stage
        self.resolved_config = resolved_config
        self.config_path = config_path
        self.overrides = overrides or {}
        self.inputs = inputs or {}
        self.artifacts = artifacts or {}
        self.command = list(command if command is not None else sys.argv)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.run_id = f"{timestamp}-{_safe_stage_name(stage)}-{uuid.uuid4().hex[:8]}"
        self.manifest_path = root / "outputs/manifests/runs" / f"{self.run_id}.json"

    def _references(self, paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
        return {name: _path_reference(path, self.root) for name, path in sorted(paths.items())}

    def _artifact_references(
        self, before: dict[str, dict[str, Any]]
    ) -> dict[str, dict[str, Any]]:
        after = self._references(self.artifacts)
        for name, reference in after.items():
            previous = before[name]
            reference["existed_before"] = previous["exists"]
            if reference["kind"] == "file" and previous["kind"] == "file":
                reference["changed"] = reference["sha256"] != previous["sha256"]
        return after

    def _initial_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "stage": self.stage,
            "status": "running",
            "command": self.command,
            "config": {
                "source": _path_reference(self.config_path, self.root),
                "resolved": self.resolved_config,
                "overrides": self.overrides,
            },
            "inputs": self._references(self.inputs),
            "source": git_source_state(self.root),
            "environment": environment_info(),
            "hardware": hardware_info(),
            "started_at": utc_now(),
            "finished_at": None,
            "elapsed_seconds": None,
            "artifacts": {},
            "error": None,
        }

    def run(self, operation: Callable[[], ResultT]) -> ResultT:
        artifacts_before = self._references(self.artifacts)
        record = self._initial_record()
        record["artifact_targets"] = artifacts_before
        write_json_atomic(self.manifest_path, record)
        started = time.perf_counter()
        try:
            result = operation()
        except BaseException as error:
            record["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            record["error"] = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": "".join(traceback.format_exception(error)),
            }
            record["artifacts"] = self._artifact_references(artifacts_before)
            record["finished_at"] = utc_now()
            record["elapsed_seconds"] = time.perf_counter() - started
            write_json_atomic(self.manifest_path, record)
            raise
        record["status"] = "complete"
        record["artifacts"] = self._artifact_references(artifacts_before)
        record["finished_at"] = utc_now()
        record["elapsed_seconds"] = time.perf_counter() - started
        write_json_atomic(self.manifest_path, record)
        return result
