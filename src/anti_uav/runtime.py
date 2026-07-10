"""Run provenance helpers."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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

