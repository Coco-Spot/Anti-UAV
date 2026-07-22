"""Historical tracking-search compatibility guard.

The official-default protocol forbids tuning tracker parameters on DUT Tracking.
The public CLI no longer exposes this module; the function remains only to fail
old callers explicitly instead of silently running an incompatible experiment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_tracking_grid(
    root: Path,
    *,
    weights: Path,
    manifest: Path,
    config_path: Path,
    output_dir: Path,
    max_frames: int = 0,
    imgsz: int = 640,
    device: str = "0",
) -> dict[str, Any]:
    del root, weights, manifest, config_path, output_dir, max_frames, imgsz, device
    raise RuntimeError(
        "Tracking grid search is disabled: official tracker defaults must be frozen before all 20 DUT sequences"
    )
