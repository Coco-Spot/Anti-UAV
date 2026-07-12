"""Validation-only tracker grid search without composite scoring."""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from .config import load_config, validate_tracking_config
from .runtime import write_json
from .tracking import evaluate_tracking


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
    config = validate_tracking_config(load_config(config_path))
    sequences = list(config["validation_sequences"])
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    best: dict[str, dict[str, Any]] = {}
    for algorithm in config["trackers"]:
        if algorithm == "kcf":
            grid = config["kcf_grid"]
            combinations = (
                {
                    "reacquire_interval": interval,
                    "lost_min_conf": confidence,
                    "max_center_shift_ratio": shift,
                }
                for interval, confidence, shift in itertools.product(
                    grid["reacquire_interval"], grid["lost_min_conf"], grid["max_center_shift_ratio"]
                )
            )
        else:
            grid = config["mot_grid"]
            combinations = (
                {"high_thresh": high, "new_thresh": new, "buffer": buffer}
                for high, new, buffer in itertools.product(
                    grid["track_high_thresh"], grid["new_track_thresh"], grid["track_buffer"]
                )
            )
        for index, parameters in enumerate(combinations, start=1):
            result_path = output_dir / f"{algorithm}-{index:02d}.json"
            kwargs = {
                "root": root,
                "weights": weights,
                "algorithm": algorithm,
                "manifest_path": manifest,
                "sequences": sequences,
                "output": result_path,
                "max_frames": max_frames,
                "imgsz": imgsz,
                "device": device,
                **parameters,
            }
            result = evaluate_tracking(**kwargs)
            row = {
                "algorithm": algorithm,
                "parameters": parameters,
                "result": result_path.as_posix(),
                **result["aggregate"],
            }
            rows.append(row)
            current = best.get(algorithm)
            rank = (row["success_auc"], row["fps"], -row["bad_rate_iou20"])
            current_rank = (
                (current["success_auc"], current["fps"], -current["bad_rate_iou20"])
                if current is not None
                else (-1.0, -1.0, -1.0)
            )
            if rank > current_rank:
                best[algorithm] = row
    summary = {"weights": weights.as_posix(), "validation_sequences": sequences, "best_by_algorithm": best, "runs": rows}
    write_json(output_dir / "grid_summary.json", summary)
    return summary
