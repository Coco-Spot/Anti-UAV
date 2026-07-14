"""Final delivery policy and artifact verification."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2


FORBIDDEN_TRACKED_PREFIXES = ("data/", "runs/", "outputs/")


def _verify_ocsort_baseline_videos(root: Path) -> list[dict]:
    baseline_root = root / "outputs/videos/ocsort/baseline"
    videos = sorted(baseline_root.glob("*.mp4")) if baseline_root.is_dir() else []
    if len(videos) != 4:
        raise RuntimeError(f"Expected four OC-SORT baseline showcase videos, found {len(videos)}")
    video_rows = []
    for video in videos:
        if video.stat().st_size > 25 * 1024 * 1024:
            raise RuntimeError(f"Oversized showcase video: {video}")
        cap = cv2.VideoCapture(str(video))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        if frames <= 0:
            raise RuntimeError(f"Unreadable showcase video: {video}")
        video_rows.append(
            {"path": video.relative_to(root).as_posix(), "frames": frames, "bytes": video.stat().st_size}
        )
    return video_rows


def verify_delivery(root: Path) -> dict:
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    forbidden = [path for path in tracked if path.startswith(FORBIDDEN_TRACKED_PREFIXES)]
    if forbidden:
        raise RuntimeError(f"Forbidden generated/data paths are tracked: {forbidden[:10]}")
    if any(path.endswith((".pptx", ".pdf")) for path in tracked):
        raise RuntimeError("Local meeting report must not be tracked")

    weight = root / "artifacts/models/best_detector.pt"
    if not weight.is_file() or weight.stat().st_size > 25 * 1024 * 1024:
        raise RuntimeError("Missing or oversized best_detector.pt")
    video_rows = _verify_ocsort_baseline_videos(root)
    summary_path = root / "outputs/results/benchmark/summary.json"
    if not summary_path.is_file():
        raise RuntimeError("Missing benchmark summary")
    json.loads(summary_path.read_text(encoding="utf-8"))
    return {"tracked_files": len(tracked), "weight_bytes": weight.stat().st_size, "videos": video_rows}
