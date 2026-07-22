"""Final delivery policy and artifact verification."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2


FORBIDDEN_TRACKED_PREFIXES = ("data/", "runs/", "outputs/")


def _verify_showcase_videos(root: Path, selection: dict) -> list[dict]:
    algorithm = selection.get("algorithm")
    selected = selection.get("selected") or []
    if not isinstance(algorithm, str) or len(selected) != 4:
        raise RuntimeError("Benchmark summary does not contain a complete four-video showcase selection")
    showcase_root = root / "outputs/videos" / algorithm / "official-defaults-v1"
    videos = sorted(showcase_root.glob("*.mp4")) if showcase_root.is_dir() else []
    if len(videos) != 4:
        raise RuntimeError(
            f"Expected four {algorithm} official-defaults-v1 showcase videos, found {len(videos)}"
        )
    expected_sequences = {row["sequence"] for row in selected}
    actual_sequences = {sequence for video in videos for sequence in expected_sequences if sequence in video.stem}
    if actual_sequences != expected_sequences:
        raise RuntimeError(
            f"Showcase videos do not match selected sequences: expected={sorted(expected_sequences)}, "
            f"found={sorted(actual_sequences)}"
        )
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe is required to verify H.264/yuv420p showcase videos")
    video_rows = []
    for video in videos:
        if video.stat().st_size > 25 * 1024 * 1024:
            raise RuntimeError(f"Oversized showcase video: {video}")
        cap = cv2.VideoCapture(str(video))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        if frames <= 0:
            raise RuntimeError(f"Unreadable showcase video: {video}")
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt",
                "-of",
                "json",
                str(video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            raise RuntimeError(f"Cannot inspect showcase video codec: {video}")
        streams = (json.loads(probe.stdout) or {}).get("streams") or []
        stream = streams[0] if streams else {}
        if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
            raise RuntimeError(
                f"Showcase video must be H.264/yuv420p: {video}, "
                f"found={stream.get('codec_name')}/{stream.get('pix_fmt')}"
            )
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
    summary_path = root / "outputs/results/benchmark/official-defaults-v1/summary.json"
    if not summary_path.is_file():
        raise RuntimeError("Missing benchmark summary")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    video_rows = _verify_showcase_videos(root, summary.get("showcase_selection") or {})
    return {"tracked_files": len(tracked), "weight_bytes": weight.stat().st_size, "videos": video_rows}
