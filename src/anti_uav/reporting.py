"""Machine-readable benchmark aggregation and concise local reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .runtime import write_json


def _json_files(path: Path) -> list[dict[str, Any]]:
    rows = []
    for file in sorted(path.glob("*.json")):
        try:
            value = json.loads(file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            value["_file"] = file.name
            rows.append(value)
    return rows


def aggregate_benchmarks(benchmark_dir: Path, output_json: Path, output_markdown: Path) -> dict[str, Any]:
    detection = _json_files(benchmark_dir / "detection")
    tracking = _json_files(benchmark_dir / "tracking")
    result = {"detection": detection, "tracking": tracking}
    write_json(output_json, result)
    lines = ["# Anti-UAV Lightweight Benchmark", "", "## Detection", ""]
    lines.extend(
        [
            "| model | params M | mAP50 | mAP50-95 | FPS | P95 ms | VRAM GB |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in detection:
        if "map50_95" not in row:
            continue
        lines.append(
            f"| {row.get('name', '-')} | {row.get('parameters', 0) / 1e6:.2f} | {row.get('map50', 0):.3f} | "
            f"{row.get('map50_95', 0):.3f} | {row.get('fps_batch1', 0):.1f} | "
            f"{row.get('latency_p95_ms', 0):.1f} | {row.get('peak_vram_bytes', 0) / 1024**3:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Tracking",
            "",
            "| detector / tracker | Success AUC | mean IoU | Coverage@0.5 | bad rate | FPS |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in tracking:
        aggregate = row.get("aggregate") or {}
        if not aggregate:
            continue
        lines.append(
            f"| {Path(row.get('weights', '-')).stem} / {row.get('algorithm', '-')} | "
            f"{aggregate.get('success_auc', 0):.3f} | {aggregate.get('mean_iou', 0):.3f} | "
            f"{aggregate.get('coverage_iou50', 0):.3f} | {aggregate.get('bad_rate_iou20', 0):.3f} | "
            f"{aggregate.get('fps', 0):.1f} |"
        )
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result

