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


def _compact_tracking_result(row: dict[str, Any]) -> dict[str, Any]:
    """Keep the report summary small; full per-frame data remains in its source file."""
    completed_sequences = len(row.get("per_sequence") or [])
    requested_sequences = len(row.get("sequences") or [])
    return {
        "_file": row.get("_file"),
        "algorithm": row.get("algorithm"),
        "weights": row.get("weights"),
        "protocol": row.get("protocol") or {},
        "run": row.get("run") or {},
        "aggregate": row.get("aggregate") or {},
        "requested_sequences": requested_sequences,
        "completed_sequences": completed_sequences,
        "failed_sequences": max(0, requested_sequences - completed_sequences),
    }


def aggregate_benchmarks(benchmark_dir: Path, output_json: Path, output_markdown: Path) -> dict[str, Any]:
    detection = _json_files(benchmark_dir / "detection")
    tracking = _json_files(benchmark_dir / "tracking")
    result = {"detection": detection, "tracking": [_compact_tracking_result(row) for row in tracking]}
    write_json(output_json, result)
    lines = ["# Anti-UAV 轻量基准", "", "## 检测", ""]
    if not detection:
        lines.extend(["当前结果目录未包含检测指标。", ""])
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
            "## 追踪",
            "",
            "| 协议 | detector / tracker | 有效/失败序列 | 状态 | Success AUC | mean IoU | Coverage@0.5 | bad rate | FPS |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in result["tracking"]:
        aggregate = row.get("aggregate") or {}
        if not aggregate:
            continue
        protocol = row.get("protocol") or {}
        run = row.get("run") or {}
        completed_sequences = int(row["completed_sequences"])
        failed_sequences = int(row["failed_sequences"])
        lines.append(
            f"| {protocol.get('version', 'legacy')} | "
            f"{Path(row.get('weights', '-')).stem} / {row.get('algorithm', '-')} | "
            f"{completed_sequences}/{failed_sequences} | {run.get('status', 'legacy')} | "
            f"{aggregate.get('success_auc', 0):.3f} | {aggregate.get('mean_iou', 0):.3f} | "
            f"{aggregate.get('coverage_iou50', 0):.3f} | {aggregate.get('bad_rate_iou20', 0):.3f} | "
            f"{aggregate.get('fps', 0):.1f} |"
        )
    ocsort = next((row for row in result["tracking"] if row.get("algorithm") == "ocsort"), None)
    if ocsort is not None and ocsort.get("aggregate"):
        aggregate = ocsort["aggregate"]
        lines.extend(
            [
                "",
                "## OC-SORT 工程实现",
                "",
                "综合当前 benchmark 的精度、严重失败率、速度和部署复杂度，工程实现选择 OC-SORT `baseline`。后续重大优化在完成全部 20 个序列评估后依次命名为 `v1`、`v2`。",
                "",
                "| 版本 | 状态 | Success AUC | mean IoU | Coverage@0.5 | bad rate | FPS |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
                f"| baseline | {ocsort.get('run', {}).get('status', 'legacy')} | "
                f"{aggregate.get('success_auc', 0):.3f} | {aggregate.get('mean_iou', 0):.3f} | "
                f"{aggregate.get('coverage_iou50', 0):.3f} | {aggregate.get('bad_rate_iou20', 0):.3f} | "
                f"{aggregate.get('fps', 0):.1f} |",
            ]
        )
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
