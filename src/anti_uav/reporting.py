"""Machine-readable benchmark aggregation and concise local reporting."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .runtime import write_json


OFFICIAL_TRACKING_PROTOCOL = "official-defaults-v1"


def _engineering_metrics(row: dict[str, Any]) -> dict[str, Any]:
    per_sequence = row.get("per_sequence") or []
    aggregate = row.get("aggregate") or {}
    defaults = ((row.get("config") or {}).get("algorithm_defaults") or {}).get("parameters") or {}
    algorithm = row.get("algorithm")
    gmc_method = defaults.get("gmc_method")
    return {
        "temporal_association": algorithm != "yolo_per_frame",
        "success_auc": float(aggregate.get("success_auc", 0)),
        "bad_rate_iou20": float(aggregate.get("bad_rate_iou20", 1)),
        "worst_sequence_auc": min(
            (float(item.get("success_auc", 0)) for item in per_sequence), default=0.0
        ),
        "fps": float(aggregate.get("fps", 0)),
        "minimum_sequence_fps": min(
            (float(item.get("fps", 0)) for item in per_sequence), default=0.0
        ),
        "latency_p95_ms": float(aggregate.get("latency_p95_ms", 0)),
        "total_id_switches": sum(int(item.get("id_switches", 0)) for item in per_sequence),
        "gmc_method": gmc_method,
        "with_reid": bool(defaults.get("with_reid", False)),
        "complexity": (
            "none"
            if algorithm == "yolo_per_frame"
            else "moderate"
            if gmc_method
            else "low"
        ),
    }


def _json_files(path: Path) -> list[dict[str, Any]]:
    rows = []
    for file in sorted(path.rglob("*.json")):
        try:
            value = json.loads(file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            value["_file"] = file.relative_to(path).as_posix()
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
        "engineering": _engineering_metrics(row),
        "sequence_names": list(row.get("sequences") or []),
        "completed_sequence_names": [item.get("sequence") for item in row.get("per_sequence") or []],
        "max_frames": (row.get("config") or {}).get("max_frames"),
        "requested_sequences": requested_sequences,
        "completed_sequences": completed_sequences,
        "failed_sequences": max(0, requested_sequences - completed_sequences),
    }


def _is_official_default_result(row: dict[str, Any]) -> bool:
    protocol = row.get("protocol") or {}
    return (
        protocol.get("version") == OFFICIAL_TRACKING_PROTOCOL
        and protocol.get("evaluation_scope") == "full_tracking_dataset"
        and protocol.get("result_status") == "official_defaults_full_test"
        and protocol.get("parameter_provenance") == "official_implementation_defaults"
        and protocol.get("tuning_on_evaluation_sequences") is False
    )


def _tracking_rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
    aggregate = row.get("aggregate") or {}
    return (
        -float(aggregate.get("success_auc", 0)),
        -float(aggregate.get("fps", 0)),
        float(aggregate.get("bad_rate_iou20", 1)),
    )


def _deployment_rank_key(row: dict[str, Any]) -> tuple[float, float, int, float, float, float]:
    engineering = row.get("engineering") or {}
    return (
        float(engineering.get("bad_rate_iou20", 1)),
        -float(engineering.get("success_auc", 0)),
        int(engineering.get("total_id_switches", 10**9)),
        -float(engineering.get("worst_sequence_auc", 0)),
        -float(engineering.get("fps", 0)),
        float(engineering.get("latency_p95_ms", float("inf"))),
    )


def _complete_tracking_rows(
    rows: list[dict[str, Any]], expected_sequences: list[str] | None = None
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get("aggregate")
        and row.get("run", {}).get("status") == "complete"
        and row.get("requested_sequences", 0) > 0
        and row.get("completed_sequences") == row.get("requested_sequences")
        and row.get("failed_sequences") == 0
        and (
            expected_sequences is None
            or (
                row.get("sequence_names") == expected_sequences
                and row.get("completed_sequence_names") == expected_sequences
                and row.get("max_frames") == 0
            )
        )
    ]


def select_showcase_sequences(
    benchmark_dir: Path,
    tracker_names: list[str],
    required_methods: list[str],
    selection: dict[str, Any],
    evaluation_sequences: list[str],
    deployment_fps_gate: float | None = None,
) -> dict[str, Any]:
    """Select best/middle/worst sequences from the best complete tracker result."""
    source_rows = [row for row in _json_files(benchmark_dir / "tracking") if _is_official_default_result(row)]
    compact_rows = [_compact_tracking_result(row) for row in source_rows]
    complete_rows = _complete_tracking_rows(compact_rows, evaluation_sequences)
    methods_by_weights: dict[str, set[str]] = {}
    for row in complete_rows:
        methods_by_weights.setdefault(str(row.get("weights")), set()).add(str(row.get("algorithm")))
    eligible_weights = {
        weights
        for weights, methods in methods_by_weights.items()
        if set(required_methods).issubset(methods)
    }
    complete_files = {
        row["_file"]
        for row in complete_rows
        if row.get("algorithm") in tracker_names and str(row.get("weights")) in eligible_weights
    }
    candidates = [row for row in source_rows if row.get("_file") in complete_files]
    if deployment_fps_gate is not None:
        candidates = [
            row
            for row in candidates
            if _compact_tracking_result(row)["engineering"]["minimum_sequence_fps"]
            >= deployment_fps_gate
        ]
    if not candidates:
        raise RuntimeError(
            "No detector weight has complete official-default results for every required method"
        )
    best = sorted(
        candidates,
        key=lambda row: (
            _deployment_rank_key(_compact_tracking_result(row))
            if deployment_fps_gate is not None
            else _tracking_rank_key(_compact_tracking_result(row))
        ),
    )[0]
    return _select_ranked_sequences(best, selection)


def _select_ranked_sequences(result: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    per_sequence = result.get("per_sequence") or []
    ranked = sorted(
        per_sequence,
        key=lambda row: (
            -float(row.get("success_auc", 0)),
            -float(row.get("mean_iou", 0)),
            float(row.get("bad_rate_iou20", 1)),
            str(row.get("sequence", "")),
        ),
    )
    ranks = selection["ranks"]
    labels = selection["labels"]
    if len(ranked) < max(ranks):
        raise RuntimeError(f"Showcase selection requires {max(ranks)} completed sequences, found {len(ranked)}")
    selected = []
    for label, rank in zip(labels, ranks, strict=True):
        row = ranked[rank - 1]
        selected.append(
            {
                "label": label,
                "rank": rank,
                "sequence": row["sequence"],
                "success_auc": row.get("success_auc"),
                "mean_iou": row.get("mean_iou"),
                "bad_rate_iou20": row.get("bad_rate_iou20"),
            }
        )
    return {
        "algorithm": result["algorithm"],
        "weights": result.get("weights"),
        "weights_sha256": (result.get("run") or {}).get("weights_sha256"),
        "source_result": result.get("_file"),
        "metric": selection["metric"],
        "selected": selected,
        "sequences": [row["sequence"] for row in selected],
    }


def select_algorithm_showcase_sequences(
    benchmark_dir: Path,
    algorithm: str,
    selection: dict[str, Any],
    evaluation_sequences: list[str],
) -> dict[str, Any]:
    """Select fixed representative sequences from one complete official algorithm result."""
    source_rows = [
        row
        for row in _json_files(benchmark_dir / "tracking")
        if _is_official_default_result(row) and row.get("algorithm") == algorithm
    ]
    complete_files = {
        row["_file"]
        for row in _complete_tracking_rows(
            [_compact_tracking_result(row) for row in source_rows], evaluation_sequences
        )
    }
    candidates = [row for row in source_rows if row.get("_file") in complete_files]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one complete official-default result for {algorithm}, "
            f"found {len(candidates)}"
        )
    return _select_ranked_sequences(candidates[0], selection)


def aggregate_benchmarks(
    benchmark_dir: Path,
    output_json: Path,
    output_markdown: Path,
    tracking_config: dict[str, Any] | None = None,
    deployment_fps_gate: float | None = None,
) -> dict[str, Any]:
    detection = _json_files(benchmark_dir / "detection")
    all_tracking = _json_files(benchmark_dir / "tracking")
    tracking = [row for row in all_tracking if _is_official_default_result(row)]
    historical_tracking = [row for row in all_tracking if not _is_official_default_result(row)]
    compact_tracking = sorted(
        (_compact_tracking_result(row) for row in tracking), key=_tracking_rank_key
    )
    result = {
        "detection": detection,
        "tracking": compact_tracking,
        "historical_tracking": [_compact_tracking_result(row) for row in historical_tracking],
    }
    if tracking_config is not None:
        try:
            result["showcase_selection"] = select_showcase_sequences(
                benchmark_dir,
                list(tracking_config["trackers"]),
                [*tracking_config["trackers"], *tracking_config.get("baselines", {})],
                tracking_config["showcase_selection"],
                list(tracking_config["evaluation_sequences"]),
                deployment_fps_gate,
            )
        except RuntimeError as error:
            result["showcase_selection"] = {"status": "unavailable", "reason": str(error)}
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
    lines.extend(["", "## 追踪", ""])
    if historical_tracking:
        lines.extend(
            [
                f"已隔离 {len(historical_tracking)} 条非 `{OFFICIAL_TRACKING_PROTOCOL}` 历史追踪结果，"
                "它们不参与当前表格、排名或视频选择。",
                "",
            ]
        )
    lines.extend(
        [
            "| 协议 | detector / method | 有效/失败序列 | 状态 | Success AUC | mean IoU | Coverage@0.5 | bad rate | FPS |",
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
    if any(row.get("algorithm") == "kcf" for row in result["tracking"]):
        lines.extend(
            [
                "",
                "注：KCF 丢失后持续返回 `LOST`，其高 FPS 包含大量无追踪计算帧，"
                "应与 Success AUC 和 bad rate 一起解读。",
            ]
        )
    expected_sequences = (
        list(tracking_config["evaluation_sequences"]) if tracking_config is not None else None
    )
    complete_rows = sorted(
        _complete_tracking_rows(result["tracking"], expected_sequences), key=_tracking_rank_key
    )
    if tracking_config is not None and deployment_fps_gate is not None:
        tracker_names = set(tracking_config["trackers"])
        deployment_candidates = [
            row
            for row in complete_rows
            if row.get("algorithm") in tracker_names
            and row.get("engineering", {}).get("minimum_sequence_fps", 0) >= deployment_fps_gate
        ]
        ranked_deployment = sorted(deployment_candidates, key=_deployment_rank_key)
        if ranked_deployment:
            recommended = ranked_deployment[0]
            baseline = next(
                (row for row in complete_rows if row.get("algorithm") == "yolo_per_frame"), None
            )
            result["deployment_recommendation"] = {
                "algorithm": recommended["algorithm"],
                "fps_gate": deployment_fps_gate,
                "decision_priority": [
                    "bad_rate_iou20:min",
                    "success_auc:max",
                    "total_id_switches:min",
                    "worst_sequence_auc:max",
                    "fps:max",
                    "latency_p95_ms:min",
                ],
                "metrics": recommended["engineering"],
                "speed_first_fallback": (
                    {
                        "algorithm": baseline["algorithm"],
                        "metrics": baseline["engineering"],
                        "limitation": "no_temporal_association",
                    }
                    if baseline is not None
                    else None
                ),
                "candidates": [
                    {"algorithm": row["algorithm"], **row["engineering"]}
                    for row in ranked_deployment
                ],
            }
    write_json(output_json, result)
    deployment = result.get("deployment_recommendation") or {}
    if deployment.get("algorithm"):
        metrics = deployment["metrics"]
        lines.extend(
            [
                "",
                "## 工程部署建议",
                "",
                f"主方案推荐 `{deployment['algorithm']}`。候选首先满足所有序列 FPS 不低于 "
                f"{deployment['fps_gate']:.0f}，再依次比较 bad rate、Success AUC、ID 切换、"
                "最差序列 AUC、平均 FPS 和 P95 延迟。",
                "",
                f"该方案平均 {metrics['fps']:.1f} FPS、最慢序列 {metrics['minimum_sequence_fps']:.1f} FPS、"
                f"P95 {metrics['latency_p95_ms']:.1f} ms；bad rate {metrics['bad_rate_iou20']:.4f}、"
                f"最差序列 AUC {metrics['worst_sequence_auc']:.4f}、总 ID 切换 {metrics['total_id_switches']}。",
                f"实现复杂度为 {metrics['complexity']}：GMC={metrics['gmc_method'] or 'none'}，"
                f"ReID={'on' if metrics['with_reid'] else 'off'}。",
            ]
        )
        fallback = deployment.get("speed_first_fallback") or {}
        if fallback:
            fallback_metrics = fallback["metrics"]
            lines.extend(
                [
                    "",
                    f"若产品只需要逐帧目标框、不要求轨迹 ID，可使用 `{fallback['algorithm']}` 作为速度优先方案："
                    f"{fallback_metrics['fps']:.1f} FPS、P95 {fallback_metrics['latency_p95_ms']:.1f} ms，"
                    f"Success AUC {fallback_metrics['success_auc']:.4f}；其限制是没有时序关联。",
                ]
            )
    per_frame = next((row for row in complete_rows if row.get("algorithm") == "yolo_per_frame"), None)
    best_tracker = next((row for row in complete_rows if row.get("algorithm") != "yolo_per_frame"), None)
    if complete_rows:
        winner = complete_rows[0]
        lines.extend(
            [
                "",
                "## 六方案比较结论",
                "",
                "按固定规则（Success AUC 优先，其次 FPS，再其次 bad rate），"
                f"当前全 20 序列测试排名第一的是 `{winner.get('algorithm', '-')}`。",
            ]
        )
    if per_frame is not None and best_tracker is not None:
        baseline_metrics = per_frame["aggregate"]
        tracker_metrics = best_tracker["aggregate"]
        lines.extend(
            [
                "",
                f"逐帧 YOLO 相对最优追踪器 `{best_tracker.get('algorithm', '-')}`："
                f"Success AUC {baseline_metrics['success_auc'] - tracker_metrics['success_auc']:+.4f}，"
                f"mean IoU {baseline_metrics['mean_iou'] - tracker_metrics['mean_iou']:+.4f}，"
                f"Coverage@0.5 {baseline_metrics['coverage_iou50'] - tracker_metrics['coverage_iou50']:+.4f}，"
                f"bad rate {baseline_metrics['bad_rate_iou20'] - tracker_metrics['bad_rate_iou20']:+.4f}，"
                f"FPS {baseline_metrics['fps'] - tracker_metrics['fps']:+.1f}。",
                "",
                "六种方法固定使用同一 YOLO26s 权重；五个追踪器采用安装版本的官方默认参数。",
            ]
        )
    showcase = result.get("showcase_selection") or {}
    if showcase.get("selected"):
        lines.extend(
            [
                "",
                "## 代表性视频选择",
                "",
                f"从最佳追踪器 `{showcase['algorithm']}` 的逐序列结果中按固定排名选择：",
                "",
                "| 标签 | 排名 | 序列 | Success AUC | mean IoU | bad rate |",
                "| --- | ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for row in showcase["selected"]:
            lines.append(
                f"| {row['label']} | {row['rank']} | {row['sequence']} | "
                f"{row['success_auc']:.3f} | {row['mean_iou']:.3f} | {row['bad_rate_iou20']:.3f} |"
            )
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
