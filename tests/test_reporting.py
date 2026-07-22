import json
from pathlib import Path

import pytest

from anti_uav.reporting import (
    aggregate_benchmarks,
    select_algorithm_showcase_sequences,
    select_showcase_sequences,
)


OFFICIAL_PROTOCOL = {
    "version": "official-defaults-v1",
    "evaluation_scope": "full_tracking_dataset",
    "result_status": "official_defaults_full_test",
    "parameter_provenance": "official_implementation_defaults",
    "tuning_on_evaluation_sequences": False,
}


def test_report_summary_keeps_tracking_data_in_source_files(tmp_path: Path):
    benchmark = tmp_path / "results" / "benchmark"
    tracking_dir = benchmark / "tracking"
    tracking_dir.mkdir(parents=True)
    source = {
        "algorithm": "ocsort",
        "weights": "model.pt",
        "protocol": OFFICIAL_PROTOCOL,
        "run": {"status": "complete"},
        "sequences": ["video01", "video02"],
        "per_sequence": [
            {"name": "video01", "frame_predictions": [{"frame": 1}]},
        ],
        "aggregate": {
            "success_auc": 0.7,
            "mean_iou": 0.7,
            "coverage_iou50": 0.8,
            "bad_rate_iou20": 0.1,
            "fps": 50.0,
        },
    }
    (tracking_dir / "ocsort.json").write_text(json.dumps(source), encoding="utf-8")

    summary_path = benchmark / "summary.json"
    report_path = tmp_path / "reports" / "benchmark.md"
    aggregate_benchmarks(benchmark, summary_path, report_path)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    row = summary["tracking"][0]
    assert row["_file"] == "ocsort.json"
    assert row["completed_sequences"] == 1
    assert row["failed_sequences"] == 1
    assert "per_sequence" not in row
    assert "frame_predictions" not in summary_path.read_text(encoding="utf-8")


def test_report_identifies_per_frame_yolo_winner(tmp_path: Path):
    benchmark = tmp_path / "results" / "benchmark"
    tracking_dir = benchmark / "tracking"
    tracking_dir.mkdir(parents=True)
    common = {
        "weights": "model.pt",
        "protocol": OFFICIAL_PROTOCOL,
        "run": {"status": "complete"},
        "sequences": ["video01"],
        "per_sequence": [{"sequence": "video01"}],
    }
    rows = {
        "yolo.json": {
            **common,
            "algorithm": "yolo_per_frame",
            "aggregate": {
                "success_auc": 0.70,
                "mean_iou": 0.71,
                "coverage_iou50": 0.80,
                "bad_rate_iou20": 0.05,
                "fps": 70.0,
            },
        },
        "botsort.json": {
            **common,
            "algorithm": "botsort",
            "aggregate": {
                "success_auc": 0.68,
                "mean_iou": 0.69,
                "coverage_iou50": 0.78,
                "bad_rate_iou20": 0.08,
                "fps": 40.0,
            },
        },
        "ocsort.json": {
            **common,
            "algorithm": "ocsort",
            "aggregate": {
                "success_auc": 0.67,
                "mean_iou": 0.68,
                "coverage_iou50": 0.77,
                "bad_rate_iou20": 0.07,
                "fps": 69.0,
            },
        },
    }
    for name, value in rows.items():
        (tracking_dir / name).write_text(json.dumps(value), encoding="utf-8")

    report_path = tmp_path / "reports" / "benchmark.md"
    aggregate_benchmarks(benchmark, benchmark / "summary.json", report_path)

    report = report_path.read_text(encoding="utf-8")
    assert "排名第一的是 `yolo_per_frame`" in report
    assert "逐帧 YOLO 相对最优追踪器 `botsort`" in report
    assert "OC-SORT 工程优化线" not in report


def test_showcase_selects_best_middle_high_middle_low_and_worst(tmp_path: Path):
    benchmark = tmp_path / "results" / "benchmark"
    tracking_dir = benchmark / "tracking"
    tracking_dir.mkdir(parents=True)
    per_sequence = [
        {
            "sequence": f"video{index:02d}",
            "success_auc": 1.0 - index / 100,
            "mean_iou": 1.0 - index / 100,
            "bad_rate_iou20": index / 100,
        }
        for index in range(1, 21)
    ]
    source = {
        "algorithm": "botsort",
        "weights": "model.pt",
        "protocol": OFFICIAL_PROTOCOL,
        "config": {"max_frames": 0},
        "run": {"status": "complete"},
        "sequences": [row["sequence"] for row in per_sequence],
        "per_sequence": per_sequence,
        "aggregate": {"success_auc": 0.7, "fps": 50.0, "bad_rate_iou20": 0.1},
    }
    (tracking_dir / "botsort.json").write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(RuntimeError, match="every required method"):
        select_showcase_sequences(
            benchmark,
            ["botsort", "ocsort"],
            ["botsort", "ocsort", "yolo_per_frame"],
            {
                "metric": "success_auc",
                "ranks": [1, 7, 14, 20],
                "labels": ["best", "middle_high", "middle_low", "worst"],
            },
            [row["sequence"] for row in per_sequence],
        )

    selection = select_showcase_sequences(
        benchmark,
        ["botsort"],
        ["botsort"],
        {
            "metric": "success_auc",
            "ranks": [1, 7, 14, 20],
            "labels": ["best", "middle_high", "middle_low", "worst"],
        },
        [row["sequence"] for row in per_sequence],
    )

    assert selection["algorithm"] == "botsort"
    assert selection["sequences"] == ["video01", "video07", "video14", "video20"]


def test_yolo_version_showcase_is_selected_from_baseline_result(tmp_path: Path):
    benchmark = tmp_path / "results" / "benchmark"
    tracking_dir = benchmark / "tracking" / "yolo_per_frame" / "official-defaults-v1"
    tracking_dir.mkdir(parents=True)
    per_sequence = [
        {
            "sequence": f"video{index:02d}",
            "success_auc": 1.0 - index / 100,
            "mean_iou": 1.0 - index / 100,
            "bad_rate_iou20": index / 100,
        }
        for index in range(1, 21)
    ]
    source = {
        "algorithm": "yolo_per_frame",
        "weights": "model.pt",
        "protocol": OFFICIAL_PROTOCOL,
        "config": {"max_frames": 0},
        "run": {"status": "complete"},
        "sequences": [row["sequence"] for row in per_sequence],
        "per_sequence": per_sequence,
        "aggregate": {"success_auc": 0.7, "fps": 90.0, "bad_rate_iou20": 0.1},
    }
    (tracking_dir / "metrics.json").write_text(json.dumps(source), encoding="utf-8")

    selection = select_algorithm_showcase_sequences(
        benchmark,
        "yolo_per_frame",
        {
            "metric": "success_auc",
            "ranks": [1, 7, 14, 20],
            "labels": ["best", "middle_high", "middle_low", "worst"],
        },
        [row["sequence"] for row in per_sequence],
    )

    assert selection["algorithm"] == "yolo_per_frame"
    assert selection["source_result"] == "yolo_per_frame/official-defaults-v1/metrics.json"
    assert selection["sequences"] == ["video01", "video07", "video14", "video20"]
