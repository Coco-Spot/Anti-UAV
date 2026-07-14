import json
from pathlib import Path

from anti_uav.reporting import aggregate_benchmarks


def test_report_summary_keeps_tracking_data_in_source_files(tmp_path: Path):
    benchmark = tmp_path / "results" / "benchmark"
    tracking_dir = benchmark / "tracking"
    tracking_dir.mkdir(parents=True)
    source = {
        "algorithm": "ocsort",
        "weights": "model.pt",
        "protocol": {"version": "benchmark"},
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
