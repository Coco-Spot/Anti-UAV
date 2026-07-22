from argparse import Namespace
from pathlib import Path

from anti_uav import cli


def test_train_command_uses_yaml_and_explicit_overrides(tmp_path: Path, monkeypatch):
    config = tmp_path / "experiment.yaml"
    config.write_text(
        "models: [yolo26n]\nimgsz: 640\nepochs: 10\nbatch: 8\npatience: 8\nseed: 42\ndevice: 0\n"
        "additional_seeds: []\noptimizer: auto\namp: true\ndeterministic: true\n"
        "standard_online_augmentation: true\nclose_mosaic: 3\n"
        "limits: {parameters: 1, artifact_bytes: 1, detection_fps_batch1: 1, pipeline_fps: 1, "
        "peak_vram_bytes: 1}\nevaluation: {samples: 1, warmup: 0, size_samples: 1}\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_train(root, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(cli, "train_detector", fake_train)
    args = Namespace(
        root=tmp_path,
        config=config,
        candidate="yolo26n",
        data=tmp_path / "data.yaml",
        manifest=tmp_path / "manifest.jsonl",
        seed=None,
        epochs=4,
        imgsz=None,
        batch=None,
        patience=None,
        device=None,
    )
    assert cli.train_command(args) == 0
    assert captured["epochs"] == 4
    assert captured["imgsz"] == 640
    assert captured["seed"] == 42
    assert captured["device"] == "0"


def test_tracking_command_uses_all_evaluation_sequences_and_official_defaults(tmp_path: Path, monkeypatch):
    config = tmp_path / "tracking.yaml"
    config.write_text(
        "detector: {name: yolo26s-seed42, weights: outputs/models/candidates/yolo26s-seed42.pt, weights_sha256: f6e4aa7c341312f08121fec77809e697c6a77b1f6bb81f18735289bfa990d1f9, selection: best_detection_accuracy}\n"
        "baselines:\n  yolo_per_frame: {temporal_association: false, selection: highest_confidence, "
        "parameter_provenance: fixed_common_detection_protocol}\n"
        "trackers: [kcf, bytetrack, botsort, ocsort, tracktrack]\n"
        "protocol:\n  version: official-defaults-v1\n  evaluation_scope: full_tracking_dataset\n"
        "  result_status: official_defaults_full_test\n  parameter_provenance: official_implementation_defaults\n"
        "  tuning_on_evaluation_sequences: false\n"
        "evaluation_sequences: [video01, video02, video03, video04, video05, video06, video07, video08, video09, video10, video11, video12, video13, video14, video15, video16, video17, video18, video19, video20]\n"
        "runtime: {imgsz: 640, device: 0, max_frames: 0, detection_confidence: 0.10, mot_output_mode: highest_confidence_official_track}\n"
        "implementation_defaults:\n"
        "  kcf: {library: opencv, version: 4.13.0, initialization: first_yolo_detection, "
        "reacquisition: false, parameters: {detect_thresh: 0.5}}\n"
        "  bytetrack: {library: ultralytics, version: 8.4.86, config: bytetrack.yaml, parameters: {tracker_type: bytetrack}}\n"
        "  botsort: {library: ultralytics, version: 8.4.86, config: botsort.yaml, parameters: {tracker_type: botsort}}\n"
        "  ocsort: {library: ultralytics, version: 8.4.86, config: ocsort.yaml, parameters: {tracker_type: ocsort}}\n"
        "  tracktrack: {library: ultralytics, version: 8.4.86, config: tracktrack.yaml, parameters: {tracker_type: tracktrack}}\n"
        "selection_rule:\n  priority: [success_auc, fps, bad_rate_iou20]\n  directions: [max, max, min]\n"
        "showcase_selection:\n  source: best_tracker_full_test\n  metric: success_auc\n"
        "  tie_breakers: [mean_iou, bad_rate_iou20, sequence]\n  ranks: [1, 7, 14, 20]\n"
        "  labels: [best, middle_high, middle_low, worst]\n"
        "yolo_version_showcase_selection:\n  source: yolo_per_frame_baseline_full_test\n"
        "  metric: success_auc\n  tie_breakers: [mean_iou, bad_rate_iou20, sequence]\n"
        "  ranks: [1, 7, 14, 20]\n  labels: [best, middle_high, middle_low, worst]\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_tracking(root, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(cli, "evaluate_tracking", fake_tracking)
    monkeypatch.setattr(cli, "sha256_file", lambda path: "f6e4aa7c341312f08121fec77809e697c6a77b1f6bb81f18735289bfa990d1f9")
    args = cli.build_parser().parse_args(
        ["eval", "tracking", "--root", str(tmp_path), "--config", str(config), "--weights", "outputs/models/candidates/yolo26s-seed42.pt", "--algorithm", "kcf"]
    )
    assert args.func(args) == 0
    assert len(captured["sequences"]) == 20
    assert captured["imgsz"] == 640
    assert captured["detection_confidence"] == 0.10
    assert captured["official_defaults"]["library"] == "opencv"
    assert captured["official_defaults"]["reacquisition"] is False
    assert captured["protocol"]["version"] == "official-defaults-v1"
    assert captured["experiment_config"] == config
    assert captured["output"] == tmp_path / "outputs/results/benchmark/tracking/kcf/official-defaults-v1/metrics.json"


def test_tracking_command_runs_per_frame_yolo_without_frozen_tracker_parameters(tmp_path: Path, monkeypatch):
    config = tmp_path / "tracking.yaml"
    config.write_text(
        "detector: {name: yolo26s-seed42, weights: outputs/models/candidates/yolo26s-seed42.pt, weights_sha256: f6e4aa7c341312f08121fec77809e697c6a77b1f6bb81f18735289bfa990d1f9, selection: best_detection_accuracy}\n"
        "baselines:\n  yolo_per_frame: {temporal_association: false, selection: highest_confidence, "
        "parameter_provenance: fixed_common_detection_protocol}\n"
        "trackers: [kcf, bytetrack, botsort, ocsort, tracktrack]\n"
        "protocol:\n  version: official-defaults-v1\n  evaluation_scope: full_tracking_dataset\n"
        "  result_status: official_defaults_full_test\n  parameter_provenance: official_implementation_defaults\n"
        "  tuning_on_evaluation_sequences: false\n"
        "evaluation_sequences: [video01, video02, video03, video04, video05, video06, video07, video08, video09, video10, video11, video12, video13, video14, video15, video16, video17, video18, video19, video20]\n"
        "runtime: {imgsz: 640, device: 0, max_frames: 0, detection_confidence: 0.10, mot_output_mode: highest_confidence_official_track}\n"
        "implementation_defaults:\n"
        "  kcf: {library: opencv, version: 4.13.0, initialization: first_yolo_detection, "
        "reacquisition: false, parameters: {detect_thresh: 0.5}}\n"
        "  bytetrack: {library: ultralytics, version: 8.4.86, config: bytetrack.yaml, parameters: {tracker_type: bytetrack}}\n"
        "  botsort: {library: ultralytics, version: 8.4.86, config: botsort.yaml, parameters: {tracker_type: botsort}}\n"
        "  ocsort: {library: ultralytics, version: 8.4.86, config: ocsort.yaml, parameters: {tracker_type: ocsort}}\n"
        "  tracktrack: {library: ultralytics, version: 8.4.86, config: tracktrack.yaml, parameters: {tracker_type: tracktrack}}\n"
        "selection_rule:\n  priority: [success_auc, fps, bad_rate_iou20]\n"
        "  directions: [max, max, min]\n"
        "showcase_selection:\n  source: best_tracker_full_test\n  metric: success_auc\n"
        "  tie_breakers: [mean_iou, bad_rate_iou20, sequence]\n  ranks: [1, 7, 14, 20]\n"
        "  labels: [best, middle_high, middle_low, worst]\n"
        "yolo_version_showcase_selection:\n  source: yolo_per_frame_baseline_full_test\n"
        "  metric: success_auc\n  tie_breakers: [mean_iou, bad_rate_iou20, sequence]\n"
        "  ranks: [1, 7, 14, 20]\n  labels: [best, middle_high, middle_low, worst]\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_tracking(root, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(cli, "evaluate_tracking", fake_tracking)
    monkeypatch.setattr(cli, "sha256_file", lambda path: "f6e4aa7c341312f08121fec77809e697c6a77b1f6bb81f18735289bfa990d1f9")
    args = cli.build_parser().parse_args(
        [
            "eval",
            "tracking",
            "--root",
            str(tmp_path),
            "--config",
            str(config),
            "--weights",
            "outputs/models/candidates/yolo26s-seed42.pt",
            "--algorithm",
            "yolo_per_frame",
        ]
    )

    assert args.func(args) == 0
    assert captured["baseline"] == {
        "temporal_association": False,
        "selection": "highest_confidence",
        "parameter_provenance": "fixed_common_detection_protocol",
    }
    assert captured["detection_confidence"] == 0.10
    assert captured["official_defaults"] is None
    assert captured["output"] == tmp_path / "outputs/results/benchmark/tracking/yolo_per_frame/official-defaults-v1/metrics.json"


def test_showcase_automatically_reuses_best_result_weights(tmp_path: Path, monkeypatch):
    captured = {}
    config = Path(__file__).parents[1] / "config/experiments/tracking.yaml"

    monkeypatch.setattr(
        cli,
        "select_showcase_sequences",
        lambda *args: {
            "algorithm": "botsort",
            "weights": "outputs/models/best.pt",
            "weights_sha256": "expected",
            "sequences": ["video01", "video07", "video14", "video20"],
        },
    )
    monkeypatch.setattr(cli, "sha256_file", lambda path: "expected")

    def fake_tracking(args):
        captured.update(vars(args))
        return 0

    monkeypatch.setattr(cli, "tracking_eval_command", fake_tracking)
    args = cli.build_parser().parse_args(
        ["showcase", "--root", str(tmp_path), "--config", str(config)]
    )

    assert args.func(args) == 0
    assert captured["algorithm"] == "botsort"
    assert captured["weights"] == tmp_path / "outputs/models/best.pt"
    assert captured["sequences"] == ["video01", "video07", "video14", "video20"]


def test_yolo_baseline_showcase_renders_saved_full_result(tmp_path: Path, monkeypatch):
    config = Path(__file__).parents[1] / "config/experiments/tracking.yaml"
    captured = {}
    monkeypatch.setattr(
        cli,
        "select_algorithm_showcase_sequences",
        lambda *args: {
            "algorithm": "yolo_per_frame",
            "source_result": "yolo_per_frame/official-defaults-v1/metrics.json",
            "sequences": ["video09", "video07", "video15", "video16"],
        },
    )

    def fake_render(root, **kwargs):
        captured.update(kwargs)
        return [{"sequence": sequence} for sequence in kwargs["sequences"]]

    monkeypatch.setattr(cli, "render_saved_tracking_videos", fake_render)
    args = cli.build_parser().parse_args(
        ["showcase-yolo-baseline", "--root", str(tmp_path), "--config", str(config)]
    )

    assert args.func(args) == 0
    assert captured["result_path"] == (
        tmp_path
        / "outputs/results/benchmark/tracking/yolo_per_frame/official-defaults-v1/metrics.json"
    )
    assert captured["sequences"] == ["video09", "video07", "video15", "video16"]
    assert captured["output_dir"] == (
        tmp_path / "outputs/intermediate/showcase/yolo_per_frame/baseline/raw"
    )
