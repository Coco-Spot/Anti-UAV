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


def test_tracking_command_uses_all_evaluation_sequences_and_frozen_parameters(tmp_path: Path, monkeypatch):
    config = tmp_path / "tracking.yaml"
    config.write_text(
        "detectors: top_2_validation_pareto\ntrackers: [kcf]\n"
        "protocol:\n  version: benchmark\n  evaluation_scope: full_tracking_dataset\n"
        "  result_status: descriptive_full_dataset\n  parameter_provenance: legacy_validation_search\n"
        "  parameter_provenance_sequences: [video04]\n"
        "evaluation_sequences: [video01, video04]\nshowcase_sequences: [video01]\n"
        "runtime: {imgsz: 512, device: 0, max_frames: 0}\n"
        "frozen_parameters:\n  kcf: {reacquire_interval: 30, lost_min_conf: 0.35, max_center_shift_ratio: 0.28}\n"
        "selection_rule:\n  priority: [success_auc, fps, bad_rate_iou20]\n  directions: [max, max, min]\n",
        encoding="utf-8",
    )
    captured = {}

    def fake_tracking(root, **kwargs):
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(cli, "evaluate_tracking", fake_tracking)
    args = cli.build_parser().parse_args(
        ["eval", "tracking", "--root", str(tmp_path), "--config", str(config), "--weights", "model.pt", "--algorithm", "kcf"]
    )
    assert args.func(args) == 0
    assert captured["sequences"] == ["video01", "video04"]
    assert captured["imgsz"] == 512
    assert captured["reacquire_interval"] == 30
    assert captured["single_target"] is None
    assert captured["protocol"]["version"] == "benchmark"
    assert captured["experiment_config"] == config
    assert captured["output"] == tmp_path / "outputs/results/benchmark/tracking/model-kcf-test.json"
