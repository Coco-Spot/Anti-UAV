from argparse import Namespace
from pathlib import Path

from anti_uav import cli


def test_train_command_uses_yaml_and_explicit_overrides(tmp_path: Path, monkeypatch):
    config = tmp_path / "experiment.yaml"
    config.write_text(
        "imgsz: 640\nepochs: 10\nbatch: 8\npatience: 8\nseed: 42\ndevice: 0\n"
        "optimizer: auto\namp: true\ndeterministic: true\nclose_mosaic: 3\n",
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
