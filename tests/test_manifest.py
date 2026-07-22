from pathlib import Path

import yaml

from anti_uav.manifest import _convert_dut_xml, _validate_yolo_label, build_manifest


def _write_voc_sample(image_dir: Path, annotation_dir: Path, name: str) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    (image_dir / f"{name}.jpg").write_bytes(name.encode())
    (annotation_dir / f"{name}.xml").write_text(
        "<annotation><size><width>100</width><height>50</height></size>"
        "<object><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax>"
        "</bndbox></object></annotation>",
        encoding="utf-8",
    )


def _write_yolo_sample(root: Path, split: str, name: str) -> None:
    (root / f"images/{split}").mkdir(parents=True, exist_ok=True)
    (root / f"labels/{split}").mkdir(parents=True, exist_ok=True)
    (root / f"images/{split}/{name}.jpg").write_bytes(name.encode())
    (root / f"labels/{split}/{name}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")


def test_dut_xml_conversion_clamps_and_validates(tmp_path):
    xml = tmp_path / "sample.xml"
    xml.write_text(
        "<annotation><size><width>100</width><height>50</height></size>"
        "<object><bndbox><xmin>-5</xmin><ymin>10</ymin><xmax>110</xmax><ymax>40</ymax>"
        "</bndbox></object></annotation>",
        encoding="utf-8",
    )
    label = tmp_path / "sample.txt"
    _convert_dut_xml(xml, label)
    _validate_yolo_label(label)
    assert label.read_text(encoding="utf-8").strip() == "0 0.500000 0.500000 1.000000 0.600000"


def test_manifest_uses_predefined_splits_without_modifying_data(tmp_path: Path):
    dut = tmp_path / "data/dut/detection"
    _write_voc_sample(dut / "train/img", dut / "train/xml", "dut_train")
    _write_voc_sample(dut / "val/img", dut / "val/xml", "dut_val")
    extra = tmp_path / "data/extra"
    _write_yolo_sample(extra, "train", "extra_train")
    _write_yolo_sample(extra, "val", "extra_val")
    tracking = tmp_path / "data/dut/tracking/Anti-UAV-Tracking-V0/video01"
    tracking.mkdir(parents=True)
    (tracking / "000001.jpg").write_bytes(b"tracking-frame")
    tracking_gt = tmp_path / "data/dut/tracking/Anti-UAV-Tracking-V0GT"
    tracking_gt.mkdir(parents=True)
    (tracking_gt / "video01_gt.txt").write_text("1 2 10 10\n", encoding="utf-8")
    config = tmp_path / "config/datasets/detection.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        yaml.safe_dump(
            {
                "sources": {
                    "dut_detection": {
                        "enabled": True,
                        "format": "voc",
                        "root": "data/dut/detection",
                        "train_images": "train/img",
                        "train_annotations": "train/xml",
                        "val_images": "val/img",
                        "val_annotations": "val/xml",
                    },
                    "extra": {
                        "enabled": True,
                        "format": "yolo",
                        "root": "data/extra",
                        "train_images": "images/train",
                        "train_labels": "labels/train",
                        "val_images": "images/val",
                        "val_labels": "labels/val",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    before = sorted(path.relative_to(tmp_path / "data").as_posix() for path in (tmp_path / "data").rglob("*"))
    summary = build_manifest(tmp_path, tmp_path / "outputs/dataset", config_path=config, workers=1)
    after = sorted(path.relative_to(tmp_path / "data").as_posix() for path in (tmp_path / "data").rglob("*"))

    assert before == after
    assert summary["enabled_detection_sources"] == ["dut_detection", "extra"]
    assert summary["training_images"] == 2
    assert summary["validation_images"] == 2
    assert summary["schema_version"] == 2
    assert summary["counts"]["dut_tracking:tracking_evaluation:eligible"] == 1
    assert "tracking_validation_sequences" not in summary
    assert "showcase_sequences" not in summary
    train_rows = (tmp_path / "outputs/dataset/train_images.txt").read_text(encoding="utf-8")
    val_rows = (tmp_path / "outputs/dataset/val_images.txt").read_text(encoding="utf-8")
    assert "dut_train.jpg" in train_rows and "extra_train.jpg" in train_rows
    assert "dut_val.jpg" in val_rows and "extra_val.jpg" in val_rows
